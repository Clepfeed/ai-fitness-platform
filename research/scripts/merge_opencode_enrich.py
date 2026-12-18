"""Слияние результатов обогащения `silver_pool` от субагентов.

Читает:
  research/data/caches/opencode_enrich/out_*.json
  research/data/caches/opencode_enrich/search_out_*.json

Пишет:
  research/data/caches/opencode_enrich/need_search_queue.json
  research/data/caches/enriched_descriptions.json
  research/data/caches/opencode_enrich/merge_validation.json
  research/reports/stage_02_enrichment_report.md      (с --report)
  research/EXPERIMENT_LOG.md                         (с --report)

Запуск:
    python research/scripts/merge_opencode_enrich.py
    python research/scripts/merge_opencode_enrich.py --report
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

RESEARCH_DIR = Path(__file__).resolve().parents[1]
CACHE_PATH = RESEARCH_DIR / "data" / "caches" / "enriched_descriptions.json"
SPLIT_PATH = RESEARCH_DIR / "data" / "splits" / "silver_pool.csv"
BATCH_DIR = RESEARCH_DIR / "data" / "caches" / "opencode_enrich"
QUEUE_PATH = BATCH_DIR / "need_search_queue.json"
VALIDATION_PATH = BATCH_DIR / "merge_validation.json"
BACKUP_DIR = RESEARCH_DIR / "data" / "caches" / "backups"
REPORT_PATH = RESEARCH_DIR / "reports" / "stage_02_enrichment_report.md"
EXPERIMENT_LOG_PATH = RESEARCH_DIR / "EXPERIMENT_LOG.md"

RANDOM_SEED = 42

ALLOWED_SOURCES = {"llm_composed", "ddgs_web", "not_found"}

TAXONOMY_LABELS = [
    "knee_dominant",
    "hip_dominant",
    "lunge_unilateral",
    "horizontal_push",
    "vertical_push",
    "horizontal_pull",
    "vertical_pull",
    "core_flexion_ext",
    "core_anti_movement",
    "rotation_spiral",
    "carry_locomotion",
    "explosive_plyometric",
    "mobility_stretch",
    "local_isolation",
]

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
LATIN_RE = re.compile(r"[A-Za-z]{3,}")


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def as_bool(value, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"true", "1", "yes"}


def as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def clean_text(value) -> str:
    return str(value or "").strip()


def build_default_query(item: dict) -> str:
    title = clean_text(item.get("Title") or item.get("title"))
    title = re.sub(r"[-_/]+", " ", title)
    title = re.sub(r"\s+", " ", title).strip()
    equipment = clean_text(item.get("Equipment") or item.get("equipment"))
    return f"{title} {equipment} exercise".strip()


def has_taxonomy_leak(description: str) -> bool:
    low = re.sub(r"[\s_-]+", " ", description.lower())
    for label in TAXONOMY_LABELS:
        if label in low or re.sub(r"[\s_-]+", " ", label) in low:
            return True
    return False


def input_path_for(out_path: Path) -> Path | None:
    name = out_path.name
    if name.startswith("search_out_"):
        return BATCH_DIR / ("search_in_" + name[len("search_out_") :])
    if name.startswith("out_"):
        return BATCH_DIR / ("in_" + name[len("out_") :])
    return None


def validate_entry(
    entry: dict,
    input_rows: set[int],
    input_meta: dict[int, dict],
    file_name: str,
) -> tuple[dict | None, list[str]]:
    """Возвращает нормализованную запись или (None, ошибки)."""
    errors: list[str] = []

    if not isinstance(entry, dict):
        return None, ["запись не является JSON-объектом"]

    row_idx = as_int(entry.get("row_idx"))
    if row_idx is None:
        return None, ["row_idx отсутствует или не число"]
    if row_idx not in input_rows:
        return None, [f"row_idx={row_idx} отсутствует во входном файле"]

    found = as_bool(entry.get("found"))
    need_search = as_bool(entry.get("need_search"))
    source = clean_text(entry.get("source"))
    description = clean_text(entry.get("desc_enriched"))
    conflict = clean_text(entry.get("conflict"))
    search_query = clean_text(entry.get("search_query"))

    if need_search:
        if found:
            errors.append("need_search=true не может быть found=true")
        if description:
            errors.append("need_search=true должен иметь пустой desc_enriched")
        if not search_query:
            search_query = build_default_query(input_meta.get(row_idx, entry))
        if source and source not in ALLOWED_SOURCES:
            errors.append(f"недопустимый source={source!r}")
    else:
        if source not in ALLOWED_SOURCES:
            errors.append(f"недопустимый source={source!r}")
        if found:
            if source not in {"llm_composed", "ddgs_web"}:
                errors.append("found=true требует source llm_composed или ddgs_web")
            if len(description) < 25:
                errors.append("desc_enriched короче 25 символов")
            if CYRILLIC_RE.search(description):
                errors.append("desc_enriched содержит кириллицу")
            if not LATIN_RE.search(description):
                errors.append("desc_enriched не похож на английский текст")
            if has_taxonomy_leak(description):
                errors.append("desc_enriched содержит ID метки таксономии")
        else:
            if source != "not_found":
                errors.append("found=false требует source=not_found")
            if description:
                errors.append("not_found должен иметь пустой desc_enriched")

    if errors:
        return None, [f"{file_name}: row_idx={row_idx}: {e}" for e in errors]

    return {
        "row_idx": row_idx,
        "desc_enriched": description,
        "found": found,
        "need_search": need_search,
        "search_query": search_query,
        "conflict": conflict,
        "source": source or ("llm_composed" if need_search else "not_found"),
    }, []


def load_input_rows(input_path: Path) -> tuple[set[int], dict[int, dict]]:
    data = load_json(input_path, default=[])
    rows: set[int] = set()
    meta: dict[int, dict] = {}
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            idx = as_int(item.get("row_idx"))
            if idx is None:
                continue
            rows.add(idx)
            meta[idx] = item
    return rows, meta


def backup_cache(cache_path: Path) -> Path | None:
    if not cache_path.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = BACKUP_DIR / f"enriched_descriptions_{stamp}_before_merge.json"
    shutil.copy2(cache_path, path)
    return path


def is_protected(entry: dict) -> bool:
    """Gold-записи и уже сматченные free-exercise-db нельзя перезаписывать."""
    return entry.get("split") != "silver_pool" or entry.get("source") == "free_exercise_db"


def collect_outputs() -> tuple[dict[int, dict], dict[int, dict], list[str], list[dict]]:
    results: dict[int, dict] = {}
    queue: dict[int, dict] = {}
    errors: list[str] = []
    validation_rows: list[dict] = []

    out_files = sorted(BATCH_DIR.glob("out_*.json"))
    search_out_files = sorted(BATCH_DIR.glob("search_out_*.json"))

    for out_path in out_files + search_out_files:
        input_path = input_path_for(out_path)
        if input_path is None or not input_path.exists():
            errors.append(f"{out_path.name}: не найден входной файл {input_path}")
            validation_rows.append(
                {
                    "file": out_path.name,
                    "row_idx": None,
                    "errors": [f"не найден входной файл {input_path}"],
                }
            )
            continue

        input_rows, input_meta = load_input_rows(input_path)
        data = load_json(out_path, default=[])
        if not isinstance(data, list):
            errors.append(f"{out_path.name}: ожидался JSON-список")
            validation_rows.append(
                {
                    "file": out_path.name,
                    "row_idx": None,
                    "errors": ["ожидался JSON-список"],
                }
            )
            continue

        seen: set[int] = set()
        for entry in data:
            normalized, entry_errors = validate_entry(
                entry, input_rows, input_meta, out_path.name
            )
            if entry_errors:
                errors.extend(entry_errors)
                validation_rows.append(
                    {
                        "file": out_path.name,
                        "row_idx": entry.get("row_idx") if isinstance(entry, dict) else None,
                        "errors": entry_errors,
                    }
                )
                continue

            assert normalized is not None
            rid = normalized["row_idx"]
            if rid in seen:
                errors.append(f"{out_path.name}: дубликат row_idx={rid}")
                validation_rows.append(
                    {
                        "file": out_path.name,
                        "row_idx": rid,
                        "errors": ["дубликат row_idx в файле"],
                    }
                )
                continue
            seen.add(rid)

            if normalized["need_search"]:
                meta = input_meta.get(rid, {})
                queue[rid] = {
                    "row_idx": rid,
                    "Title": meta.get("Title", ""),
                    "Type": meta.get("Type", ""),
                    "BodyPart": meta.get("BodyPart", ""),
                    "Equipment": meta.get("Equipment", ""),
                    "Is_Compound": meta.get("Is_Compound", 0),
                    "search_query": normalized["search_query"],
                    "conflict": normalized["conflict"],
                    "source": normalized["source"],
                    "batch": out_path.name,
                }
                results.pop(rid, None)
            else:
                results[rid] = normalized
                queue.pop(rid, None)

        missing = sorted(input_rows - seen)
        if missing:
            msg = (
                f"{out_path.name}: нет записей для {len(missing)} row_idx "
                f"(например, {missing[:5]})"
            )
            errors.append(msg)
            validation_rows.append(
                {
                    "file": out_path.name,
                    "row_idx": None,
                    "errors": [msg],
                }
            )

    return results, queue, errors, validation_rows


def merge_into_cache(results: dict[int, dict]) -> dict:
    cache = load_json(CACHE_PATH, default={})
    if not isinstance(cache, dict):
        raise ValueError("enriched_descriptions.json должен быть JSON-объектом")

    protected_before = {
        key: value
        for key, value in cache.items()
        if is_protected(value)
    }

    backup_path = backup_cache(CACHE_PATH)

    merged = 0
    skipped_protected = 0
    skipped_downgrade = 0

    for rid in sorted(results):
        entry = results[rid]
        key = str(rid)
        existing = cache.get(key)

        if existing and is_protected(existing):
            skipped_protected += 1
            continue

        # Не понижаем уже найденное описание до not_found.
        if existing and existing.get("found") and not entry["found"]:
            skipped_downgrade += 1
            continue

        cache[key] = {
            "desc_enriched": entry["desc_enriched"],
            "found": bool(entry["found"]),
            "checked": True,
            "conflict": entry["conflict"],
            "split": "silver_pool",
            "source": entry["source"],
        }
        merged += 1

    protected_after = {
        key: value
        for key, value in cache.items()
        if is_protected(value)
    }
    if protected_before != protected_after:
        raise AssertionError("Защищённые записи кэша изменились — слияние остановлено")

    save_json(CACHE_PATH, cache)
    return {
        "merged": merged,
        "skipped_protected": skipped_protected,
        "skipped_downgrade": skipped_downgrade,
        "backup_path": backup_path,
        "cache_size": len(cache),
    }


def read_silver() -> pd.DataFrame:
    df = pd.read_csv(SPLIT_PATH)
    df["has_desc_bool"] = df["has_desc"].map(
        lambda v: str(v).strip().lower() in {"true", "1", "yes"}
    )
    df["desc_clean"] = df["Desc"].fillna("").astype(str).str.strip()
    return df


def collect_stats(cache: dict, silver: pd.DataFrame, queue: dict) -> dict:
    empty = silver[
        (~silver["has_desc_bool"]) & (silver["desc_clean"] == "")
    ].copy()
    empty_idx = [int(x) for x in empty["row_idx"].tolist()]

    counts: Counter = Counter()
    conflicts = 0
    processed = 0

    for rid in empty_idx:
        entry = cache.get(str(rid))
        if not entry or not entry.get("checked"):
            continue
        processed += 1
        counts[entry.get("source") or "unknown"] += 1
        if clean_text(entry.get("conflict")):
            conflicts += 1

    free_db = counts.get("free_exercise_db", 0)
    llm = counts.get("llm_composed", 0)
    ddgs = counts.get("ddgs_web", 0)
    not_found = counts.get("not_found", 0)
    found_total = free_db + llm + ddgs
    coverage = (found_total / len(empty_idx) * 100.0) if empty_idx else 0.0

    return {
        "total_empty": len(empty_idx),
        "processed": processed,
        "free_db": free_db,
        "llm": llm,
        "ddgs": ddgs,
        "not_found": not_found,
        "found_total": found_total,
        "conflict": conflicts,
        "need_search": len(queue),
        "remaining": len(empty_idx) - processed,
        "coverage": coverage,
        "counts": counts,
    }


def build_examples(cache: dict, silver: pd.DataFrame, total: int = 10) -> list[dict]:
    titles = {
        int(row_idx): str(title)
        for row_idx, title in zip(silver["row_idx"], silver["Title"])
    }

    by_source: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for key, entry in cache.items():
        if entry.get("split") != "silver_pool" or not entry.get("checked"):
            continue
        source = entry.get("source")
        if source in {"free_exercise_db", "llm_composed", "ddgs_web", "not_found"}:
            try:
                idx = int(key)
            except ValueError:
                continue
            by_source[source].append((idx, entry))

    quotas = [
        ("free_exercise_db", 3),
        ("llm_composed", 3),
        ("ddgs_web", 2),
        ("not_found", 2),
    ]
    rng = random.Random(RANDOM_SEED)
    selected: list[tuple[str, int, dict]] = []

    for source, quota in quotas:
        items = by_source[source][:]
        rng.shuffle(items)
        for idx, entry in items[:quota]:
            selected.append((source, idx, entry))

    if len(selected) < total:
        used = {(src, idx) for src, idx, _ in selected}
        rest = [
            (source, idx, entry)
            for source, items in by_source.items()
            for idx, entry in items
            if (source, idx) not in used
        ]
        rng.shuffle(rest)
        selected.extend(rest[: total - len(selected)])

    selected = selected[:total]
    selected.sort(key=lambda x: (x[0], x[1]))

    examples = []
    for source, idx, entry in selected:
        description = clean_text(entry.get("desc_enriched"))
        preview = "—"
        if description:
            preview = re.sub(r"\s+", " ", description)
            if len(preview) > 220:
                preview = preview[:217].rstrip() + "..."
        examples.append(
            {
                "source": source,
                "row_idx": idx,
                "title": titles.get(idx, ""),
                "preview": preview,
            }
        )
    return examples


def md_escape(value: object) -> str:
    return str(value).replace("|", "\\|")


def build_report(
    stats: dict,
    examples: list[dict],
    merge_info: dict,
    queue: dict,
    now: datetime,
) -> str:
    lines = [
        "# Stage 02 — Enrichment Report",
        "",
        f"- Дата: `{now.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- Кэш: `{CACHE_PATH.relative_to(RESEARCH_DIR.parent).as_posix()}`",
        f"- Бэкап перед последним слиянием: "
        f"`{merge_info['backup_path'].relative_to(RESEARCH_DIR.parent).as_posix()}`"
        if merge_info.get("backup_path")
        else "- Бэкап перед последним слиянием: не требовался",
        "",
        "## Воронка обогащения `silver_pool`",
        "",
        "| Показатель | Значение |",
        "|---|---:|",
        f"| Строк с пустым `Desc` в `silver_pool` | {stats['total_empty']} |",
        f"| Найдено в `free_exercise_db` | {stats['free_db']} |",
        f"| Найдено через LLM (`llm_composed`) | {stats['llm']} |",
        f"| Найдено через веб-поиск (`ddgs_web`) | {stats['ddgs']} |",
        f"| **Всего найдено описаний** | **{stats['found_total']}** |",
        f"| `not_found` (проверено, описание не найдено) | {stats['not_found']} |",
        f"| Осталось в `need_search` | {stats['need_search']} |",
        f"| Осталось необработанными | {stats['remaining']} |",
        f"| Выявлено `metadata_conflict` | {stats['conflict']} |",
        f"| Итоговый охват обогащения | {stats['coverage']:.1f}% |",
        f"| Записей в кэше | {merge_info.get('cache_size', 0)} |",
        "",
        "## Последнее слияние",
        "",
        f"- Слито записей: **{merge_info.get('merged', 0)}**",
        f"- Пропущено защищённых (`gold_*`, `free_exercise_db`): "
        f"{merge_info.get('skipped_protected', 0)}",
        f"- Пропущено понижений `found=true -> false`: "
        f"{merge_info.get('skipped_downgrade', 0)}",
        f"- В очереди `need_search`: **{len(queue)}**",
        "",
        "## Примеры описаний по источникам",
        "",
        "| # | source | row_idx | Title | desc_enriched (фрагмент) |",
        "|---:|---|---:|---|---|",
    ]

    for i, item in enumerate(examples, start=1):
        lines.append(
            "| {i} | `{source}` | {row} | {title} | {preview} |".format(
                i=i,
                source=item["source"],
                row=item["row_idx"],
                title=md_escape(item["title"]),
                preview=md_escape(item["preview"]),
            )
        )

    lines += [
        "",
        "## Примечания",
        "",
        "- Записи `gold_dev`, `gold_test` и `free_exercise_db` не перезаписываются.",
        "- `not_found` означает, что упражнение было проверено, но надёжного "
        "англоязычного описания именно этого движения не нашлось.",
        "- `metadata_conflict` — только явные противоречия названия и "
        "`Type`/`BodyPart`/`Equipment`, а не любые различия в метаданных.",
    ]

    return "\n".join(lines) + "\n"


def update_experiment_log(stats: dict) -> None:
    if not EXPERIMENT_LOG_PATH.exists():
        return

    text = EXPERIMENT_LOG_PATH.read_text(encoding="utf-8")
    start = text.find("## Блок 2. Этап 2")
    end = text.find("## Блок 3. Этап 3", start)
    if start == -1 or end == -1:
        return

    table = "\n".join(
        [
            "## Блок 2. Этап 2 — обогащение пустых `Desc`",
            "",
            "| Показатель | Значение |",
            "|---|---:|",
            f"| Строк с пустым `Desc` в `silver_pool` | {stats['total_empty']} |",
            f"| Найдено в open-source БД (`free_exercise_db`) | {stats['free_db']} |",
            f"| Найдено через LLM (`llm_composed`) | {stats['llm']} |",
            f"| Найдено через веб-поиск (`ddgs_web`) | {stats['ddgs']} |",
            f"| **Всего найдено описаний** | **{stats['found_total']}** |",
            f"| `not_found` | {stats['not_found']} |",
            f"| Осталось в `need_search` | {stats['need_search']} |",
            f"| Выявлено `metadata_conflict` | {stats['conflict']} |",
            f"| Итоговый охват обогащения, % | {stats['coverage']:.1f}% |",
            "",
            "---",
            "",
            "",
        ]
    )
    EXPERIMENT_LOG_PATH.write_text(text[:start] + table + text[end:], encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    results, queue, errors, validation_rows = collect_outputs()

    # Очередь всегда пересобирается из актуальных out/search_out.
    save_json(
        QUEUE_PATH,
        [queue[rid] for rid in sorted(queue)],
    )

    merge_info = merge_into_cache(results)

    save_json(
        VALIDATION_PATH,
        {
            "checked_at": datetime.now().isoformat(timespec="seconds"),
            "outputs_found": len(list(BATCH_DIR.glob("out_*.json")))
            + len(list(BATCH_DIR.glob("search_out_*.json"))),
            "ready_entries": len(results),
            "need_search": len(queue),
            "errors_count": len(errors),
            "errors": errors[:500],
            "rows": validation_rows[:1000],
        },
    )

    print(f"Готово к слиянию: {len(results)}")
    print(f"В need_search: {len(queue)}")
    print(f"Слито: {merge_info['merged']}")
    print(f"Пропущено защищённых: {merge_info['skipped_protected']}")
    print(f"Пропущено понижений: {merge_info['skipped_downgrade']}")
    print(f"Ошибок валидации: {len(errors)}")
    if merge_info.get("backup_path"):
        print(f"Бэкап: {merge_info['backup_path']}")
    if errors:
        print("Первые ошибки:")
        for error in errors[:20]:
            print("  -", error)

    if args.report:
        silver = read_silver()
        cache = load_json(CACHE_PATH, default={})
        stats = collect_stats(cache, silver, queue)
        examples = build_examples(cache, silver, total=10)
        report = build_report(
            stats, examples, merge_info, queue, datetime.now()
        )
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(report, encoding="utf-8")
        update_experiment_log(stats)

        print("\nОтчёт:")
        print(f"  total_empty={stats['total_empty']}")
        print(f"  free_db={stats['free_db']}, llm={stats['llm']}, "
              f"ddgs={stats['ddgs']}, not_found={stats['not_found']}")
        print(f"  need_search={stats['need_search']}, "
              f"remaining={stats['remaining']}, coverage={stats['coverage']:.1f}%")
        print(f"  report: {REPORT_PATH}")
        print(f"  log:    {EXPERIMENT_LOG_PATH}")


if __name__ == "__main__":
    main()
