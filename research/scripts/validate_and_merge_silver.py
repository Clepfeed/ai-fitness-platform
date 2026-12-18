"""Stage 3: валидация разметки silver_pool, аудит и сборка silver_labeled.csv.

Запуск:
    python research/scripts/validate_and_merge_silver.py
    python research/scripts/validate_and_merge_silver.py --finalize

Без --finalize:
  * читает out_*.json / retry_out_*.json;
  * обновляет merged_labels.json;
  * формирует retry_in.json для потерянных/невалидных строк;
  * при полном покрытии строит critic_queue.json и critic_in_*.json.

С --finalize:
  * применяет critic_out_*.json;
  * пишет research/data/splits/silver_labeled.csv;
  * пишет research/reports/stage_03_silver_critic_report.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

RESEARCH_DIR = Path(__file__).resolve().parents[1]
SILVER_PATH = RESEARCH_DIR / "data" / "splits" / "silver_pool.csv"
CACHE_PATH = RESEARCH_DIR / "data" / "caches" / "enriched_descriptions.json"
OUT_PATH = RESEARCH_DIR / "data" / "splits" / "silver_labeled.csv"
REPORT_PATH = RESEARCH_DIR / "reports" / "stage_03_silver_critic_report.md"
LABEL_DIR = RESEARCH_DIR / "data" / "caches" / "opencode_label"

MERGED_PATH = LABEL_DIR / "merged_labels.json"
RETRY_IN_PATH = LABEL_DIR / "retry_in.json"
CRITIC_QUEUE_PATH = LABEL_DIR / "critic_queue.json"

BATCH_SIZE = 45
CRITIC_CHUNK_SIZE = 35

LABELS = [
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
LABEL_SET = set(LABELS)

AUDIT_REASON_TITLES = {
    "stretching_not_mobility": "Type=Stretching, но не mobility_stretch / >1 метки",
    "isolation_keyword_compound": "Изоляционное слово в Title, но составная тяга/жим",
    "press_keyword_local_isolation": "Жим/тяга в Title, но local_isolation",
    "lunge_without_leg_driver": "lunge_unilateral без knee/hip dominant",
    "pulse_good_morning_explosive": "Pulse/Good Morning с explosive_plyometric",
    "plank_rotation": "Plank + tap/stir/rollout/Pallof с rotation_spiral",
    "compound_only_isolation": "Is_Compound=1 и только local_isolation",
    "four_labels": "Выбрано ровно 4 метки",
}

TITLE_STRETCH_WORDS = re.compile(
    r"\babs?\b|\babdominals?\b|rectus abdominis|\bcrunch", re.IGNORECASE
)
TITLE_TO_LINK = re.compile(r"\bto\b", re.IGNORECASE)


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def as_int(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def clean_text(value: object) -> str:
    return str(value or "").strip()


def load_silver_context():
    silver = pd.read_csv(SILVER_PATH)
    silver = silver.sort_values("row_idx").reset_index(drop=True)
    cache = load_json(CACHE_PATH, default={})

    context: dict[int, dict] = {}
    for _, row in silver.iterrows():
        idx = int(row["row_idx"])
        original = clean_text(row.get("Desc"))
        has_desc = as_bool(row.get("has_desc"))
        entry = cache.get(str(idx), {}) if isinstance(cache, dict) else {}

        enriched = ""
        if entry.get("found") and clean_text(entry.get("desc_enriched")):
            enriched = clean_text(entry.get("desc_enriched"))

        if has_desc and original:
            desc_effective = original
            desc_source = "original"
        elif enriched:
            desc_effective = enriched
            desc_source = clean_text(entry.get("source")) or "enriched"
        else:
            desc_effective = ""
            desc_source = "not_found"

        context[idx] = {
            "row_idx": idx,
            "Title": clean_text(row.get("Title")),
            "Desc": original,
            "desc_enriched": enriched,
            "desc_effective": desc_effective,
            "desc_source": desc_source,
            "has_desc": has_desc,
            "Type": clean_text(row.get("Type")),
            "BodyPart": clean_text(row.get("BodyPart")),
            "Equipment": clean_text(row.get("Equipment")),
            "Level": clean_text(row.get("Level")),
            "Is_Compound": int(row.get("Is_Compound", 0)),
            "Knee_Load": int(row.get("Knee_Load", 0)),
            "Spine_Load": int(row.get("Spine_Load", 0)),
            "Overhead_Mvmt": int(row.get("Overhead_Mvmt", 0)),
        }

    return silver, context


def validate_labels(value) -> tuple[list[str] | None, str]:
    if not isinstance(value, list):
        return None, "labels должен быть JSON-списком"
    if not (1 <= len(value) <= 4):
        return None, f"labels: ожидается 1–4 метки, получено {len(value)}"
    labels = [str(x) for x in value]
    if len(set(labels)) != len(labels):
        return None, "labels содержит дубли"
    unknown = [x for x in labels if x not in LABEL_SET]
    if unknown:
        return None, f"недопустимые метки: {unknown}"
    return labels, ""


def load_input_rows(path: Path) -> set[int]:
    data = load_json(path, default=[])
    rows = set()
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                idx = as_int(item.get("row_idx"))
                if idx is not None:
                    rows.add(idx)
    return rows


def process_output(
    path: Path,
    input_rows: set[int],
    merged: dict[str, dict],
    retry_candidates: set[int],
    stats: Counter,
) -> None:
    data = load_json(path, default=[])
    if not isinstance(data, list):
        stats["files_invalid"] += 1
        retry_candidates.update(input_rows)
        return

    seen: set[int] = set()
    for entry in data:
        if not isinstance(entry, dict):
            stats["entries_invalid"] += 1
            continue

        idx = as_int(entry.get("row_idx"))
        if idx is None or idx not in input_rows:
            stats["entries_invalid"] += 1
            continue

        if idx in seen:
            stats["entries_invalid"] += 1
            retry_candidates.add(idx)
            continue
        seen.add(idx)

        labels, error = validate_labels(entry.get("labels"))
        if labels is None:
            stats["entries_invalid"] += 1
            retry_candidates.add(idx)
            continue

        note = clean_text(entry.get("note"))
        merged[str(idx)] = {
            "labels": labels,
            "note": note,
            "label_source": "opencode_deepseek",
            "batch": path.name,
        }
        retry_candidates.discard(idx)
        stats["entries_valid"] += 1

    missing = input_rows - seen
    if missing:
        stats["missing"] += len(missing)
        retry_candidates.update(missing)

    stats["files_processed"] += 1


def build_retry_in(context: dict[int, dict], candidates: set[int]) -> list[dict]:
    fields = [
        "row_idx",
        "Title",
        "Type",
        "BodyPart",
        "Equipment",
        "Level",
        "Is_Compound",
        "Knee_Load",
        "Spine_Load",
        "Overhead_Mvmt",
        "desc_effective",
    ]
    return [
        {field: context[idx][field] for field in fields}
        for idx in sorted(candidates)
        if idx in context
    ]


def audit_row(row: dict, labels: list[str]) -> list[str]:
    reasons: list[str] = []
    title = row["Title"]
    title_low = title.casefold()
    desc_low = row["desc_effective"].casefold()
    has_to = bool(TITLE_TO_LINK.search(title))
    label_set = set(labels)
    exercise_type = row["Type"].casefold()

    # 1. Stretching -> mobility_stretch, если описание не про пресс.
    if exercise_type == "stretching" and not TITLE_STRETCH_WORDS.search(desc_low):
        if len(labels) > 1 or "mobility_stretch" not in label_set:
            reasons.append("stretching_not_mobility")

    # 2. Изоляционные слова не должны получать составные жимы/тяги.
    isolation_words = [
        "reverse fly",
        "back fly",
        "tricep",
        "bicep",
        "curl",
        "lateral raise",
        "front raise",
        "shrug",
        "calf",
        "wrist",
    ]
    if not has_to and any(word in title_low for word in isolation_words):
        if label_set & {
            "horizontal_pull",
            "horizontal_push",
            "vertical_pull",
            "vertical_push",
        }:
            reasons.append("isolation_keyword_compound")

    # 3. Жимы/тяги не должны быть local_isolation.
    press_words = [
        "bench press",
        "shoulder press",
        "arnold press",
        "overhead press",
        "pull-up",
        "lat pulldown",
        "row",
    ]
    if not has_to and any(word in title_low for word in press_words):
        if "local_isolation" in label_set:
            reasons.append("press_keyword_local_isolation")

    # 4. lunge_unilateral только вместе с knee/hip dominant.
    if "lunge_unilateral" in label_set and not (
        label_set & {"knee_dominant", "hip_dominant"}
    ):
        reasons.append("lunge_without_leg_driver")

    # 5. Pulse / Good Morning не explosive.
    if ("pulse" in title_low or "good morning" in title_low) and (
        "explosive_plyometric" in label_set
    ):
        reasons.append("pulse_good_morning_explosive")

    # 6. Планки с tap/stir/rollout/Pallof — анти-движение, не rotation.
    plank_words = [
        "hand tap",
        "shoulder tap",
        "stir-the-pot",
        "stir the pot",
        "rollout",
        "pallof",
    ]
    if "plank" in title_low and any(word in title_low for word in plank_words):
        if "rotation_spiral" in label_set:
            reasons.append("plank_rotation")

    # 7. Составное упражнение не может быть только local_isolation.
    if row["Is_Compound"] == 1 and labels == ["local_isolation"]:
        reasons.append("compound_only_isolation")

    # 8. Ровно 4 метки — всегда на проверку.
    if len(labels) == 4:
        reasons.append("four_labels")

    return reasons


def build_critic_queue(context: dict[int, dict], merged: dict[str, dict]) -> list[dict]:
    queue = []
    for idx in sorted(context):
        item = merged.get(str(idx))
        if not item:
            continue
        row = context[idx]
        labels = item["labels"]
        reasons = audit_row(row, labels)
        if not reasons:
            continue
        queue.append(
            {
                "row_idx": idx,
                "Title": row["Title"],
                "Type": row["Type"],
                "BodyPart": row["BodyPart"],
                "Equipment": row["Equipment"],
                "Level": row["Level"],
                "Is_Compound": row["Is_Compound"],
                "desc_effective": row["desc_effective"],
                "labels": labels,
                "note": item.get("note", ""),
                "audit_reasons": reasons,
            }
        )
    return queue


def write_critic_inputs(queue: list[dict]) -> list[Path]:
    for old in LABEL_DIR.glob("critic_in_*.json"):
        if re.fullmatch(r"critic_in_\d{3,}\.json", old.name):
            old.unlink()

    files = []
    for number, start in enumerate(range(0, len(queue), CRITIC_CHUNK_SIZE), start=1):
        chunk = queue[start : start + CRITIC_CHUNK_SIZE]
        path = LABEL_DIR / f"critic_in_{number:03d}.json"
        save_json(path, chunk)
        files.append(path)
    return files


def process_critic_outputs(
    critic_inputs: dict[int, dict],
    merged: dict[str, dict],
) -> Counter:
    stats: Counter = Counter()
    processed_rows: set[int] = set()

    for path in sorted(LABEL_DIR.glob("critic_out_*.json")):
        data = load_json(path, default=[])
        if not isinstance(data, list):
            continue
        for entry in data:
            if not isinstance(entry, dict):
                stats["invalid"] += 1
                continue
            idx = as_int(entry.get("row_idx"))
            if idx is None or idx not in critic_inputs:
                stats["invalid"] += 1
                continue
            if idx in processed_rows:
                stats["invalid"] += 1
                continue
            processed_rows.add(idx)

            approved = as_bool(entry.get("approved"))
            original = merged.get(str(idx), {})
            labels = original.get("labels", [])
            reason = clean_text(entry.get("critic_reason"))

            if approved:
                stats["approved"] += 1
                continue

            new_labels, error = validate_labels(entry.get("labels"))
            if new_labels is None:
                stats["invalid"] += 1
                continue

            note = clean_text(original.get("note"))
            if reason:
                note = f"{note}; critic: {reason}".strip("; ")
            merged[str(idx)] = {
                **original,
                "labels": new_labels,
                "note": note,
                "label_source": "opencode_deepseek_critic",
            }
            stats["corrected"] += 1

    stats["processed"] = len(processed_rows)
    stats["missing"] = len(set(critic_inputs) - processed_rows)
    return stats


def write_silver_labeled(context: dict[int, dict], merged: dict[str, dict]) -> pd.DataFrame:
    records = []
    for idx in sorted(context):
        row = context[idx]
        item = merged.get(str(idx))
        if not item:
            raise RuntimeError(f"Нет разметки для row_idx={idx}")
        record = {
            "row_idx": idx,
            "Title": row["Title"],
            "Desc": row["Desc"],
            "desc_enriched": row["desc_enriched"],
            "desc_source": row["desc_source"],
            "has_desc": row["has_desc"],
            "Type": row["Type"],
            "BodyPart": row["BodyPart"],
            "Equipment": row["Equipment"],
            "Level": row["Level"],
            "Is_Compound": row["Is_Compound"],
        }
        for label in LABELS:
            record[label] = 1 if label in item["labels"] else 0
        record["annotation_notes"] = item.get("note", "")
        record["label_source"] = item.get("label_source", "opencode_deepseek")
        records.append(record)

    columns = [
        "row_idx",
        "Title",
        "Desc",
        "desc_enriched",
        "desc_source",
        "has_desc",
        "Type",
        "BodyPart",
        "Equipment",
        "Level",
        "Is_Compound",
        *LABELS,
        "annotation_notes",
        "label_source",
    ]
    df = pd.DataFrame(records, columns=columns)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    return df


def write_report(
    df: pd.DataFrame,
    context: dict[int, dict],
    merged: dict[str, dict],
    queue: list[dict],
    critic_stats: Counter,
) -> None:
    total = len(context)
    label_counts = {label: int(df[label].sum()) for label in LABELS}
    label_sources = Counter(df["label_source"])
    reason_counts = Counter(
        reason for item in queue for reason in item.get("audit_reasons", [])
    )

    lines = [
        "# Stage 03 — Silver Critic Report",
        "",
        f"- Дата: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- Размечено строк: **{len(df)} / {total}**",
        f"- Файл: `{OUT_PATH.relative_to(RESEARCH_DIR.parent).as_posix()}`",
        "",
        "## Воронка разметки",
        "",
        "| Показатель | Значение |",
        "|---|---:|",
        f"| Строк в `silver_pool` | {total} |",
        f"| Прошло первичную разметку | {len(df)} |",
        f"| Аудит нашёл подозрительных строк | {len(queue)} |",
        f"| Критик обработал строк | {critic_stats.get('processed', 0)} |",
        f"| Критик подтвердил (`approved=true`) | {critic_stats.get('approved', 0)} |",
        f"| Критик реально исправил | {critic_stats.get('corrected', 0)} |",
        f"| Критик не прислал ответ | {critic_stats.get('missing', 0)} |",
        "",
        "## Причины срабатывания аудита",
        "",
        "| Причина | Строк |",
        "|---|---:|",
    ]
    for reason, count in reason_counts.most_common():
        lines.append(f"| `{reason}` | {count} |")
    if not reason_counts:
        lines.append("| — | 0 |")

    lines += [
        "",
        "## Частоты 14 меток",
        "",
        "| Метка | Положительных | Доля от 2459 |",
        "|---|---:|---:|",
    ]
    for label in LABELS:
        count = label_counts[label]
        lines.append(f"| `{label}` | {count} | {count / total * 100:.1f}% |")

    lines += [
        "",
        "## Источник разметки",
        "",
        "| `label_source` | Строк |",
        "|---|---:|",
    ]
    for source, count in label_sources.most_common():
        lines.append(f"| `{source}` | {count} |")

    lines += [
        "",
        "## Примечания",
        "",
        "- `opencode_deepseek` — первичная разметка Generator.",
        "- `opencode_deepseek_critic` — строка исправлена Critic после аудита.",
        "- `annotation_notes` содержит `noise:`/`conf:` пометки Generator и `critic:` пояснения.",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()

    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    silver, context = load_silver_context()
    merged = load_json(MERGED_PATH, default={})
    if not isinstance(merged, dict):
        merged = {}

    stats: Counter = Counter()
    retry_candidates: set[int] = set()

    # Обычные выходные файлы.
    for out_path in sorted(LABEL_DIR.glob("out_*.json")):
        suffix = out_path.name[len("out_") :]
        input_path = LABEL_DIR / f"in_{suffix}"
        if not input_path.exists():
            stats["files_missing_input"] += 1
            continue
        process_output(
            out_path,
            load_input_rows(input_path),
            merged,
            retry_candidates,
            stats,
        )

    # Retry-выходы (retry_out.json, retry_out_001.json, ...).
    retry_inputs = load_input_rows(RETRY_IN_PATH) if RETRY_IN_PATH.exists() else set()
    for retry_path in sorted(LABEL_DIR.glob("retry_out*.json")):
        if retry_inputs:
            process_output(
                retry_path,
                retry_inputs,
                merged,
                retry_candidates,
                stats,
            )

    # Отбрасываем кандидатов, которые уже получили валидную разметку.
    retry_candidates = {
        idx for idx in retry_candidates if idx not in {int(k) for k in merged}
    }
    retry_in = build_retry_in(context, retry_candidates)
    save_json(RETRY_IN_PATH, retry_in)

    merged_sorted = {str(k): merged[str(k)] for k in sorted(merged, key=lambda x: int(x))}
    save_json(MERGED_PATH, merged_sorted)

    coverage = len(merged_sorted)
    print(f"Валидных размеченных строк: {coverage} / {len(context)}")
    print(f"Валидных записей в текущем прогоне: {stats['entries_valid']}")
    print(f"Невалидных записей: {stats['entries_invalid']}")
    print(f"retry_in: {len(retry_in)} строк")
    print(f"merged: {MERGED_PATH}")

    if args.finalize:
        if coverage != len(context):
            print("Нельзя финализировать: не все строки размечены.")
            return 1

        critic_inputs: dict[int, dict] = {}
        for path in sorted(LABEL_DIR.glob("critic_in_*.json")):
            data = load_json(path, default=[])
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        idx = as_int(item.get("row_idx"))
                        if idx is not None:
                            critic_inputs[idx] = item

        critic_stats = process_critic_outputs(critic_inputs, merged_sorted)
        save_json(MERGED_PATH, merged_sorted)

        df = write_silver_labeled(context, merged_sorted)
        queue = load_json(CRITIC_QUEUE_PATH, default=[])
        if not isinstance(queue, list):
            queue = []
        write_report(df, context, merged_sorted, queue, critic_stats)

        print(f"Критик обработал: {critic_stats.get('processed', 0)} / {len(critic_inputs)}")
        print(f"Подтверждено: {critic_stats.get('approved', 0)}")
        print(f"Исправлено: {critic_stats.get('corrected', 0)}")
        print(f"silver_labeled: {OUT_PATH}")
        print(f"report: {REPORT_PATH}")
        return 0

    if coverage == len(context):
        queue = build_critic_queue(context, merged_sorted)
        save_json(CRITIC_QUEUE_PATH, queue)
        critic_files = write_critic_inputs(queue)
        print(f"Покрытие 100%. Аудит: {len(queue)} строк, critic_in файлов: {len(critic_files)}")
    else:
        print("Покрытие неполное — critic_queue будет построен после 100% покрытия.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
