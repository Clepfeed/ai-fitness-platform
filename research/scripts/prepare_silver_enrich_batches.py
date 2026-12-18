"""Этап 2, шаг 0: бесплатный локальный матчинг `silver_pool` с free-exercise-db.

Что делает скрипт:
  1. Делает бэкап `research/data/caches/enriched_descriptions.json`.
  2. Скачивает (один раз) открытый датасет free-exercise-db в
     `research/data/caches/free_exercise_db.json`.
  3. Ищет строки `silver_pool` с пустым `Desc`, которые ещё не отмечены в кэше,
     и пытается сопоставить их с free-exercise-db по названию.
  4. Для надёжных совпадений пишет `desc_enriched` в кэш (gold-записи не трогает).
  5. Оставшиеся строки режет на батчи по 40 упражнений в
     `research/data/caches/opencode_enrich/`.
  6. Пишет отчёт `research/reports/stage_02_free_db_matching.md`.

Запуск:
    python research/scripts/prepare_silver_enrich_batches.py
"""

from __future__ import annotations

import json
import random
import re
import shutil
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

RANDOM_SEED = 42
BATCH_SIZE = 40
FREE_DB_URL = (
    "https://raw.githubusercontent.com/yuhonas/free-exercise-db/main/"
    "dist/exercises.json"
)

RESEARCH_DIR = Path(__file__).resolve().parents[1]
SPLIT_PATH = RESEARCH_DIR / "data" / "splits" / "silver_pool.csv"
CACHE_PATH = RESEARCH_DIR / "data" / "caches" / "enriched_descriptions.json"
FREE_DB_PATH = RESEARCH_DIR / "data" / "caches" / "free_exercise_db.json"
BACKUP_DIR = RESEARCH_DIR / "data" / "caches" / "backups"
BATCH_DIR = RESEARCH_DIR / "data" / "caches" / "opencode_enrich"
REPORT_PATH = RESEARCH_DIR / "reports" / "stage_02_free_db_matching.md"


# ---------------------------------------------------------------------------
# Нормализация названий
# ---------------------------------------------------------------------------

# Обязательные префиксы из задания + варианты, реально встречающиеся в silver_pool.
# Порядок важен: более длинные префиксы идут раньше коротких.
PROGRAM_PREFIXES = [
    "30 day back",
    "30 arms",
    "30 chest",
    "30 legs",
    "30 shoulders",
    "30 back",
    "dumbbell fix",
    "muscle beach",
    "metaburn",
    "holman",
    "tyler holt",
    "boss everline",
    "jordan shallow",
    "robertson",
    "fyr2",
    "fyr",
    "taylor",
    "tyler",
    "boss",
    "jordan",
    "uns",
    "un",
    "up",
    "kv",
    "hm",
    "cm",
    "tbs",
    "rg",
    "rusin",
]

STOP_TOKENS = {
    "a",
    "an",
    "and",
    "for",
    "in",
    "of",
    "on",
    "the",
    "to",
    "with",
    "exercise",
    "s",
}

SYNONYMS = {
    "one": "single",
    "two": "double",
    # "bench press" и "chest press" в этих датасетах описывают одно движение.
    "bench": "chest",
}

# Склейка написаний, которые после удаления пунктуации распадаются по-разному.
TOKEN_REPLACEMENTS = {
    "pushup": "push up",
    "pushups": "push up",
    "pullup": "pull up",
    "pullups": "pull up",
    "pulldown": "pull down",
    "pulldowns": "pull down",
    "situp": "sit up",
    "situps": "sit up",
    "chinup": "chin up",
    "chinups": "chin up",
    "pullover": "pull over",
    "pullovers": "pull over",
    "pushdown": "push down",
    "pushdowns": "push down",
    "flyes": "fly",
    "flies": "fly",
    "calves": "calf",
    "ez": "e z",
}

# Пары взаимоисключающих модификаторов. Нужны, чтобы "incline" не матчился
# с "decline", "back squat" — с "hack squat" (через проверку токенов), и т.п.
MODIFIER_CONFLICTS = [
    ("incline", "decline"),
    ("front", "rear"),
    ("front", "back"),
    ("close", "wide"),
    ("high", "low"),
    ("barbell", "dumbbell"),
    ("cable", "band"),
    ("biceps", "triceps"),
    ("seated", "standing"),
    ("single", "double"),
    ("left", "right"),
    ("upper", "lower"),
    ("internal", "external"),
]

# Модификаторы, потеря которых меняет паттерн движения, а не только вариант
# выполнения. Если такой токен есть только в одном из названий — матч отклоняем.
SIGNIFICANT_MODIFIERS = {
    "jump",
    "plyo",
    "plyometric",
    "split",
    "explosive",
    "isometric",
    "unilateral",
    "bilateral",
}

EQUIPMENT_ALIASES = {
    "ez curl bar": "e-z curl bar",
    "e z curl bar": "e-z curl bar",
    "body only": "body only",
}


def strip_program_prefixes(title: str) -> str:
    """Снимает известные программные/тренерские префиксы в начале названия."""
    s = str(title).strip().lower()

    changed = True
    while changed:
        changed = False

        for prefix in PROGRAM_PREFIXES:
            if s.startswith(prefix + " "):
                s = s[len(prefix) + 1 :].strip()
                changed = True
                break

        # Общий префикс "30 " (30-дневные программы), но не "30-degree".
        if s.startswith("30 ") and not re.match(
            r"30\s+(degree|second|minute|sec|min)\b", s
        ):
            s = s[3:].strip()
            changed = True

    return s


def normalize_title(title: str) -> str:
    """Lowercase, снятие префиксов, удаление пунктуации и лишних пробелов."""
    s = strip_program_prefixes(title)
    s = s.replace("&", " and ")
    s = re.sub(r"['’`]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def singularize(token: str) -> str:
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 4:
        base = token[:-2]
        if base.endswith(("ss", "x", "z", "ch", "sh")):
            return base
    if token.endswith("s") and not token.endswith("ss") and len(token) > 2:
        return token[:-1]
    return token


def tokenize_title(title: str) -> set[str]:
    """Множество нормализованных токенов для проверки совместимости названий."""
    tokens: set[str] = set()
    for raw in normalize_title(title).split():
        for part in TOKEN_REPLACEMENTS.get(raw, raw).split():
            if part in STOP_TOKENS:
                continue
            part = singularize(part)
            part = SYNONYMS.get(part, part)
            if part not in STOP_TOKENS:
                tokens.add(part)
    return tokens


def has_modifier_conflict(query: set[str], candidate: set[str]) -> bool:
    """True, если одна сторона содержит модификатор, а другая — его антоним."""
    for left, right in MODIFIER_CONFLICTS:
        left_only = left in query and right not in query
        right_only = right in candidate and left not in candidate
        if left_only and right_only:
            return True

        right_only_q = right in query and left not in query
        left_only_c = left in candidate and right not in candidate
        if right_only_q and left_only_c:
            return True

    return False


# ---------------------------------------------------------------------------
# Сходство и совместимость метаданных
# ---------------------------------------------------------------------------

try:  # rapidfuzz быстрее, но проект не должен требовать новую зависимость.
    from rapidfuzz import fuzz as _rf_fuzz

    def similarity(a: str, b: str) -> float:
        return _rf_fuzz.ratio(a, b) / 100.0

    SIMILARITY_BACKEND = "rapidfuzz"
except ImportError:  # pragma: no cover - зависит от окружения
    from difflib import SequenceMatcher

    def similarity(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio()

    SIMILARITY_BACKEND = "difflib.SequenceMatcher"


def normalize_key(value: object) -> str:
    return str(value or "").strip().lower()


def equipment_compatible(row_equipment: object, candidate_equipment: object) -> bool:
    a = normalize_key(row_equipment)
    b = normalize_key(candidate_equipment)
    a = EQUIPMENT_ALIASES.get(a, a)
    b = EQUIPMENT_ALIASES.get(b, b)
    if not a or not b or a == "none" or b == "none":
        return False
    return a == b


def bodypart_compatible(row_bodypart: object, candidate: dict) -> bool:
    target = normalize_key(row_bodypart)
    if not target:
        return False
    muscles = {
        normalize_key(m)
        for key in ("primaryMuscles", "secondaryMuscles")
        for m in (candidate.get(key) or [])
    }
    return target in muscles


# ---------------------------------------------------------------------------
# Текст описания
# ---------------------------------------------------------------------------

_UNICODE_REPLACEMENTS = {
    "\u00be": "3/4",
    "\u00bd": "1/2",
    "\u00bc": "1/4",
    "\u00b0": " degrees",
    "\u2013": "-",
    "\u2014": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
}


def _is_generic_repetition_sentence(sentence: str) -> bool:
    s = sentence.strip().lower()
    if s.startswith(("repeat", "perform for", "continue for")):
        return True
    if s.startswith(("perform", "do ")) and any(
        word in s for word in ("repetition", "recommended", "prescribed")
    ):
        return True
    return False


def _truncate_at_word(text: str, limit: int = 500) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text

    cut = text[: limit - 1].rsplit(" ", 1)[0].strip()
    if not cut:
        cut = text[: limit - 1].strip()
    cut = cut.rstrip(" ,;:-")
    return cut + "."


def build_description(candidate: dict, max_len: int = 500) -> str:
    """Склеивает instructions в 2–4 предложения, не длиннее ~500 символов."""
    raw_parts = [
        str(part).strip()
        for part in (candidate.get("instructions") or [])
        if str(part).strip()
    ]
    if not raw_parts:
        return ""

    text = " ".join(raw_parts)
    for old, new in _UNICODE_REPLACEMENTS.items():
        text = text.replace(old, new)
    text = re.sub(r"\s+", " ", text).strip()

    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()
    ]
    if not sentences:
        return ""

    # Требование этапа: 2–4 предложения. Если в источнике всего одно
    # предложение, оставляем строку субагентам, а не пишем неполный текст.
    if len(sentences) < 2:
        return ""

    informative = [
        s for s in sentences if not _is_generic_repetition_sentence(s)
    ]
    if len(informative) >= 2:
        sentences = informative

    upper = min(4, len(sentences))
    for n in range(upper, 1, -1):
        joined = " ".join(sentences[:n]).strip()
        if len(joined) <= max_len:
            return joined if joined.endswith((".", "!", "?")) else joined + "."

    # Патологический случай: даже два первых предложения длиннее лимита.
    fallback = " ".join(sentences[: min(2, len(sentences))]).strip()
    result = _truncate_at_word(fallback, max_len)
    return result if result.endswith((".", "!", "?")) else result + "."


# ---------------------------------------------------------------------------
# Загрузка данных
# ---------------------------------------------------------------------------

def ensure_free_exercise_db(path: Path) -> list[dict]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                print(f"  free-exercise-db: локальный кэш ({len(data)} записей)")
                return data
        except (json.JSONDecodeError, OSError):
            print("  free-exercise-db: локальный кэш повреждён, перекачиваю")

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  free-exercise-db: скачивание {FREE_DB_URL}")
    try:
        import requests  # type: ignore

        response = requests.get(FREE_DB_URL, timeout=60)
        response.raise_for_status()
        payload = response.content
    except ImportError:
        with urllib.request.urlopen(FREE_DB_URL, timeout=60) as response:
            payload = response.read()

    path.write_bytes(payload)
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("free-exercise-db: неожиданный формат JSON")
    print(f"  free-exercise-db: скачано {len(data)} записей")
    return data


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Кэш {path} должен быть JSON-объектом")
    return data


def backup_cache(path: Path) -> Path | None:
    if not path.exists():
        print("  бэкап: enriched_descriptions.json отсутствует, пропускаю")
        return None

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = BACKUP_DIR / f"enriched_descriptions_{stamp}_stage02_free_db.json"
    shutil.copy2(path, backup_path)
    print(f"  бэкап: {backup_path}")
    return backup_path


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


# ---------------------------------------------------------------------------
# Матчинг
# ---------------------------------------------------------------------------

def match_row(
    row: pd.Series,
    candidates: list[dict],
    candidate_names: list[str],
    candidate_tokens: list[set[str]],
) -> tuple[dict | None, float, dict | None, float]:
    """Возвращает (лучший принятый матч, score, лучший отклонённый, score)."""
    query_norm = normalize_title(row["Title"])
    query_tokens = tokenize_title(row["Title"])

    best_ok: tuple[dict, float] | None = None
    best_rejected: tuple[dict, float] | None = None

    for cand, cand_norm, cand_tokens in zip(
        candidates, candidate_names, candidate_tokens
    ):
        score = similarity(query_norm, cand_norm)
        if score < 0.84:
            continue

        # Защита от ложных совпадений: названия должны состоять из общих
        # содержательных токенов (в одну или другую сторону).
        if not (cand_tokens <= query_tokens or query_tokens <= cand_tokens):
            if best_rejected is None or score > best_rejected[1]:
                best_rejected = (cand, score)
            continue

        if (query_tokens ^ cand_tokens) & SIGNIFICANT_MODIFIERS:
            if best_rejected is None or score > best_rejected[1]:
                best_rejected = (cand, score)
            continue

        if has_modifier_conflict(query_tokens, cand_tokens):
            if best_rejected is None or score > best_rejected[1]:
                best_rejected = (cand, score)
            continue

        if score >= 0.90:
            accepted = True
        else:
            accepted = equipment_compatible(
                row["Equipment"], cand.get("equipment")
            ) and bodypart_compatible(row["BodyPart"], cand)

        if accepted:
            if best_ok is None or score > best_ok[1]:
                best_ok = (cand, score)
        elif best_rejected is None or score > best_rejected[1]:
            best_rejected = (cand, score)

    if best_ok is None:
        return None, 0.0, best_rejected[0] if best_rejected else None, (
            best_rejected[1] if best_rejected else 0.0
        )

    cand, score = best_ok
    return cand, score, best_rejected[0] if best_rejected else None, (
        best_rejected[1] if best_rejected else 0.0
    )


# ---------------------------------------------------------------------------
# Батчи
# ---------------------------------------------------------------------------

def write_batches(rows: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Удаляем только старые входные батчи, не трогая возможные ответы субагентов.
    for old in out_dir.glob("in_*.json"):
        if re.fullmatch(r"in_\d{3,}\.json", old.name):
            old.unlink()

    files: list[Path] = []
    for index, start in enumerate(range(0, len(rows), BATCH_SIZE), start=1):
        chunk = rows.iloc[start : start + BATCH_SIZE]
        payload = []
        for _, row in chunk.iterrows():
            payload.append(
                {
                    "row_idx": int(row["row_idx"]),
                    "Title": str(row["Title"]),
                    "Type": str(row["Type"]),
                    "BodyPart": str(row["BodyPart"]),
                    "Equipment": str(row["Equipment"]),
                    "Is_Compound": int(row["Is_Compound"]),
                }
            )
        path = out_dir / f"in_{index:03d}.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        files.append(path)

    return files


# ---------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------

def _md(value: object) -> str:
    return str(value).replace("|", "\\|")


def build_report(
    *,
    now: datetime,
    free_db_count: int,
    backup_path: Path | None,
    total_silver: int,
    empty_total: int,
    already_checked: int,
    candidate_count: int,
    matched: list[dict],
    free_db_total: int,
    remaining_count: int,
    batch_files: list[Path],
    batch_sizes: list[int],
    cache_size_before: int,
    cache_size_after: int,
    gold_entries: int,
    rejected_examples: list[dict],
) -> str:
    exact = sum(1 for m in matched if m["score"] >= 0.999)
    fuzzy = len(matched) - exact
    random_examples = random.Random(RANDOM_SEED).sample(
        matched, k=min(10, len(matched))
    )
    random_examples.sort(key=lambda m: m["row_idx"])

    lines = [
        "# Stage 02 — Free Exercise DB Matching",
        "",
        f"- Дата запуска: `{now.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- Источник: `{FREE_DB_URL}`",
        f"- Записей в free-exercise-db: **{free_db_count}**",
        f"- Бэкенд сравнения строк: `{SIMILARITY_BACKEND}`",
        f"- Публичный кэш: `{CACHE_PATH.relative_to(RESEARCH_DIR.parent).as_posix()}`",
        (
            f"- Бэкап кэша: `{backup_path.relative_to(RESEARCH_DIR.parent).as_posix()}`"
            if backup_path
            else "- Бэкап кэша: не требовался (файл отсутствовал)"
        ),
        "",
        "## Итоги",
        "",
        "| Показатель | Значение |",
        "|---|---:|",
        f"| Строк в `silver_pool` | {total_silver} |",
        f"| Пустых `Desc` в `silver_pool` | {empty_total} |",
        f"| Уже отмечено `checked=true` в кэше | {already_checked} |",
        f"| Кандидатов на локальный матчинг | {candidate_count} |",
        f"| **Закрыто через free-exercise-db (всего)** | **{free_db_total}** |",
        f"| Из них сматчено в этом запуске | {len(matched)} |",
        f"| Осталось на субагентов | {remaining_count} |",
        f"| Батчей по {BATCH_SIZE} упражнений | {len(batch_files)} |",
        f"| Записей в кэше до / после | {cache_size_before} / {cache_size_after} |",
        f"| Gold-записей сохранено без изменений | {gold_entries} |",
        "",
        "## Методика",
        "",
        "1. `Title` нормализуется: lower-case, удаление пунктуации, снятие "
        "программных префиксов (`FYR2`, `Holman`, `HM`, `30 Arms`, `30 Chest`, "
        "`30 Legs`, `30 Shoulders`, `MetaBurn`, `Taylor`, `UNS`, `TBS`, "
        "`Dumbbell Fix`, `Muscle Beach`, `CM` и наблюдаемых вариантов `FYR`, "
        "`UN`, `UP`, `KV`, `30 Back` и т.п.).",
        "2. Сходство считается по нормализованной строке через "
        f"`{SIMILARITY_BACKEND}`.",
        "3. Матч принимается при `score >= 0.90`; либо при `score >= 0.84`, "
        "если совместимы `Equipment` и `BodyPart` (с учётом primary/secondary "
        "мышц free-exercise-db).",
        "4. Дополнительные защиты от ложных совпадений: названия должны "
        "состоять из общих содержательных токенов (в одну или другую сторону), "
        "не содержать антонимичных модификаторов (`incline`/`decline`, "
        "`front`/`rear`, `barbell`/`dumbbell`, `seated`/`standing` и т.п.) "
        "и не терять паттерн-образующие слова (`jump`, `split`, `plyo`, "
        "`isometric` и т.п.).",
        "5. `instructions` склеиваются в 2–4 предложения (до ~500 символов); "
        "служебные фразы вида `Repeat for ...` отбрасываются, если остаётся "
        "достаточно информативных предложений.",
        "",
        "## Примеры сматченных пар",
        "",
        "| # | row_idx | Title | free_exercise_db.name | score | Equipment | BodyPart |",
        "|---:|---:|---|---|---:|---|---|",
    ]

    for i, item in enumerate(random_examples, start=1):
        lines.append(
            "| {i} | {row} | {title} | {name} | {score:.3f} | {eq} | {bp} |".format(
                i=i,
                row=item["row_idx"],
                title=_md(item["title"]),
                name=_md(item["name"]),
                score=item["score"],
                eq=_md(item["equipment_row"]),
                bp=_md(item["bodypart_row"]),
            )
        )

    lines += [
        "",
        f"В этом запуске: точных совпадений (`score >= 0.999`) — **{exact}**, "
        f"нечётких (`0.84 <= score < 0.999`) — **{fuzzy}**.",
        "",
    ]

    if rejected_examples:
        lines += [
            "## Примеры отклонённых кандидатов",
            "",
            "Показывают, как сработали защиты от ложных совпадений.",
            "",
            "| row_idx | Title | Кандидат | score | Причина |",
            "|---:|---|---|---:|---|",
        ]
        for item in rejected_examples:
            lines.append(
                "| {row} | {title} | {name} | {score:.3f} | {reason} |".format(
                    row=item["row_idx"],
                    title=_md(item["title"]),
                    name=_md(item["name"]),
                    score=item["score"],
                    reason=_md(item["reason"]),
                )
            )
        lines.append("")

    lines += [
        "## Батчи для субагентов",
        "",
        f"Каталог: `{BATCH_DIR.relative_to(RESEARCH_DIR.parent).as_posix()}/`",
        "",
        "| Файл | Упражнений |",
        "|---|---:|",
    ]
    for path, size in zip(batch_files, batch_sizes):
        lines.append(f"| `{path.name}` | {size} |")
    lines += [
        "",
        f"Итого: **{remaining_count}** строк в **{len(batch_files)}** батчах.",
        "",
        "## Примечания",
        "",
        "- Записи `gold_dev` / `gold_test` в `enriched_descriptions.json` не "
        "перезаписывались: скрипт добавляет только новые ключи `silver_pool`.",
        "- Совпавшие строки получают `found=true`, `checked=true`, "
        '`conflict=""`, `split="silver_pool"`, `source="free_exercise_db"`.',
        "- Несматченные строки остаются в батчах; их обрабатывают субагенты "
        "на следующих шагах.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Stage 02 / Step 0: free-exercise-db matching")
    print(f"  проект: {RESEARCH_DIR}")

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"Не найден {SPLIT_PATH}")

    # 1. Бэкап.
    backup_path = backup_cache(CACHE_PATH)

    # 2. free-exercise-db.
    free_db = ensure_free_exercise_db(FREE_DB_PATH)
    candidate_names = [normalize_title(item.get("name", "")) for item in free_db]
    candidate_tokens = [tokenize_title(item.get("name", "")) for item in free_db]

    # 3. silver_pool и кэш.
    silver = pd.read_csv(SPLIT_PATH)
    silver = silver.sort_values("row_idx").reset_index(drop=True)
    silver["has_desc_bool"] = silver["has_desc"].map(as_bool)
    silver["desc_clean"] = silver["Desc"].fillna("").astype(str).str.strip()
    empty = silver[(~silver["has_desc_bool"]) & (silver["desc_clean"] == "")].copy()

    cache = load_cache(CACHE_PATH)
    cache_size_before = len(cache)
    gold_snapshot = {
        key: value
        for key, value in cache.items()
        if value.get("split") != "silver_pool"
    }
    gold_entries = len(gold_snapshot)

    def is_checked(row_idx: int) -> bool:
        entry = cache.get(str(row_idx))
        return bool(entry and entry.get("checked"))

    already_checked = int(empty["row_idx"].map(is_checked).sum())
    candidates = empty[~empty["row_idx"].map(is_checked)].copy()
    candidate_count = len(candidates)

    print(f"  silver_pool: {len(silver)} строк, пустых Desc: {len(empty)}")
    print(f"  уже checked: {already_checked}, к матчингу: {candidate_count}")

    # 4. Матчинг.
    matched: list[dict] = []
    rejected_examples: list[dict] = []

    for _, row in candidates.iterrows():
        cand, score, rejected, rejected_score = match_row(
            row, free_db, candidate_names, candidate_tokens
        )

        if cand is not None:
            description = build_description(cand)
            if len(description) < 40:
                # Слишком короткое/пустое описание не считаем полезным матчем.
                if rejected is not None:
                    rejected_examples.append(
                        {
                            "row_idx": int(row["row_idx"]),
                            "title": str(row["Title"]),
                            "name": str(rejected.get("name", "")),
                            "score": rejected_score,
                            "reason": "описание кандидата пустое или слишком короткое",
                        }
                    )
                continue

            row_idx = int(row["row_idx"])
            cache[str(row_idx)] = {
                "desc_enriched": description,
                "found": True,
                "checked": True,
                "conflict": "",
                "split": "silver_pool",
                "source": "free_exercise_db",
            }
            matched.append(
                {
                    "row_idx": row_idx,
                    "title": str(row["Title"]),
                    "name": str(cand.get("name", "")),
                    "score": score,
                    "equipment_row": str(row["Equipment"]),
                    "bodypart_row": str(row["BodyPart"]),
                }
            )
        elif rejected is not None:
            # Для отчёта сохраним только действительно близкие отклонённые пары.
            if rejected_score >= 0.84:
                reason_parts = []
                if not (
                    tokenize_title(rejected.get("name", "")) <= tokenize_title(row["Title"])
                    or tokenize_title(row["Title"])
                    <= tokenize_title(rejected.get("name", ""))
                ):
                    reason_parts.append("разный набор токенов")
                if has_modifier_conflict(
                    tokenize_title(row["Title"]),
                    tokenize_title(rejected.get("name", "")),
                ):
                    reason_parts.append("конфликт модификаторов")
                if rejected_score < 0.90:
                    if not equipment_compatible(
                        row["Equipment"], rejected.get("equipment")
                    ):
                        reason_parts.append("несовместимый Equipment")
                    if not bodypart_compatible(row["BodyPart"], rejected):
                        reason_parts.append("несовместимый BodyPart")
                rejected_examples.append(
                    {
                        "row_idx": int(row["row_idx"]),
                        "title": str(row["Title"]),
                        "name": str(rejected.get("name", "")),
                        "score": rejected_score,
                        "reason": ", ".join(reason_parts) or "не прошёл порог",
                    }
                )

    # Проверяем, что gold-записи не изменились.
    current_gold = {
        key: value
        for key, value in cache.items()
        if value.get("split") != "silver_pool"
    }
    if current_gold != gold_snapshot:
        raise AssertionError("Gold-записи в кэше изменились — это запрещено")

    save_cache(CACHE_PATH, cache)
    free_db_total = sum(
        1
        for entry in cache.values()
        if entry.get("split") == "silver_pool"
        and entry.get("source") == "free_exercise_db"
        and entry.get("found")
    )
    print(f"  сматчено через free-exercise-db: {len(matched)} (всего {free_db_total})")
    print(f"  кэш: {cache_size_before} -> {len(cache)} записей")

    # 5. Остаток на субагентов.
    def is_covered(row_idx: int) -> bool:
        entry = cache.get(str(row_idx))
        return bool(entry and entry.get("checked"))

    remaining = empty[~empty["row_idx"].map(is_covered)].copy()
    remaining = remaining.sort_values("row_idx").reset_index(drop=True)
    remaining_count = len(remaining)

    batch_files = write_batches(remaining, BATCH_DIR)
    batch_sizes = [
        len(json.loads(path.read_text(encoding="utf-8"))) for path in batch_files
    ]
    print(f"  осталось на субагентов: {remaining_count}")
    print(f"  батчей: {len(batch_files)} -> {BATCH_DIR}")

    # Для отчёта — 5 случайных отклонённых примеров с высоким score.
    rng = random.Random(RANDOM_SEED)
    rejected_examples = rejected_examples[:]
    rng.shuffle(rejected_examples)
    rejected_examples = rejected_examples[:5]

    # 6. Отчёт.
    report = build_report(
        now=datetime.now(),
        free_db_count=len(free_db),
        backup_path=backup_path,
        total_silver=len(silver),
        empty_total=len(empty),
        already_checked=already_checked,
        candidate_count=candidate_count,
        matched=matched,
        free_db_total=free_db_total,
        remaining_count=remaining_count,
        batch_files=batch_files,
        batch_sizes=batch_sizes,
        cache_size_before=cache_size_before,
        cache_size_after=len(cache),
        gold_entries=gold_entries,
        rejected_examples=rejected_examples,
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"  отчёт: {REPORT_PATH}")


if __name__ == "__main__":
    main()
