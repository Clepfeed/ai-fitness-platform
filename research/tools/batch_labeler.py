#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Пакетная разметка упражнений через внешний веб-чат Gemini.

Локальное веб-приложение (FastAPI + uvicorn + pandas, без внешних CDN):

    .\\venv\\Scripts\\python.exe research/tools/batch_labeler.py
    python research/tools/batch_labeler.py --port 8001
    python research/tools/batch_labeler.py --port 8001 --no-browser

Очереди:
  * Этап 1 — поиск описаний для строк без Desc:
    gold_test, silver_pool, gold_dev (только `has_desc == False`);
  * Этап 2 — разметка 14 меток:
    gold_dev, gold_test, silver_pool (неразмеченные строки).

Результаты:
  * gold_dev.csv / gold_test.csv обновляются на месте (схема не меняется);
  * silver_labeled.csv создаётся/дополняется отдельно, silver_pool.csv не меняется;
  * кэш описаний: research/data/caches/enriched_descriptions.json;
  * сырой лог ответов: research/data/caches/gemini_batches_cache.jsonl;
  * шаблоны промптов:
      research/artifacts/prompts/gemini_enrich_prompt.md,
      research/artifacts/prompts/gemini_batch_prompt.md;
  * стартовые бэкапы: research/data/caches/backups/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Пути и константы
# ---------------------------------------------------------------------------

TOOL_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = TOOL_DIR.parent
DATA_DIR = RESEARCH_DIR / "data" / "splits"
CACHE_DIR = RESEARCH_DIR / "data" / "caches"
BACKUP_DIR = CACHE_DIR / "backups"
PROMPT_DIR = RESEARCH_DIR / "artifacts" / "prompts"
PROMPT_PATH = PROMPT_DIR / "gemini_batch_prompt.md"
ENRICH_PROMPT_PATH = PROMPT_DIR / "gemini_enrich_prompt.md"
BATCH_LOG_PATH = CACHE_DIR / "gemini_batches_cache.jsonl"
ENRICHED_PATH = CACHE_DIR / "enriched_descriptions.json"

GOLD_DEV_PATH = DATA_DIR / "gold_dev.csv"
GOLD_TEST_PATH = DATA_DIR / "gold_test.csv"
SILVER_POOL_PATH = DATA_DIR / "silver_pool.csv"
SILVER_LABELED_PATH = DATA_DIR / "silver_labeled.csv"

STAGE_ENRICH = "enrich"
STAGE_LABEL = "label"
STAGES = (STAGE_ENRICH, STAGE_LABEL)
ENRICH_QUEUES = ("gold_test", "silver_pool", "gold_dev")
LABEL_QUEUES = ("gold_dev", "gold_test", "silver_pool")
ENRICH_BATCH_SIZES = (15, 20, 25)
LABEL_BATCH_SIZES = (30, 40, 50, 60, 75)
DEFAULT_ENRICH_BATCH_SIZE = 20
DEFAULT_LABEL_BATCH_SIZE = 60
TOTAL_ALL = 2909
ENRICH_TOTAL = 1550
MAX_LABELS = 4

LABEL_IDS: list[str] = [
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

LABEL_HINTS: dict[str, str] = {
    "knee_dominant": "приседания, жим ногами, разгибания ног — активное колено",
    "hip_dominant": "становая/RDL, hip thrust, leg curl, swing — разгибание бедра",
    "lunge_unilateral": "выпады, сплит-приседы, step-up, single-leg — односторонняя опора",
    "horizontal_push": "жим лёжа, отжимания, сведения рук (fly/crossover)",
    "vertical_push": "жим над головой, push-press, thruster, handstand push-up",
    "horizontal_pull": "тяга в наклоне, seated row, face pull",
    "vertical_pull": "подтягивания, тяга верхнего блока, пуловер на широчайшие",
    "core_flexion_ext": "скручивания, sit-up, подъёмы ног, back extension",
    "core_anti_movement": "планки, Pallof press, ab wheel, стабилизация корпуса",
    "rotation_spiral": "Russian twist, woodchopper, bicycle crunch, диагональные броски",
    "carry_locomotion": "farmer's walk, sled push/drag, бег, ползания",
    "explosive_plyometric": "прыжки, snatch, clean & jerk, слэмы, спринт",
    "mobility_stretch": "статический стретчинг, МФР, мобилизация суставов",
    "local_isolation": "бицепс, трицепс, икры, дельты, шраги, hip abduction",
}

GOLD_REQUIRED_COLUMNS = [
    "row_idx",
    "Title",
    "Desc",
    "has_desc",
    "Type",
    "BodyPart",
    "Equipment",
    "Level",
    "Is_Compound",
    *LABEL_IDS,
    "annotation_notes",
]

SILVER_BASE_COLUMNS = [
    "row_idx",
    "Title",
    "Desc",
    "has_desc",
    "Type",
    "BodyPart",
    "Equipment",
    "Level",
    "Is_Compound",
]

SILVER_COLUMNS = [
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
    *LABEL_IDS,
    "annotation_notes",
    "label_source",
]

QUEUE_META: dict[str, dict[str, Any]] = {
    "gold_dev": {
        "title": "gold_dev",
        "kind": "gold",
        "path": GOLD_DEV_PATH,
        "total": 150,
    },
    "gold_test": {
        "title": "gold_test",
        "kind": "gold",
        "path": GOLD_TEST_PATH,
        "total": 300,
    },
    "silver_pool": {
        "title": "silver_labeled",
        "kind": "silver",
        "path": SILVER_LABELED_PATH,
        "total": 2459,
    },
}

# 12 калибровочных few-shot. 2716 дополнительно закреплён правилом ниже.
FEW_SHOT_IDS = [
    "9",
    "32",
    "460",
    "657",
    "790",
    "976",
    "1296",
    "1554",
    "1595",
    "2422",
    "2461",
    "2796",
]

PROMPT_RULES: list[str] = [
    "Минимум 1 метка, максимум 4. Метка описывает паттерн движения, а не целевую мышцу.",
    "Главный источник истины — Title и Desc. Если Desc прямо противоречит Type/BodyPart/Equipment, верь Desc, а в note напиши `noise: ...`.",
    "Статические растяжки, стретчинг и МФР = строго одна метка `mobility_stretch`. Вторую метку можно добавлять только к динамическим мобилизационным движениям.",
    "`Reverse Fly`, `Back Fly`, `Tricep Extension`, `Bicep Curl`, `Curl`, `Lateral Raise`, `Shrug` = строго `local_isolation` (кроме составных названий с ` to `, где соединяются несколько паттернов).",
    "`Dumbbell Fly`, `Cable Crossover`, `Pec Deck` = строго `horizontal_push`, без `local_isolation`.",
    "`Plank Hand Tap` и `Stir-The-Pot` = `core_anti_movement`, НЕ `rotation_spiral`.",
    "`Pulse` и `Good Morning` = НЕ `explosive_plyometric`.",
    "`lunge_unilateral` ставится только вместе с `knee_dominant` или `hip_dominant`, а не вместо них.",
    "`Leg Extension` = `knee_dominant` + `local_isolation`; `Leg Curl` = `hip_dominant` + `local_isolation`.",
    "`Hip Thrust`, `Frog Pump`, `Glute Kickback`, `FYR2 Banded Frog Pump` = строго `hip_dominant` без `local_isolation`.",
    "`Kettlebell Swing` = строго `hip_dominant` + `explosive_plyometric`; `Ab Wheel Rollout` = строго `core_anti_movement`.",
    "`Push-press` = `vertical_push` + `explosive_plyometric` (без `knee_dominant`); `Thruster` = `knee_dominant` + `vertical_push`.",
    "`Overhead Squat` = `knee_dominant` + `core_anti_movement`; `Turkish Get-Up` = `core_anti_movement` + `lunge_unilateral` + `vertical_push`.",
    "`Farmer's Walk` / `Suitcase Carry` = `carry_locomotion` + `core_anti_movement`; `Sled Push` / `Sled Drag` = `carry_locomotion`.",
    "`Russian Twist` = `rotation_spiral`; `Bicycle Crunch` / `Oblique Crunch` = `core_flexion_ext` + `rotation_spiral`.",
    "`Face Pull` = `horizontal_pull`; `Pullover` с акцентом на Lats = `vertical_pull`.",
    "`Jump Squat` = `knee_dominant` + `explosive_plyometric`; `Snatch` / `Clean & Jerk` = `explosive_plyometric` + механический паттерн (`hip_dominant` и/или `vertical_push`).",
    "`Board Bench Press` = строго `horizontal_push`; `Incline Dumbbell Curl` = строго `local_isolation`.",
    "Если `Type=Stretching`, но в Desc описаны скручивания на пресс (`abs`, `crunch`, `rectus`, `sit-up`), ставь `core_flexion_ext` и `noise: Type=Stretching, по факту скручивания на пресс`.",
    "`Hug Knees To Chest`, `Dancer's Stretch`, `Upper Back Stretch` = `mobility_stretch`.",
    "`30 Shoulders Smith Machine Shoulder Press` ([2716]) = `vertical_push` (это якорь, не `local_isolation`).",
    "`Dumbbell Tricep Extension - Pronated Grip` = строго `local_isolation`.",
    "Не добавляй метку «на всякий случай». Лучше 1–2 точные метки, чем 4 приблизительных.",
]


# ---------------------------------------------------------------------------
# Блокировки, утилиты, резервные копии
# ---------------------------------------------------------------------------

_lock = threading.RLock()
_write_counts: dict[Path, int] = {}


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def _replace_with_retry(src: Path, dst: Path, attempts: int = 8) -> None:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:  # файл может быть открыт в Excel
            last_error = exc
            if attempt == attempts - 1:
                raise
            time.sleep(0.15)
    if last_error is not None:
        raise last_error


def _unique_backup_path(stem: str, suffix: str, tag: str = "") -> Path:
    base = BACKUP_DIR / f"{stem}_{_timestamp()}{tag}{suffix}"
    candidate = base
    counter = 1
    while candidate.exists():
        candidate = BACKUP_DIR / f"{base.stem}_{counter}{base.suffix}"
        counter += 1
    return candidate


def ensure_startup_backups() -> list[str]:
    """Копирует изменяемые файлы в caches/backups при старте сервера."""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    for path in (GOLD_DEV_PATH, GOLD_TEST_PATH, SILVER_LABELED_PATH, ENRICHED_PATH):
        if not path.exists():
            print(f"[backup] пропуск (нет файла): {path}")
            continue
        dest = _unique_backup_path(path.stem, path.suffix, "_startup")
        shutil.copy2(path, dest)
        created.append(str(dest))
        print(f"[backup] создан {dest}")
    return created


def _backup_before_write(path: Path) -> None:
    if not path.exists():
        return
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    bak = path.with_name(path.name + ".bak")
    if not bak.exists():
        shutil.copy2(path, bak)
    count = _write_counts.get(path, 0) + 1
    _write_counts[path] = count
    if count == 1 or count % 25 == 0:
        dest = _unique_backup_path(path.stem, path.suffix, f"_auto{count:03d}")
        shutil.copy2(path, dest)
        print(f"[backup] {dest}")


# ---------------------------------------------------------------------------
# CSV: чтение, нормализация, атомарная запись
# ---------------------------------------------------------------------------

def _text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.casefold() in {"nan", "none", "<na>"}:
        return ""
    return text


def _norm_label(value: Any) -> str:
    text = _text(value)
    if text in {"1", "1.0", "1.00", "true", "True", "TRUE"}:
        return "1"
    if text in {"0", "0.0", "0.00", "false", "False", "FALSE"}:
        return "0"
    return ""


def _truthy(value: Any) -> bool:
    return _text(value).casefold() in {"1", "1.0", "true", "yes", "y", "да"}


def _row_key(value: Any) -> str:
    text = _text(value)
    match = re.fullmatch(r"(\d+)(?:\.0+)?", text)
    return str(int(match.group(1))) if match else text


def _json_id(value: Any) -> int | str:
    key = _row_key(value)
    return int(key) if key.isdigit() else key


def _sort_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.reset_index(drop=True)

    def sort_key(value: Any) -> tuple[int, int, str]:
        text = _text(value)
        if re.fullmatch(r"\d+(?:\.0+)?", text):
            return (0, int(float(text)), "")
        return (1, 0, text)

    order = sorted(range(len(df)), key=lambda i: sort_key(df.iloc[i]["row_idx"]))
    return df.iloc[order].reset_index(drop=True)


def _read_csv(path: Path, required: Iterable[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Файл не найден: {path}")
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001 - показываем причину в UI
        raise HTTPException(status_code=500, detail=f"Не удалось прочитать {path.name}: {exc}") from exc
    if required is not None:
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise HTTPException(
                status_code=500,
                detail=f"В {path.name} отсутствуют столбцы: {', '.join(missing)}",
            )
    return df


def _load_silver_labeled() -> pd.DataFrame:
    if not SILVER_LABELED_PATH.exists():
        return pd.DataFrame(columns=SILVER_COLUMNS)
    if SILVER_LABELED_PATH.stat().st_size == 0:
        return pd.DataFrame(columns=SILVER_COLUMNS)
    df = _read_csv(SILVER_LABELED_PATH)
    changed = False
    for column in SILVER_COLUMNS:
        if column not in df.columns:
            df[column] = ""
            changed = True
    if changed:
        df = df[SILVER_COLUMNS].copy()
    return df[SILVER_COLUMNS].copy()


def _row_sort_key(key: str) -> tuple[int, int, str]:
    return (0, int(key), "") if key.isdigit() else (1, 0, key)


def _row_has_desc(row: pd.Series) -> bool:
    raw = _text(row.get("has_desc", ""))
    if raw:
        return _truthy(raw)
    return bool(_text(row.get("Desc", "")))


def _empty_enriched_entry(split: str = "") -> dict[str, Any]:
    return {
        "desc_enriched": "",
        "found": False,
        "checked": False,
        "conflict": "",
        "split": split,
    }


def _load_enriched() -> dict[str, dict[str, Any]]:
    if not ENRICHED_PATH.exists() or ENRICHED_PATH.stat().st_size == 0:
        return {}
    try:
        data = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # noqa: BLE001 - кэш не должен ломать приложение
        print(f"[enriched] не удалось прочитать {ENRICHED_PATH}: {exc}")
        return {}

    raw = data.get("descriptions", data) if isinstance(data, dict) else {}
    if not isinstance(raw, dict):
        return {}

    result: dict[str, dict[str, Any]] = {}
    for raw_key, raw_value in raw.items():
        if not isinstance(raw_value, dict):
            continue
        key = _row_key(raw_key)
        if not key:
            continue
        found = _truthy(raw_value.get("found"))
        desc = _text(raw_value.get("desc_enriched", raw_value.get("desc", "")))
        if not found or not desc:
            found = False
            desc = ""
        result[key] = {
            "desc_enriched": desc,
            "found": found,
            "checked": _truthy(raw_value.get("checked")),
            "conflict": _text(raw_value.get("conflict", "")),
            "split": _text(raw_value.get("split", "")),
        }
    return result


def _write_enriched(cache: dict[str, dict[str, Any]]) -> None:
    ENRICHED_PATH.parent.mkdir(parents=True, exist_ok=True)
    ordered = {key: cache[key] for key in sorted(cache, key=_row_sort_key)}
    payload = json.dumps(ordered, ensure_ascii=False, indent=2)
    tmp = ENRICHED_PATH.with_name(f".{ENRICHED_PATH.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        tmp.write_text(payload + "\n", encoding="utf-8")
        _replace_with_retry(tmp, ENRICHED_PATH)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _effective_desc(row: pd.Series, cache: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Возвращает (desc_effective, desc_source) без изменения исходных CSV."""
    original = _text(row.get("Desc", ""))
    if _row_has_desc(row):
        return original, "original"
    entry = cache.get(_row_key(row.get("row_idx", "")))
    if entry and entry.get("found"):
        enriched = _text(entry.get("desc_enriched", ""))
        if enriched:
            return enriched, "gemini_search"
    return "", "not_found"


def _silver_desc_fields(
    row: pd.Series, cache: dict[str, dict[str, Any]]
) -> tuple[str, str]:
    """Поля desc_enriched / desc_source для silver_labeled."""
    entry = cache.get(_row_key(row.get("row_idx", "")))
    enriched = _text(entry.get("desc_enriched", "")) if entry and entry.get("found") else ""
    if _row_has_desc(row):
        return enriched, "original"
    if enriched:
        return enriched, "gemini_search"
    return "", "not_found"


def _build_enrich_source_df(queue: str) -> pd.DataFrame:
    meta = QUEUE_META.get(queue)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Неизвестная очередь: {queue}")
    if meta["kind"] == "gold":
        df = _read_csv(meta["path"], required=GOLD_REQUIRED_COLUMNS)
    else:
        df = _read_csv(SILVER_POOL_PATH, required=SILVER_BASE_COLUMNS)
    mask = df.apply(lambda row: not _row_has_desc(row), axis=1)
    return _sort_rows(df[mask].copy())


def _build_enrich_queue_df(queue: str, retry_found_false: bool = False) -> pd.DataFrame:
    df = _build_enrich_source_df(queue)
    cache = _load_enriched()

    def include(row: pd.Series) -> bool:
        entry = cache.get(_row_key(row.get("row_idx", "")))
        if not entry:
            return True
        if not entry.get("checked"):
            return True
        if retry_found_false and not entry.get("found"):
            return True
        return False

    mask = df.apply(include, axis=1)
    return df[mask].reset_index(drop=True)


def _complete_mask(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series([], dtype=bool)
    mask = pd.Series(True, index=df.index)
    for label in LABEL_IDS:
        if label not in df.columns:
            return pd.Series([False] * len(df), index=df.index)
        mask &= df[label].map(lambda value: _norm_label(value) in {"0", "1"})
    return mask


def _positive_labels(row: pd.Series) -> list[str]:
    return [label for label in LABEL_IDS if _norm_label(row.get(label, "")) == "1"]


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    _backup_before_write(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        _replace_with_retry(tmp, path)
    except PermissionError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Не удалось перезаписать {path.name}. Закройте файл в Excel и повторите.",
        ) from exc
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _export_excel(df: pd.DataFrame, path: Path) -> str:
    try:
        import openpyxl  # noqa: F401
    except Exception:  # noqa: BLE001 - openpyxl опционален
        return f"{path.name} не обновлён: openpyxl недоступен (CSV сохранён в utf-8-sig)"
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}.xlsx")
    try:
        df.to_excel(tmp, index=False)
        _replace_with_retry(tmp, path)
        return f"{path.name} обновлён"
    except PermissionError:
        return f"{path.name} не обновлён: закройте файл в Excel"
    except Exception as exc:  # noqa: BLE001 - xlsx не должен ломать сохранение
        return f"{path.name} не обновлён: {exc.__class__.__name__}"
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Очереди и прогресс
# ---------------------------------------------------------------------------

def _filter_with_desc(df: pd.DataFrame, cache: dict[str, dict[str, Any]]) -> pd.DataFrame:
    if df.empty:
        return df
    mask = df.apply(lambda row: bool(_effective_desc(row, cache)[0]), axis=1)
    return df[mask].copy()


def _build_queue_df(queue: str, only_with_desc: bool = False) -> pd.DataFrame:
    meta = QUEUE_META.get(queue)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Неизвестная очередь: {queue}")

    if meta["kind"] == "gold":
        df = _read_csv(meta["path"], required=GOLD_REQUIRED_COLUMNS)
        unlabeled = df[~_complete_mask(df)].copy()
    else:
        pool = _read_csv(SILVER_POOL_PATH, required=SILVER_BASE_COLUMNS)
        labeled = _load_silver_labeled()
        if labeled.empty:
            done_keys: set[str] = set()
        else:
            done_keys = set(
                labeled.loc[_complete_mask(labeled), "row_idx"].map(_row_key)
            )
        pool_keys = pool["row_idx"].map(_row_key)
        unlabeled = pool[~pool_keys.isin(done_keys)].copy()

    if only_with_desc:
        unlabeled = _filter_with_desc(unlabeled, _load_enriched())
    return _sort_rows(unlabeled)


def _compute_enrichment_stats() -> dict[str, Any]:
    cache = _load_enriched()
    per_split: dict[str, dict[str, int]] = {}
    total_empty = 0
    total_checked = 0
    total_found = 0
    total_not_found = 0
    total_conflicts = 0

    for queue in ENRICH_QUEUES:
        source = _build_enrich_source_df(queue)
        stats = {
            "empty": len(source),
            "checked": 0,
            "found": 0,
            "not_found": 0,
            "conflicts": 0,
        }
        for _, row in source.iterrows():
            entry = cache.get(_row_key(row.get("row_idx", "")))
            if not entry or not entry.get("checked"):
                continue
            stats["checked"] += 1
            if entry.get("found") and _text(entry.get("desc_enriched", "")):
                stats["found"] += 1
            else:
                stats["not_found"] += 1
            if _text(entry.get("conflict", "")):
                stats["conflicts"] += 1
        stats["unchecked"] = stats["empty"] - stats["checked"]
        per_split[queue] = stats
        total_empty += stats["empty"]
        total_checked += stats["checked"]
        total_found += stats["found"]
        total_not_found += stats["not_found"]
        total_conflicts += stats["conflicts"]

    original_desc = TOTAL_ALL - total_empty
    return {
        "total": TOTAL_ALL,
        "total_empty": total_empty,
        "total_original_desc": original_desc,
        "checked": total_checked,
        "unchecked": total_empty - total_checked,
        "found": total_found,
        "not_found": total_not_found,
        "conflicts": total_conflicts,
        "percent_found": round(total_found / total_empty * 100, 1) if total_empty else 0.0,
        "coverage_percent": round((original_desc + total_found) / TOTAL_ALL * 100, 1)
        if TOTAL_ALL
        else 0.0,
        "per_split": per_split,
    }


def _compute_progress() -> dict[str, Any]:
    progress: dict[str, Any] = {}

    for queue in ("gold_dev", "gold_test"):
        df = _read_csv(QUEUE_META[queue]["path"], required=GOLD_REQUIRED_COLUMNS)
        labeled = int(_complete_mask(df).sum())
        total = len(df)
        progress[queue] = {
            "labeled": labeled,
            "total": total,
            "percent": round(labeled / total * 100, 1) if total else 0.0,
        }

    pool = _read_csv(SILVER_POOL_PATH, required=SILVER_BASE_COLUMNS)
    labeled = _load_silver_labeled()
    pool_keys = set(pool["row_idx"].map(_row_key))
    if labeled.empty:
        done_keys: set[str] = set()
    else:
        done_keys = set(
            labeled.loc[_complete_mask(labeled), "row_idx"].map(_row_key)
        ) & pool_keys
    total = len(pool)
    done = len(done_keys)
    progress["silver_pool"] = {
        "labeled": done,
        "total": total,
        "percent": round(done / total * 100, 1) if total else 0.0,
    }
    progress["enrichment"] = _compute_enrichment_stats()
    return progress


# ---------------------------------------------------------------------------
# Компактные строки, few-shot и промпт
# ---------------------------------------------------------------------------

def _cell(row: pd.Series, column: str) -> str:
    return _text(row.get(column, "")) or "—"


def _preview(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", _text(value))
    if not text:
        return ""
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _compound_label(row: pd.Series) -> str:
    raw = _text(row.get("Is_Compound", "")).casefold()
    if raw in {"1", "1.0", "true", "yes"}:
        return "Compound"
    if raw in {"0", "0.0", "false", "no"}:
        return "Isolation"
    return _text(row.get("Is_Compound", "")) or "—"


def _compact_row_line(
    row: pd.Series,
    desc_limit: int = 280,
    desc_override: str | None = None,
) -> str:
    source = desc_override if desc_override is not None else row.get("Desc", "")
    desc = _preview(source, desc_limit)
    if not desc:
        desc = "(empty)"
    return (
        f"[{_cell(row, 'row_idx')}] {_cell(row, 'Title')} "
        f"| Type: {_cell(row, 'Type')} "
        f"| BodyPart: {_cell(row, 'BodyPart')} "
        f"| Equipment: {_cell(row, 'Equipment')} "
        f"| {_compound_label(row)} "
        f"| Desc: {desc}"
    )


def _compact_enrich_line(row: pd.Series) -> str:
    return (
        f"[{_cell(row, 'row_idx')}] {_cell(row, 'Title')} "
        f"| Type: {_cell(row, 'Type')} "
        f"| BodyPart: {_cell(row, 'BodyPart')} "
        f"| Equipment: {_cell(row, 'Equipment')} "
        f"| {_compound_label(row)}"
    )


def _select_few_shots() -> list[pd.Series]:
    df = _read_csv(GOLD_DEV_PATH, required=GOLD_REQUIRED_COLUMNS)
    labeled = df[_complete_mask(df)].copy()
    if labeled.empty:
        return []

    by_key = {_row_key(row["row_idx"]): row for _, row in labeled.iterrows()}
    chosen: list[pd.Series] = []
    seen: set[str] = set()

    def add(key: str) -> None:
        row = by_key.get(key)
        if row is not None and key not in seen:
            chosen.append(row)
            seen.add(key)

    for key in FEW_SHOT_IDS:
        add(key)

    if len(chosen) < 12:
        candidates = list(labeled.iterrows())
        candidates.sort(
            key=lambda item: (
                0 if _text(item[1].get("annotation_notes", "")) else 1,
                -len(_positive_labels(item[1])),
                _row_key(item[1].get("row_idx", "")),
            )
        )
        for _, row in candidates:
            if len(chosen) >= 12:
                break
            add(_row_key(row.get("row_idx", "")))

    return chosen[:12]


def _labels_block() -> str:
    return "\n".join(f"- `{label}` — {LABEL_HINTS[label]}" for label in LABEL_IDS)


def _rules_text() -> str:
    rules = "\n".join(f"{number}. {rule}" for number, rule in enumerate(PROMPT_RULES, 1))
    return (
        "Ты — эксперт по биомеханике и фитнесу. Разметь упражнения multi-label "
        "по 14 паттернам движения.\n\n"
        "Допустимые метки (используй только эти точные ID, без синонимов):\n"
        f"{_labels_block()}\n\n"
        "Жёсткие правила:\n"
        f"{rules}"
    )


def _build_prompt(queue: str, batch_df: pd.DataFrame) -> str:
    cache = _load_enriched()
    examples = _select_few_shots()
    parts: list[str] = [
        _rules_text(),
        "",
        "## Калибровочные few-shot примеры",
        "Ниже — уже проверенная разметка gold_dev. Повторяй логику, а не копируй метки.",
        "",
    ]

    if examples:
        for number, row in enumerate(examples, 1):
            labels = _positive_labels(row)
            note = _text(row.get("annotation_notes", ""))
            answer = json.dumps(
                {
                    "id": _json_id(row.get("row_idx", "")),
                    "labels": labels,
                    "note": note,
                },
                ensure_ascii=False,
            )
            desc, _source = _effective_desc(row, cache)
            parts.append(f"### Пример {number}")
            parts.append(f"Вход: {_compact_row_line(row, desc_limit=260, desc_override=desc)}")
            parts.append(f"Выход: {answer}")
            parts.append("")
    else:
        parts.append("_Проверенных примеров пока нет — опирайся на правила выше._")
        parts.append("")

    parts += [
        "## Дополнительный якорь",
        "Вход: [2716] 30 Shoulders Smith Machine Shoulder Press | Type: Strength "
        "| BodyPart: Shoulders | Equipment: Machine | Isolation | Desc: (empty)",
        'Выход: {"id": 2716, "labels": ["vertical_push"], "note": ""}',
        "",
    ]

    parts.append(f"## Батч для разметки ({queue}, строк: {len(batch_df)})")
    parts.append(
        "Каждая строка — одно упражнение. `row_idx` в квадратных скобках — это `id` "
        "для ответа. Описание берётся из `Desc`; если `Desc: (empty)`, опирайся на "
        "название и метаданные."
    )
    parts.append("")
    if batch_df.empty:
        parts.append("(в батче нет неразмеченных строк — верни пустой массив [])")
    else:
        for _, row in batch_df.iterrows():
            desc, _source = _effective_desc(row, cache)
            parts.append(_compact_row_line(row, desc_override=desc))

    parts += [
        "",
        "## Формат ответа",
        "Верни СТРОГО один блок кода ```json ... ``` и ничего вне него.",
        "Внутри — JSON-массив компактных объектов. Для каждой строки батча обязателен свой объект:",
        "```json",
        '[{"id": 123, "labels": ["knee_dominant", "lunge_unilateral"], "note": ""}, ...]',
        "```",
        "Поля: `id` — целое число из `row_idx`; `labels` — массив из 1–4 точных ID; "
        "`note` — пустая строка для очевидных случаев, иначе `conf=medium; ...`, "
        "`conf=low; ...` или `noise: ...`.",
        "Не добавляй markdown-таблицы, пояснения и текст вокруг JSON. Не пропускай строки.",
    ]
    return "\n".join(parts).strip() + "\n"


def _write_prompt(text: str) -> None:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROMPT_PATH.with_name(f".{PROMPT_PATH.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        _replace_with_retry(tmp, PROMPT_PATH)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _enrich_rules_text() -> str:
    return (
        "Ты — исследовательский ассистент по фитнесу. Для каждого упражнения "
        "нужно найти или восстановить краткое английское описание техники по открытым "
        "источникам.\n\n"
        "Правила:\n"
        "1. Используй веб-поиск, если он доступен. Проверяй открытые источники, а не "
        "угадывай по названию.\n"
        "2. Для брендовых и программных префиксов `FYR2`, `Holman`, `HM`, `30 Arms`, "
        "`MetaBurn`, `Taylor`, `UNS`, `TBS` ищи базовое или программное движение "
        "(например, вариант приседа, тяги, скручивания, мобильности), не выдумывай "
        "технику вслепую.\n"
        "3. Поле `desc` — строго на английском, 2–3 concise sentences in a neutral "
        "exercise-encyclopedia style. Опиши starting position, joint movement, plane of "
        "motion и primary muscles.\n"
        "4. Если надёжных данных нет — верни `\"found\": false` и `\"desc\": \"\"`.\n"
        "5. Поле `conflict` — только явное противоречие между найденным описанием и "
        "`Type`/`BodyPart`/`Equipment`. Если противоречия нет — `\"conflict\": \"\"`.\n"
        "6. Не добавляй предположения, маркетинговые формулировки и русский текст в `desc`.\n"
        "7. Не выполняй разметку по таксономии — только описание движения."
    )


def _build_enrich_prompt(queue: str, batch_df: pd.DataFrame) -> str:
    parts: list[str] = [
        _enrich_rules_text(),
        "",
        f"## Батч для поиска описаний ({queue}, строк: {len(batch_df)})",
        "У этих строк нет исходного `Desc`. Для каждой строки нужен английский текст описания.",
        "",
    ]
    if batch_df.empty:
        parts.append("(в батче нет строк без Desc — верни пустой массив [])")
    else:
        for _, row in batch_df.iterrows():
            parts.append(_compact_enrich_line(row))

    parts += [
        "",
        "## Формат ответа",
        "Верни СТРОГО один блок кода ```json ... ``` и ничего вне него.",
        "Внутри — JSON-массив объектов. Для каждой строки батча обязателен свой объект:",
        "```json",
        '[{"id": 123, "found": true, "desc": "Start in a ... The movement ...", "conflict": ""}, ...]',
        "```",
        "Поля: `id` — целое число из `row_idx`; `found` — boolean; `desc` — строка "
        "(английский, 2–3 предложения); `conflict` — строка или пустая строка.",
        "Не пропускай строки. Если данных нет, всё равно верни объект с `found: false`.",
    ]
    return "\n".join(parts).strip() + "\n"


def _write_enrich_prompt(text: str) -> None:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = ENRICH_PROMPT_PATH.with_name(
        f".{ENRICH_PROMPT_PATH.name}.tmp-{os.getpid()}-{time.time_ns()}"
    )
    try:
        tmp.write_text(text, encoding="utf-8")
        _replace_with_retry(tmp, ENRICH_PROMPT_PATH)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Парсер ответа Gemini
# ---------------------------------------------------------------------------

def _balanced_slice(text: str, start: int, open_char: str, close_char: str) -> str | None:
    depth = 0
    in_string = False
    escaped = False
    for position in range(start, len(text)):
        char = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == open_char:
            depth += 1
        elif char == close_char:
            depth -= 1
            if depth == 0:
                return text[start : position + 1]
    return None


def _extract_json_payloads(text: str) -> list[str]:
    source = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    candidates: list[str] = []

    for match in re.finditer(r"```(?:json|JSON|javascript|js)?\s*\n?(.*?)```", source, re.DOTALL):
        value = match.group(1).strip()
        if value:
            candidates.append(value)

    stripped = source.strip()
    if stripped:
        candidates.append(stripped)

    for match in re.finditer(r"\[", source):
        value = _balanced_slice(source, match.start(), "[", "]")
        if value:
            candidates.append(value)
    for match in re.finditer(r"\{", source):
        value = _balanced_slice(source, match.start(), "{", "}")
        if value:
            candidates.append(value)

    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = candidate.strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


def _coerce_items(data: Any) -> list[Any] | None:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("items", "data", "labels", "rows", "results", "annotations"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        if "id" in data or "row_idx" in data:
            return [data]
        items: list[dict[str, Any]] = []
        for key, value in data.items():
            if not re.fullmatch(r"\d+(?:\.0+)?", str(key).strip()):
                continue
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("id", key)
                items.append(item)
            elif isinstance(value, list):
                items.append({"id": key, "labels": value})
        if items:
            return items
    return None


def _parse_response(text: str) -> list[Any]:
    last_error: Exception | None = None
    for candidate in _extract_json_payloads(text):
        try:
            data = json.loads(candidate)
        except Exception as exc:  # noqa: BLE001 - пробуем следующий кандидат
            last_error = exc
            continue
        items = _coerce_items(data)
        if items is not None:
            return items
    raise ValueError(
        "Не удалось найти JSON-массив в ответе. Вставь ответ Gemini целиком, "
        f"включая блок ```json ... ```. Причина: {last_error or 'нет JSON'}"
    )


def _normalize_labels(raw: Any) -> tuple[list[str], list[str]]:
    if isinstance(raw, str):
        parts: list[Any] = re.split(r"[,;|]", raw)
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        parts = []

    labels: list[str] = []
    duplicates: list[str] = []
    for part in parts:
        label = str(part).strip()
        if not label:
            continue
        if label in labels:
            duplicates.append(label)
        else:
            labels.append(label)
    return labels, duplicates


def _has_abs_words(desc: str) -> bool:
    return bool(
        re.search(
            r"\b(abs|abdominal|abdominals|crunch|crunching|sit[- ]?ups?|rectus|six[- ]?pack|oblique)\b",
            desc.casefold(),
        )
    )


def _collect_warnings(
    row: pd.Series, labels: list[str], desc_override: str | None = None
) -> list[str]:
    warnings: list[str] = []
    title = _text(row.get("Title", ""))
    title_lower = title.casefold()
    desc = _text(desc_override) if desc_override is not None else _text(row.get("Desc", ""))
    exercise_type = _text(row.get("Type", "")).casefold()
    selected = set(labels)

    if exercise_type == "stretching":
        if (len(labels) > 1 or "mobility_stretch" not in selected) and not _has_abs_words(desc):
            warnings.append(
                "Type=Stretching: ожидается ровно одна метка mobility_stretch "
                "(если Desc не про пресс/скручивания)"
            )

    has_combo = " to " in f" {title_lower} "
    isolation_words = ("reverse fly", "back fly", "tricep", "bicep", "curl", "lateral raise", "shrug")
    if not has_combo and any(word in title_lower for word in isolation_words):
        bad = selected & {"horizontal_pull", "horizontal_push", "vertical_pull"}
        if bad:
            warnings.append(
                "Название похоже на изоляцию, но выбраны составные тяги/жимы: "
                + ", ".join(sorted(bad))
            )

    press_words = ("shoulder press", "bench press", "arnold press")
    if not has_combo and any(word in title_lower for word in press_words):
        if "local_isolation" in selected:
            warnings.append("Название похоже на жим, но выбрана local_isolation")

    if "lunge_unilateral" in selected and not (selected & {"knee_dominant", "hip_dominant"}):
        warnings.append("lunge_unilateral без knee_dominant/hip_dominant")

    if ("pulse" in title_lower or "good morning" in title_lower) and "explosive_plyometric" in selected:
        warnings.append("Pulse/Good Morning не должен получать explosive_plyometric")

    return warnings


def _validate_items(
    items: list[Any],
    expected_ids: list[str],
    queue_df: pd.DataFrame,
) -> dict[str, Any]:
    expected = list(dict.fromkeys(expected_ids))
    expected_set = set(expected)
    row_positions = {_row_key(value): index for index, value in enumerate(queue_df["row_idx"])}
    title_by_key = {
        _row_key(row["row_idx"]): _text(row.get("Title", ""))
        for _, row in queue_df.iterrows()
    }

    saved: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    returned_keys: set[str] = set()
    saved_keys: set[str] = set()
    cache = _load_enriched()

    for item in items:
        if not isinstance(item, dict):
            rejected.append({"id": "?", "title": "", "reason": "элемент ответа не является объектом"})
            continue

        raw_id = item.get("id", item.get("row_idx", item.get("rowId")))
        if raw_id is None:
            rejected.append({"id": "?", "title": "", "reason": "в объекте нет поля id"})
            continue

        key = _row_key(raw_id)
        returned_keys.add(key)
        title = title_by_key.get(key, "")

        if key not in expected_set:
            rejected.append({"id": key, "title": title, "reason": "id не относится к текущему батчу"})
            continue
        if key in saved_keys:
            rejected.append({"id": key, "title": title, "reason": "дубликат id в ответе"})
            continue

        labels, duplicates = _normalize_labels(item.get("labels"))
        if not labels:
            rejected.append({"id": key, "title": title, "reason": "пустой список labels"})
            continue
        if len(labels) > MAX_LABELS:
            rejected.append(
                {"id": key, "title": title, "reason": f"больше {MAX_LABELS} меток ({len(labels)})"}
            )
            continue

        unknown = [label for label in labels if label not in LABEL_IDS]
        if unknown:
            rejected.append(
                {
                    "id": key,
                    "title": title,
                    "reason": "неизвестные метки: " + ", ".join(unknown),
                }
            )
            continue

        position = row_positions.get(key)
        if position is None:
            rejected.append(
                {"id": key, "title": title, "reason": "строка уже размечена или отсутствует в очереди"}
            )
            continue

        row = queue_df.iloc[position]
        effective_desc, _source = _effective_desc(row, cache)
        row_warnings = _collect_warnings(row, labels, desc_override=effective_desc)
        if duplicates:
            row_warnings.append("дубликаты меток: " + ", ".join(sorted(set(duplicates))))

        note = _text(item.get("note", ""))
        saved.append(
            {
                "id": key,
                "title": title,
                "labels": labels,
                "note": note,
                "warnings": row_warnings,
            }
        )
        saved_keys.add(key)
        if row_warnings:
            warnings.append({"id": key, "title": title, "warnings": row_warnings})

    missing = [
        {"id": key, "title": title_by_key.get(key, ""), "reason": "нет в ответе Gemini"}
        for key in expected
        if key not in returned_keys
    ]
    lost_ids = [key for key in expected if key not in saved_keys]

    return {
        "saved": saved,
        "warnings": warnings,
        "rejected": rejected,
        "missing": missing,
        "lost_ids": lost_ids,
    }


# ---------------------------------------------------------------------------
# Сохранение результатов
# ---------------------------------------------------------------------------

def _validate_enrich_items(
    items: list[Any],
    expected_ids: list[str],
    queue_df: pd.DataFrame,
) -> dict[str, Any]:
    expected = list(dict.fromkeys(expected_ids))
    expected_set = set(expected)
    title_by_key = {
        _row_key(row["row_idx"]): _text(row.get("Title", ""))
        for _, row in queue_df.iterrows()
    }

    saved: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    returned_keys: set[str] = set()
    saved_keys: set[str] = set()

    for item in items:
        if not isinstance(item, dict):
            rejected.append({"id": "?", "title": "", "reason": "элемент ответа не является объектом"})
            continue

        raw_id = item.get("id", item.get("row_idx", item.get("rowId")))
        if raw_id is None:
            rejected.append({"id": "?", "title": "", "reason": "в объекте нет поля id"})
            continue

        key = _row_key(raw_id)
        returned_keys.add(key)
        title = title_by_key.get(key, "")

        if key not in expected_set:
            rejected.append({"id": key, "title": title, "reason": "id не относится к текущему батчу"})
            continue
        if key in saved_keys:
            rejected.append({"id": key, "title": title, "reason": "дубликат id в ответе"})
            continue

        desc = _text(item.get("desc", ""))
        found_raw = item.get("found", None)
        found = bool(desc) if found_raw is None else _truthy(found_raw)
        conflict = _text(item.get("conflict", ""))

        if found and not desc:
            rejected.append(
                {"id": key, "title": title, "reason": "found=true, но поле desc пустое"}
            )
            continue
        if not found:
            desc = ""

        saved.append(
            {
                "id": key,
                "title": title,
                "found": found,
                "desc": desc,
                "conflict": conflict,
            }
        )
        saved_keys.add(key)

    missing = [
        {"id": key, "title": title_by_key.get(key, ""), "reason": "нет в ответе Gemini"}
        for key in expected
        if key not in returned_keys
    ]
    lost_ids = [key for key in expected if key not in saved_keys]

    return {
        "saved": saved,
        "rejected": rejected,
        "missing": missing,
        "lost_ids": lost_ids,
    }


def _apply_gold_updates(queue: str, updates: list[dict[str, Any]]) -> str:
    path = QUEUE_META[queue]["path"]
    df = _read_csv(path, required=GOLD_REQUIRED_COLUMNS)
    positions = {_row_key(value): index for index, value in enumerate(df["row_idx"])}

    for update in updates:
        position = positions.get(update["id"])
        if position is None:
            continue
        for label in LABEL_IDS:
            df.at[position, label] = "1" if label in update["labels"] else "0"
        df.at[position, "annotation_notes"] = update["note"]

    _atomic_write_csv(df, path)
    return _export_excel(df, path.with_suffix(".xlsx"))


def _apply_silver_updates(
    updates: list[dict[str, Any]], cache: dict[str, dict[str, Any]]
) -> str:
    pool = _read_csv(SILVER_POOL_PATH, required=SILVER_BASE_COLUMNS)
    labeled = _load_silver_labeled()
    pool_positions = {_row_key(value): index for index, value in enumerate(pool["row_idx"])}
    labeled_positions = {_row_key(value): index for index, value in enumerate(labeled["row_idx"])}

    # Бэкфилл метаданных описаний для уже сохранённых строк.
    if not labeled.empty:
        for target, row in labeled.iterrows():
            key = _row_key(row.get("row_idx", ""))
            pool_position = pool_positions.get(key)
            if pool_position is None:
                continue
            enriched, source = _silver_desc_fields(pool.iloc[pool_position], cache)
            labeled.at[target, "desc_enriched"] = enriched
            labeled.at[target, "desc_source"] = source

    new_rows: list[dict[str, str]] = []
    for update in updates:
        position = pool_positions.get(update["id"])
        if position is None:
            continue
        source = pool.iloc[position]
        enriched, desc_source = _silver_desc_fields(source, cache)
        record = {column: _text(source.get(column, "")) for column in SILVER_BASE_COLUMNS}
        record["desc_enriched"] = enriched
        record["desc_source"] = desc_source
        for label in LABEL_IDS:
            record[label] = "1" if label in update["labels"] else "0"
        record["annotation_notes"] = update["note"]
        record["label_source"] = "gemini_batch"

        if update["id"] in labeled_positions:
            target = labeled_positions[update["id"]]
            for column, value in record.items():
                labeled.at[target, column] = value
        else:
            new_rows.append(record)

    if new_rows:
        labeled = pd.concat(
            [labeled, pd.DataFrame(new_rows, columns=SILVER_COLUMNS)],
            ignore_index=True,
        )

    labeled = labeled[SILVER_COLUMNS].drop_duplicates(subset=["row_idx"], keep="last")
    _atomic_write_csv(labeled, SILVER_LABELED_PATH)
    return f"{SILVER_LABELED_PATH.name} обновлён"


def _append_cache_log(record: dict[str, Any]) -> None:
    BATCH_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with BATCH_LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


# ---------------------------------------------------------------------------
# API-модели
# ---------------------------------------------------------------------------

class SavePayload(BaseModel):
    stage: str = STAGE_LABEL
    queue: str
    batch_ids: list[str] = Field(default_factory=list)
    response_text: str = ""
    append_warnings: bool = False
    dry_run: bool = False


def _handle_enrich_save(payload: SavePayload, requested_ids: list[str]) -> dict[str, Any]:
    if payload.queue not in ENRICH_QUEUES:
        raise HTTPException(status_code=404, detail=f"Очередь не для этапа 1: {payload.queue}")

    with _lock:
        source_df = _build_enrich_source_df(payload.queue)
        source_keys = set(source_df["row_idx"].map(_row_key))
        expected_ids = [key for key in requested_ids if key in source_keys]
        skipped_ids = [key for key in requested_ids if key not in source_keys]

        parse_error: str | None = None
        items: list[Any] = []
        try:
            items = _parse_response(payload.response_text)
        except ValueError as exc:
            parse_error = str(exc)

        validation = _validate_enrich_items(items, expected_ids, source_df)
        for key in skipped_ids:
            validation["rejected"].append(
                {
                    "id": key,
                    "title": "",
                    "reason": "строка не относится к этапу поиска описаний (есть Desc или нет в очереди)",
                }
            )

        if not payload.dry_run and validation["saved"]:
            cache = _load_enriched()
            for item in validation["saved"]:
                cache[item["id"]] = {
                    "desc_enriched": item["desc"] if item["found"] else "",
                    "found": item["found"],
                    "checked": True,
                    "conflict": item["conflict"],
                    "split": payload.queue,
                }
            _write_enriched(cache)

        found_count = sum(1 for item in validation["saved"] if item["found"])
        not_found_count = len(validation["saved"]) - found_count
        conflict_count = sum(1 for item in validation["saved"] if item["conflict"])

        if not payload.dry_run:
            _append_cache_log(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "stage": STAGE_ENRICH,
                    "queue": payload.queue,
                    "batch_size": len(expected_ids),
                    "batch_ids": expected_ids,
                    "saved": validation["saved"],
                    "rejected": validation["rejected"],
                    "missing": validation["missing"],
                    "found_count": found_count,
                    "not_found_count": not_found_count,
                    "conflict_count": conflict_count,
                    "parse_error": parse_error,
                    "raw_response": payload.response_text,
                }
            )

        progress = _compute_progress()

    return {
        "ok": parse_error is None,
        "stage": STAGE_ENRICH,
        "queue": payload.queue,
        "dry_run": payload.dry_run,
        "batch_size": len(expected_ids),
        "saved": validation["saved"],
        "saved_count": len(validation["saved"]),
        "found_count": found_count,
        "not_found_count": not_found_count,
        "conflict_count": conflict_count,
        "warnings": [],
        "rejected": validation["rejected"],
        "missing": validation["missing"],
        "lost_ids": validation["lost_ids"],
        "parse_error": parse_error,
        "xlsx_status": "",
        "progress": progress,
    }


def _handle_label_save(payload: SavePayload, requested_ids: list[str]) -> dict[str, Any]:
    if payload.queue not in LABEL_QUEUES:
        raise HTTPException(status_code=404, detail=f"Очередь не для этапа 2: {payload.queue}")

    with _lock:
        cache = _load_enriched()
        queue_df = _build_queue_df(payload.queue, only_with_desc=False)
        queue_keys = set(queue_df["row_idx"].map(_row_key))
        expected_ids = [key for key in requested_ids if key in queue_keys]
        skipped_ids = [key for key in requested_ids if key not in queue_keys]

        parse_error: str | None = None
        items: list[Any] = []
        try:
            items = _parse_response(payload.response_text)
        except ValueError as exc:
            parse_error = str(exc)

        validation = _validate_items(items, expected_ids, queue_df)
        for key in skipped_ids:
            validation["rejected"].append(
                {
                    "id": key,
                    "title": "",
                    "reason": "строка уже размечена или отсутствует в текущей очереди",
                }
            )

        updates = []
        for item in validation["saved"]:
            note = item["note"]
            if payload.append_warnings and item["warnings"]:
                warning_note = "warnings: " + "; ".join(item["warnings"])
                note = f"{note}; {warning_note}" if note else warning_note
            item["note"] = note
            updates.append(
                {
                    "id": item["id"],
                    "labels": item["labels"],
                    "note": note,
                }
            )

        xlsx_status = ""
        if not payload.dry_run and updates:
            if QUEUE_META[payload.queue]["kind"] == "gold":
                xlsx_status = _apply_gold_updates(payload.queue, updates)
            else:
                xlsx_status = _apply_silver_updates(updates, cache)

        if not payload.dry_run:
            _append_cache_log(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "stage": STAGE_LABEL,
                    "queue": payload.queue,
                    "batch_size": len(expected_ids),
                    "batch_ids": expected_ids,
                    "include_warnings": payload.append_warnings,
                    "saved": validation["saved"],
                    "warnings": validation["warnings"],
                    "rejected": validation["rejected"],
                    "missing": validation["missing"],
                    "parse_error": parse_error,
                    "xlsx_status": xlsx_status,
                    "raw_response": payload.response_text,
                }
            )

        progress = _compute_progress()

    return {
        "ok": parse_error is None,
        "stage": STAGE_LABEL,
        "queue": payload.queue,
        "dry_run": payload.dry_run,
        "batch_size": len(expected_ids),
        "saved": validation["saved"],
        "saved_count": len(validation["saved"]),
        "warnings": validation["warnings"],
        "rejected": validation["rejected"],
        "missing": validation["missing"],
        "lost_ids": validation["lost_ids"],
        "parse_error": parse_error,
        "xlsx_status": xlsx_status,
        "progress": progress,
    }


# ---------------------------------------------------------------------------
# HTML / CSS / JS
# ---------------------------------------------------------------------------

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Batch Labeler — Gemini</title>
<style>
:root {
  --bg: #f4f7fb;
  --panel: rgba(255,255,255,.95);
  --ink: #0f172a;
  --muted: #64748b;
  --line: #e2e8f0;
  --line-strong: #cbd5e1;
  --accent: #2563eb;
  --accent-2: #7c3aed;
  --ok: #047857;
  --warn: #b45309;
  --danger: #b91c1c;
  --radius: 16px;
  --shadow: 0 10px 30px rgba(15,23,42,.07);
  --mono: Consolas, "Cascadia Mono", Menlo, monospace;
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0; color: var(--ink);
  background:
    radial-gradient(1100px 560px at 6% -12%, #dbeafe 0%, transparent 58%),
    radial-gradient(900px 500px at 102% -4%, #f3e8ff 0%, transparent 55%),
    var(--bg);
  font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
}
button, input, textarea, select { font: inherit; }
button { color: inherit; }
button:focus-visible, textarea:focus-visible, select:focus-visible {
  outline: 3px solid rgba(37,99,235,.28); outline-offset: 2px;
}
.hidden { display: none !important; }
.app { min-height: 100vh; display: flex; flex-direction: column; }

/* top bar */
.topbar {
  display: flex; align-items: center; gap: 16px; flex-wrap: wrap;
  padding: 12px 22px; background: rgba(255,255,255,.9);
  border-bottom: 1px solid var(--line); backdrop-filter: blur(14px);
  position: sticky; top: 0; z-index: 20;
}
.brand { display: flex; align-items: center; gap: 11px; min-width: 220px; }
.logo {
  width: 42px; height: 42px; border-radius: 13px; display: grid; place-items: center;
  color: #fff; font-weight: 800; font-size: 14px; letter-spacing: -.04em;
  background: linear-gradient(135deg, #2563eb, #7c3aed);
  box-shadow: 0 8px 18px rgba(37,99,235,.26);
}
.brand h1 { margin: 0; font-size: 15px; letter-spacing: -.015em; }
.brand p { margin: 2px 0 0; font-size: 11px; color: var(--muted); }
.stage-switch {
  display: flex; gap: 3px; padding: 4px; background: #eef2f7;
  border: 1px solid var(--line); border-radius: 12px;
}
.stage-tab {
  border: 0; background: transparent; color: var(--muted); padding: 8px 11px;
  border-radius: 9px; font-size: 11.5px; font-weight: 700; cursor: pointer; white-space: nowrap;
}
.stage-tab:hover { color: var(--ink); background: rgba(255,255,255,.6); }
.stage-tab.active { color: var(--ink); background: #fff; box-shadow: 0 1px 5px rgba(15,23,42,.13); }
.tabs {
  display: flex; gap: 3px; padding: 4px; background: #eef2f7;
  border: 1px solid var(--line); border-radius: 12px;
}
.tab {
  border: 0; background: transparent; color: var(--muted); padding: 8px 12px;
  border-radius: 9px; font-size: 12px; font-weight: 700; cursor: pointer; white-space: nowrap;
}
.tab:hover { color: var(--ink); background: rgba(255,255,255,.6); }
.tab.active { color: var(--ink); background: #fff; box-shadow: 0 1px 5px rgba(15,23,42,.13); }
.overall { flex: 1 1 280px; min-width: 230px; }
.overall-head { display: flex; justify-content: space-between; gap: 10px; font-size: 11.5px; color: var(--muted); margin-bottom: 5px; }
.overall-head strong { color: var(--ink); font-variant-numeric: tabular-nums; }
.bar { height: 9px; border-radius: 999px; background: #e2e8f0; overflow: hidden; }
.bar > span { display: block; height: 100%; width: 0; border-radius: 999px; background: linear-gradient(90deg,#2563eb,#7c3aed); transition: width .25s ease; }
.bar.enrich > span { background: linear-gradient(90deg,#059669,#34d399); }

/* progress cards */
.progress-row { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 12px; padding: 14px 22px 0; }
.pcard { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 11px 13px; box-shadow: var(--shadow); }
.pcard-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; font-size: 12px; color: var(--muted); margin-bottom: 7px; }
.pcard-top strong { color: var(--ink); }
.pcard-top .pct { color: var(--accent); font-weight: 800; font-variant-numeric: tabular-nums; }
.pcard .bar { height: 7px; }
.pcard.gold_dev .bar > span { background: linear-gradient(90deg,#2563eb,#60a5fa); }
.pcard.gold_test .bar > span { background: linear-gradient(90deg,#7c3aed,#c084fc); }
.pcard.silver_pool .bar > span { background: linear-gradient(90deg,#d97706,#f59e0b); }
.pcard.enrichment .bar > span { background: linear-gradient(90deg,#059669,#34d399); }
.pcard.enrichment .pcard-top .pct { color: #059669; }

/* workspace */
.workspace { display: grid; grid-template-columns: minmax(0,1.12fr) minmax(0,1fr); gap: 14px; padding: 14px 22px 22px; flex: 1; min-height: 0; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: var(--radius); box-shadow: var(--shadow); display: flex; flex-direction: column; min-height: 0; overflow: hidden; }
.panel-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; padding: 14px 16px; border-bottom: 1px solid var(--line); flex-wrap: wrap; }
.panel-head h2 { margin: 0; font-size: 14px; letter-spacing: -.01em; }
.panel-head p { margin: 3px 0 0; color: var(--muted); font-size: 11.5px; max-width: 680px; }
.controls { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }
select { border: 1px solid var(--line-strong); background: #fff; border-radius: 9px; padding: 7px 9px; font-size: 12px; }

/* buttons */
.btn { display: inline-flex; align-items: center; justify-content: center; gap: 6px; border: 1px solid var(--line); background: #fff; border-radius: 10px; padding: 9px 12px; font-size: 12.5px; font-weight: 700; cursor: pointer; transition: .15s; white-space: nowrap; }
.btn:hover { background: #f8fafc; border-color: var(--line-strong); transform: translateY(-1px); }
.btn:active { transform: translateY(0); }
.btn:disabled { opacity: .45; cursor: not-allowed; transform: none; }
.btn-primary { color: #fff; border-color: transparent; background: linear-gradient(135deg,#2563eb,#4f46e5); box-shadow: 0 7px 18px rgba(37,99,235,.22); }
.btn-primary:hover { background: linear-gradient(135deg,#1d4ed8,#4338ca); }
.btn-ghost { background: rgba(255,255,255,.7); }
.btn-sm { padding: 6px 9px; font-size: 11.5px; border-radius: 8px; }

.batch-list { padding: 10px 12px 16px; overflow: auto; display: flex; flex-direction: column; gap: 8px; }
.row-card { border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px; background: #fff; }
.row-top { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.idx { font-family: var(--mono); font-size: 11px; font-weight: 800; color: #1d4ed8; background: #eff6ff; border: 1px solid #bfdbfe; padding: 2px 6px; border-radius: 6px; }
.row-top strong { font-size: 13px; }
.badge { font-size: 10.5px; font-weight: 700; color: #475569; background: #f1f5f9; border: 1px solid var(--line); border-radius: 999px; padding: 2px 7px; }
.badge.compound { color: #6d28d9; background: #f5f3ff; border-color: #ddd6fe; }
.badge.enriched { color: #047857; background: #ecfdf5; border-color: #a7f3d0; }
.badge.missing-desc { color: #b45309; background: #fffbeb; border-color: #fde68a; }
.row-meta { margin-top: 6px; display: flex; gap: 9px; flex-wrap: wrap; color: var(--muted); font-size: 11px; }
.row-desc { margin: 7px 0 0; color: #334155; font-size: 11.5px; line-height: 1.45; }
.empty { padding: 34px 16px; text-align: center; color: var(--muted); font-size: 13px; }

/* response panel */
.response-body { padding: 12px 14px 16px; display: flex; flex-direction: column; gap: 10px; min-height: 0; overflow: auto; }
details.prompt-box { border: 1px solid var(--line); border-radius: 10px; background: #f8fafc; padding: 8px 10px; }
details.prompt-box summary { cursor: pointer; font-size: 12px; font-weight: 700; color: #334155; }
pre.prompt-preview { margin: 8px 0 0; max-height: 190px; overflow: auto; white-space: pre-wrap; font-family: var(--mono); font-size: 10.5px; color: #334155; line-height: 1.45; }
textarea#responseInput { width: 100%; min-height: 210px; resize: vertical; border: 1px solid var(--line-strong); border-radius: 11px; padding: 11px 12px; background: #fff; font-family: var(--mono); font-size: 12px; line-height: 1.45; }
.actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.check { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); font-size: 11.5px; }
.check input { accent-color: var(--accent); }

/* results */
.result-box { border: 1px solid var(--line); border-radius: 12px; padding: 11px 12px; background: #fff; }
.result-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 9px; font-size: 13px; font-weight: 800; }
.result-stats { display: flex; gap: 7px; flex-wrap: wrap; margin-bottom: 10px; }
.statpill { font-size: 11px; font-weight: 700; border-radius: 999px; padding: 4px 9px; border: 1px solid var(--line); background: #f8fafc; color: #475569; }
.statpill.ok { color: #047857; background: #ecfdf5; border-color: #a7f3d0; }
.statpill.warn { color: #b45309; background: #fffbeb; border-color: #fde68a; }
.statpill.bad { color: #b91c1c; background: #fef2f2; border-color: #fecaca; }
.res-section { margin-top: 10px; }
.res-title { font-size: 11.5px; font-weight: 800; color: #334155; margin-bottom: 5px; text-transform: uppercase; letter-spacing: .04em; }
.res-row { border-left: 3px solid var(--line-strong); padding: 5px 0 5px 9px; margin-bottom: 5px; font-size: 11.5px; color: #334155; }
.res-row.warn { border-left-color: #f59e0b; }
.res-row.bad { border-left-color: #ef4444; }
.res-row.good { border-left-color: #10b981; }
.res-row .mono { font-family: var(--mono); color: #1d4ed8; }
.res-row ul { margin: 4px 0 0 16px; padding: 0; }
.res-row li { margin: 2px 0; }
.badge-label { display: inline-block; font-size: 10px; font-weight: 700; border-radius: 999px; padding: 2px 6px; margin: 2px 3px 0 0; background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
.parse-error { border: 1px solid #fecaca; background: #fef2f2; color: #991b1b; border-radius: 9px; padding: 9px 10px; font-size: 12px; line-height: 1.4; }
.desc-box { margin-top: 4px; color: #475569; line-height: 1.4; }

/* toast */
.toast { position: fixed; left: 50%; bottom: 22px; transform: translateX(-50%) translateY(14px); background: #0f172a; color: #fff; padding: 10px 14px; border-radius: 10px; font-size: 12px; font-weight: 600; opacity: 0; pointer-events: none; transition: .2s; z-index: 50; max-width: min(680px, 92vw); }
.toast.show { opacity: 1; transform: translateX(-50%) translateY(0); }
.toast.ok { background: #065f46; }
.toast.warn { background: #92400e; }
.toast.error { background: #991b1b; }

body.busy .btn, body.busy select, body.busy textarea { opacity: .55; pointer-events: none; }

@media (max-width: 1180px) {
  .progress-row { grid-template-columns: repeat(2, minmax(0,1fr)); }
}
@media (max-width: 1050px) {
  .workspace { grid-template-columns: 1fr; }
  .batch-list { max-height: 46vh; }
}
@media (max-width: 720px) {
  .progress-row { grid-template-columns: 1fr; }
  .topbar { gap: 10px; }
  .tabs, .stage-switch { width: 100%; overflow-x: auto; }
  .brand { min-width: 0; }
}
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <div class="logo">BL</div>
      <div>
        <h1>Batch Labeler</h1>
        <p>Двухэтапная разметка через Gemini</p>
      </div>
    </div>
    <div class="stage-switch" id="stageTabs">
      <button class="stage-tab active" data-stage="enrich" type="button">Этап 1: Поиск описаний (без Desc)</button>
      <button class="stage-tab" data-stage="label" type="button">Этап 2: Разметка паттернов (14 меток)</button>
    </div>
    <nav class="tabs" id="queueTabs"></nav>
    <div class="overall">
      <div class="overall-head">
        <span>Прогресс разметки</span>
        <strong id="overallText">— / 2909</strong>
      </div>
      <div class="bar"><span id="overallBar"></span></div>
      <div class="overall-head" style="margin-top:6px">
        <span>Обогащено описаний</span>
        <strong id="overallEnrichText">0 / 1550</strong>
      </div>
      <div class="bar enrich"><span id="overallEnrichBar"></span></div>
    </div>
  </header>

  <section class="progress-row">
    <div class="pcard gold_dev">
      <div class="pcard-top"><strong>gold_dev</strong><span id="pct-gold_dev" class="pct">0%</span></div>
      <div class="bar"><span id="bar-gold_dev"></span></div>
      <div class="pcard-top" style="margin:6px 0 0"><span id="card-gold_dev">0 / 150</span><span>строк</span></div>
    </div>
    <div class="pcard gold_test">
      <div class="pcard-top"><strong>gold_test</strong><span id="pct-gold_test" class="pct">0%</span></div>
      <div class="bar"><span id="bar-gold_test"></span></div>
      <div class="pcard-top" style="margin:6px 0 0"><span id="card-gold_test">0 / 300</span><span>строк</span></div>
    </div>
    <div class="pcard silver_pool">
      <div class="pcard-top"><strong>silver_labeled</strong><span id="pct-silver_pool" class="pct">0%</span></div>
      <div class="bar"><span id="bar-silver_pool"></span></div>
      <div class="pcard-top" style="margin:6px 0 0"><span id="card-silver_pool">0 / 2459</span><span>строк</span></div>
    </div>
    <div class="pcard enrichment">
      <div class="pcard-top"><strong>Описания Desc</strong><span id="pct-enrichment" class="pct">0%</span></div>
      <div class="bar"><span id="bar-enrichment"></span></div>
      <div class="pcard-top" style="margin:6px 0 0"><span id="card-enrichment">0 / 1550</span><span id="sub-enrichment">проверено: 0</span></div>
    </div>
  </section>

  <main class="workspace">
    <section class="panel batch-panel">
      <div class="panel-head">
        <div>
          <h2 id="batchTitle">Текущий батч</h2>
          <p id="batchSub">Загрузка…</p>
        </div>
        <div class="controls">
          <label for="sizeSelect" style="font-size:11.5px;color:var(--muted)">Размер батча</label>
          <select id="sizeSelect"></select>
          <label class="check hidden" id="retryWrap" title="Включить уже проверенные строки с found=false">
            <input type="checkbox" id="retryFoundFalse"> показать / перепрогнать found=false
          </label>
          <label class="check hidden" id="descFilterWrap" title="Показывать только строки с Desc или найденным desc_enriched">
            <input type="checkbox" id="onlyWithDesc" checked> только строки с описанием
          </label>
          <button class="btn btn-ghost" id="reloadBtn" type="button">Обновить</button>
        </div>
      </div>
      <div class="batch-list" id="batchList">
        <div class="empty">Загрузка очереди…</div>
      </div>
    </section>

    <section class="panel response-panel">
      <div class="panel-head">
        <div>
          <h2 id="responseTitle">Ответ Gemini</h2>
          <p id="responseHint">Вставь JSON-ответ и сохрани.</p>
        </div>
        <button class="btn btn-primary" id="copyBtn" type="button">Копировать промпт + батч</button>
      </div>
      <div class="response-body">
        <details class="prompt-box">
          <summary>Показать промпт для Gemini</summary>
          <pre class="prompt-preview" id="promptPreview">Загрузка…</pre>
        </details>
        <textarea id="responseInput" spellcheck="false" placeholder="Вставь сюда JSON-ответ Gemini (можно вместе с ```json ... ```)…"></textarea>
        <div class="actions">
          <button class="btn btn-primary" id="saveBtn" type="button">Проверить и сохранить</button>
          <button class="btn" id="pasteBtn" type="button">Вставить из буфера и проверить</button>
          <button class="btn btn-ghost" id="dryBtn" type="button">Только проверить</button>
          <label class="check hidden" id="appendWarningsWrap">
            <input type="checkbox" id="appendWarnings"> дописывать warnings в annotation_notes
          </label>
        </div>
        <div class="result-box hidden" id="resultBox"></div>
      </div>
    </section>
  </main>
</div>
<div class="toast" id="toast"></div>

<script>
const STAGE_META = {
  enrich: {
    title: "Этап 1: Поиск описаний (без Desc)",
    queues: ["gold_test", "silver_pool", "gold_dev"],
    defaultQueue: "gold_test",
    sizes: [15, 20, 25],
    defaultSize: 20,
    responseTitle: "Ответ Gemini — описания",
    responseHint: "Вставь JSON с found/desc/conflict. Ответы сохранятся в enriched_descriptions.json; исходные Desc/has_desc не меняются.",
    saveLabel: "Проверить и сохранить описания",
  },
  label: {
    title: "Этап 2: Разметка паттернов (14 меток)",
    queues: ["gold_dev", "gold_test", "silver_pool"],
    defaultQueue: "gold_dev",
    sizes: [30, 40, 50, 60, 75],
    defaultSize: 60,
    responseTitle: "Ответ Gemini — 14 меток",
    responseHint: "Вставь JSON-ответ и сохрани. Валидные строки попадут в файл, потерянные останутся в очереди.",
    saveLabel: "Проверить и сохранить",
  },
};

const state = {
  stage: "enrich",
  queue: "gold_test",
  size: 20,
  batchIds: [],
  prompt: "",
  busy: false,
  onlyWithDesc: true,
  retryFoundFalse: false,
};

const $ = (id) => document.getElementById(id);

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[ch]));
}

let toastTimer = null;
function toast(message, kind = "info") {
  const el = $("toast");
  el.textContent = message;
  el.className = "toast show " + kind;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.className = "toast"; }, 4200);
}

function setBusy(value) {
  state.busy = value;
  document.body.classList.toggle("busy", value);
}

async function api(url, options = {}) {
  const response = await fetch(url, options);
  let data = null;
  const text = await response.text();
  try { data = text ? JSON.parse(text) : {}; } catch (_) { data = { detail: text }; }
  if (!response.ok) {
    const detail = data && data.detail ? data.detail : "HTTP " + response.status;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

function renderStage() {
  const meta = STAGE_META[state.stage];
  document.querySelectorAll(".stage-tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.stage === state.stage);
  });
  $("responseTitle").textContent = meta.responseTitle;
  $("responseHint").textContent = meta.responseHint;
  $("saveBtn").textContent = meta.saveLabel;
  $("retryWrap").classList.toggle("hidden", state.stage !== "enrich");
  $("descFilterWrap").classList.toggle("hidden", state.stage !== "label");
  $("appendWarningsWrap").classList.toggle("hidden", state.stage !== "label");
  renderQueueTabs();
  renderSizes();
}

function renderQueueTabs() {
  const meta = STAGE_META[state.stage];
  const nav = $("queueTabs");
  nav.innerHTML = "";
  meta.queues.forEach((queue) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tab" + (state.queue === queue ? " active" : "");
    button.dataset.queue = queue;
    button.textContent = queue;
    button.addEventListener("click", () => switchQueue(queue));
    nav.appendChild(button);
  });
}

function renderSizes() {
  const meta = STAGE_META[state.stage];
  if (!meta.sizes.includes(Number(state.size))) {
    state.size = meta.defaultSize;
  }
  const select = $("sizeSelect");
  select.innerHTML = meta.sizes.map((size) =>
    '<option value="' + size + '"' + (Number(state.size) === size ? " selected" : "") + '>' + size + '</option>'
  ).join("");
}

function renderProgress(progress) {
  const keys = ["gold_dev", "gold_test", "silver_pool"];
  let labeled = 0;
  let total = 0;
  for (const key of keys) {
    const item = progress[key] || { labeled: 0, total: 0, percent: 0 };
    labeled += item.labeled;
    total += item.total;
    $("card-" + key).textContent = item.labeled.toLocaleString("ru-RU") + " / " + item.total.toLocaleString("ru-RU");
    $("pct-" + key).textContent = Number(item.percent || 0).toFixed(1) + "%";
    $("bar-" + key).style.width = Math.max(0, Math.min(100, Number(item.percent || 0))) + "%";
  }
  $("overallText").textContent = labeled.toLocaleString("ru-RU") + " / " + total.toLocaleString("ru-RU");
  $("overallBar").style.width = total ? Math.max(0, Math.min(100, labeled / total * 100)) + "%" : "0%";

  const en = progress.enrichment || {};
  const empty = Number(en.total_empty || 1550);
  const found = Number(en.found || 0);
  const checked = Number(en.checked || 0);
  const conflicts = Number(en.conflicts || 0);
  const notFound = Number(en.not_found || 0);
  const percent = empty ? found / empty * 100 : 0;
  $("card-enrichment").textContent = found.toLocaleString("ru-RU") + " / " + empty.toLocaleString("ru-RU");
  $("pct-enrichment").textContent = percent.toFixed(1) + "%";
  $("bar-enrichment").style.width = Math.max(0, Math.min(100, percent)) + "%";
  $("sub-enrichment").textContent = "проверено: " + checked + " · нет: " + notFound;
  $("card-enrichment").title = "found=true: " + found + "; found=false: " + notFound + "; conflict: " + conflicts + "; проверено: " + checked;
  $("overallEnrichText").textContent = found.toLocaleString("ru-RU") + " / " + empty.toLocaleString("ru-RU");
  $("overallEnrichBar").style.width = Math.max(0, Math.min(100, percent)) + "%";
}

function renderBatch(data) {
  const rows = data.batch || [];
  const isEnrich = data.stage === "enrich";
  const queueTitle = data.queue === "silver_pool" && !isEnrich ? "silver_pool → silver_labeled" : data.queue;
  $("batchTitle").textContent = (isEnrich ? "Поиск описаний: " : "Разметка: ") + queueTitle + " (" + rows.length + ")";
  const left = Number(data.unlabeled_total || 0);
  const filterNote = !isEnrich && state.onlyWithDesc ? " · фильтр: только с описанием" : "";
  $("batchSub").textContent = (isEnrich ? "Без Desc и ещё не проверено: " : "Неразмечено в очереди: ") + left + "; после сохранения останется " + Math.max(0, left - rows.length) + filterNote + ".";
  const list = $("batchList");
  if (!rows.length) {
    list.innerHTML = '<div class="empty">' + (isEnrich ? "Все строки этой очереди уже проверены (или включи «перепрогнать found=false»)." : "Очередь пуста — все строки размечены по текущему фильтру.") + "</div>";
    return;
  }
  list.innerHTML = rows.map((row) => {
    const compound = row.compound === "Compound" ? '<span class="badge compound">Compound</span>' : '<span class="badge">' + esc(row.compound) + '</span>';
    let desc = "";
    let source = "";
    if (isEnrich) {
      desc = '<span class="badge missing-desc">Desc отсутствует — нужен поиск</span>';
    } else {
      const effective = row.desc ? esc(row.desc) : "Desc: (empty)";
      if (row.desc_source === "gemini_search") source = '<span class="badge enriched">desc_enriched</span>';
      else if (row.desc_source === "not_found") source = '<span class="badge missing-desc">нет описания</span>';
      desc = effective;
    }
    return '<article class="row-card">' +
      '<div class="row-top"><span class="idx">#' + esc(row.row_idx) + '</span><strong>' + esc(row.Title) + '</strong>' + source + '</div>' +
      '<div class="row-meta"><span>Type: ' + esc(row.Type) + '</span><span>BodyPart: ' + esc(row.BodyPart) + '</span><span>Equipment: ' + esc(row.Equipment) + '</span>' + compound + '</div>' +
      '<p class="row-desc">' + desc + '</p>' +
      '</article>';
  }).join("");
}

function renderPrompt(prompt) {
  $("promptPreview").textContent = prompt || "Промпт пуст.";
}

function lostButton(lostIds) {
  return lostIds.length
    ? '<div style="margin-top:10px"><button class="btn" id="lostBtn" type="button">Собрать батч из пропущенных (' + lostIds.length + ')</button></div>'
    : "";
}

function renderResults(data) {
  const box = $("resultBox");
  box.classList.remove("hidden");
  const dry = Boolean(data.dry_run);
  const isEnrich = data.stage === "enrich";
  const saved = data.saved || [];
  const rejected = data.rejected || [];
  const missing = data.missing || [];
  const lostIds = data.lost_ids || [];
  const parseError = data.parse_error ? '<div class="parse-error">' + esc(data.parse_error) + '</div>' : "";

  let stats = "";
  let savedHtml = "";
  let warningHtml = "";
  if (isEnrich) {
    const found = Number(data.found_count || 0);
    const notFound = Number(data.not_found_count || 0);
    const conflicts = Number(data.conflict_count || 0);
    stats =
      '<span class="statpill ok">found=true: ' + found + '</span>' +
      '<span class="statpill warn">found=false: ' + notFound + '</span>' +
      '<span class="statpill warn">conflict: ' + conflicts + '</span>' +
      '<span class="statpill bad">rejected: ' + rejected.length + '</span>' +
      '<span class="statpill bad">missing: ' + missing.length + '</span>';
    savedHtml = saved.map((item) => {
      const badge = item.found ? '<span class="badge-label">found</span>' : '<span class="badge-label" style="background:#fffbeb;color:#b45309;border-color:#fde68a">not found</span>';
      const desc = item.desc ? '<div class="desc-box">' + esc(item.desc) + '</div>' : "";
      const conflict = item.conflict ? '<div class="desc-box" style="color:#b45309">conflict: ' + esc(item.conflict) + '</div>' : "";
      return '<div class="res-row ' + (item.found ? "good" : "warn") + '"><span class="mono">#' + esc(item.id) + '</span> <strong>' + esc(item.title) + '</strong> ' + badge + desc + conflict + '</div>';
    }).join("");
  } else {
    const warnings = data.warnings || [];
    stats =
      '<span class="statpill ok">' + (dry ? "будет сохранено" : "сохранено") + ': ' + saved.length + '</span>' +
      '<span class="statpill warn">warnings: ' + warnings.length + '</span>' +
      '<span class="statpill bad">rejected: ' + rejected.length + '</span>' +
      '<span class="statpill bad">missing: ' + missing.length + '</span>' +
      (data.xlsx_status ? '<span class="statpill">' + esc(data.xlsx_status) + '</span>' : '');
    savedHtml = saved.map((item) => {
      const labels = (item.labels || []).map((label) => '<span class="badge-label">' + esc(label) + '</span>').join("");
      const note = item.note ? ' <span style="color:var(--muted)">note: ' + esc(item.note) + '</span>' : "";
      return '<div class="res-row"><span class="mono">#' + esc(item.id) + '</span> <strong>' + esc(item.title) + '</strong><br>' + labels + note + '</div>';
    }).join("");
    warningHtml = warnings.map((item) =>
      '<div class="res-row warn"><span class="mono">#' + esc(item.id) + '</span> <strong>' + esc(item.title) + '</strong><ul>' +
      (item.warnings || []).map((warning) => '<li>' + esc(warning) + '</li>').join("") + '</ul></div>'
    ).join("");
  }

  const rejectedHtml = rejected.map((item) =>
    '<div class="res-row bad"><span class="mono">#' + esc(item.id) + '</span> <strong>' + esc(item.title) + '</strong> — ' + esc(item.reason) + '</div>'
  ).join("");

  const missingHtml = missing.map((item) =>
    '<div class="res-row bad"><span class="mono">#' + esc(item.id) + '</span> <strong>' + esc(item.title) + '</strong> — ' + esc(item.reason) + '</div>'
  ).join("");

  const savedTitle = isEnrich ? "Сохранённые описания" : (dry ? "Будет сохранено" : "Сохранено");
  box.innerHTML =
    '<div class="result-head"><span>' + (dry ? "Проверка без сохранения" : (isEnrich ? "Результат обогащения" : "Результат разметки")) + '</span>' +
    '<span style="font-size:11px;color:var(--muted)">' + esc(data.stage) + ' · ' + esc(data.queue) + '</span></div>' +
    '<div class="result-stats">' + stats + '</div>' +
    parseError +
    (savedHtml ? '<div class="res-section"><div class="res-title">' + savedTitle + '</div>' + savedHtml + '</div>' : "") +
    (warningHtml ? '<div class="res-section"><div class="res-title">Warnings (не блокируют сохранение)</div>' + warningHtml + '</div>' : "") +
    (rejectedHtml ? '<div class="res-section"><div class="res-title">Отклонено</div>' + rejectedHtml + '</div>' : "") +
    (missingHtml ? '<div class="res-section"><div class="res-title">Потеряно / осталось в очереди</div>' + missingHtml + '</div>' : "") +
    lostButton(lostIds);

  const lostBtn = $("lostBtn");
  if (lostBtn) {
    lostBtn.addEventListener("click", () => {
      loadBatch(lostIds);
      document.querySelector(".batch-panel").scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }
}

async function loadBatch(ids = null) {
  setBusy(true);
  try {
    const params = new URLSearchParams({ stage: state.stage, queue: state.queue, size: String(state.size) });
    if (state.stage === "enrich") {
      params.set("retry_found_false", state.retryFoundFalse ? "true" : "false");
    } else {
      params.set("only_with_desc", state.onlyWithDesc ? "true" : "false");
    }
    if (ids && ids.length) params.set("ids", ids.join(","));
    const data = await api("/api/batch?" + params.toString());
    state.batchIds = data.batch_ids || [];
    state.prompt = data.prompt || "";
    renderProgress(data.progress || {});
    renderBatch(data);
    renderPrompt(state.prompt);
  } catch (error) {
    toast(error.message, "error");
    $("batchList").innerHTML = '<div class="empty">Не удалось загрузить очередь: ' + esc(error.message) + '</div>';
    $("batchSub").textContent = "Ошибка загрузки";
  } finally {
    setBusy(false);
  }
}

async function copyPrompt() {
  if (!state.prompt) await loadBatch();
  if (!state.prompt) { toast("Промпт пуст", "warn"); return; }
  try {
    await navigator.clipboard.writeText(state.prompt);
    toast("Промпт + батч скопированы в буфер", "ok");
  } catch (_) {
    const area = document.createElement("textarea");
    area.value = state.prompt;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.focus();
    area.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
    document.body.removeChild(area);
    toast(ok ? "Промпт + батч скопированы" : "Не удалось скопировать — открой промпт и скопируй вручную", ok ? "ok" : "warn");
  }
}

async function submit(dryRun) {
  const text = $("responseInput").value.trim();
  if (!text) { toast("Вставь JSON-ответ Gemini", "warn"); $("responseInput").focus(); return; }
  if (!state.batchIds.length) { toast("Нет активного батча — обнови очередь", "warn"); return; }
  setBusy(true);
  try {
    const data = await api("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        stage: state.stage,
        queue: state.queue,
        batch_ids: state.batchIds,
        response_text: text,
        append_warnings: $("appendWarnings").checked,
        dry_run: Boolean(dryRun),
      }),
    });
    renderResults(data);
    if (!dryRun) {
      $("responseInput").value = "";
      await loadBatch();
    }
    if (data.parse_error) {
      toast("Не удалось разобрать ответ — смотри детали справа", "error");
    } else if (state.stage === "enrich") {
      toast((dryRun ? "Проверено: " : "Сохранено: ") + (data.saved_count || 0) + " описаний", "ok");
    } else if ((data.saved || []).length) {
      toast((dryRun ? "Проверено: " : "Сохранено: ") + data.saved.length + " строк", "ok");
    } else {
      toast("Валидных строк нет — проверь ответ", "warn");
    }
  } catch (error) {
    toast(error.message, "error");
  } finally {
    setBusy(false);
  }
}

async function pasteAndCheck() {
  try {
    const text = await navigator.clipboard.readText();
    $("responseInput").value = text;
    await submit(false);
  } catch (_) {
    toast("Браузер не дал доступ к буферу. Вставь вручную (Ctrl+V) и нажми «Проверить и сохранить».", "warn");
    $("responseInput").focus();
  }
}

function switchStage(stage) {
  if (state.stage === stage) return;
  const meta = STAGE_META[stage];
  state.stage = stage;
  state.queue = meta.defaultQueue;
  state.size = meta.defaultSize;
  state.batchIds = [];
  state.prompt = "";
  $("resultBox").classList.add("hidden");
  $("responseInput").value = "";
  renderStage();
  loadBatch();
}

function switchQueue(queue) {
  if (state.queue === queue) return;
  state.queue = queue;
  state.batchIds = [];
  state.prompt = "";
  document.querySelectorAll("#queueTabs .tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.queue === queue));
  $("resultBox").classList.add("hidden");
  $("responseInput").value = "";
  loadBatch();
}

document.querySelectorAll(".stage-tab").forEach((tab) => {
  tab.addEventListener("click", () => switchStage(tab.dataset.stage));
});
$("sizeSelect").addEventListener("change", () => {
  state.size = Number($("sizeSelect").value);
  loadBatch();
});
$("retryFoundFalse").addEventListener("change", () => {
  state.retryFoundFalse = $("retryFoundFalse").checked;
  loadBatch();
});
$("onlyWithDesc").addEventListener("change", () => {
  state.onlyWithDesc = $("onlyWithDesc").checked;
  loadBatch();
});
$("reloadBtn").addEventListener("click", () => loadBatch());
$("copyBtn").addEventListener("click", copyPrompt);
$("saveBtn").addEventListener("click", () => submit(false));
$("dryBtn").addEventListener("click", () => submit(true));
$("pasteBtn").addEventListener("click", pasteAndCheck);
$("responseInput").addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    submit(false);
  }
});

renderStage();
loadBatch();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# FastAPI-приложение
# ---------------------------------------------------------------------------

def create_app(enable_startup_backups: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if enable_startup_backups:
            try:
                ensure_startup_backups()
            except Exception as exc:  # noqa: BLE001 - старт не должен падать из-за бэкапа
                print(f"[backup] ошибка стартового бэкапа: {exc}")
        yield

    app = FastAPI(title="Batch Labeler — Gemini", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=HTML_TEMPLATE)

    @app.get("/api/batch")
    def get_batch(
        stage: str = STAGE_LABEL,
        queue: str | None = None,
        size: int | None = None,
        ids: str | None = None,
        only_with_desc: bool = True,
        retry_found_false: bool = False,
    ) -> dict[str, Any]:
        if stage not in STAGES:
            raise HTTPException(status_code=400, detail=f"Неизвестный этап: {stage}")

        only_ids: set[str] | None = None
        if ids:
            only_ids = {_row_key(part) for part in ids.split(",") if _text(part)}

        if stage == STAGE_ENRICH:
            if queue is None:
                queue = ENRICH_QUEUES[0]
            if queue not in ENRICH_QUEUES:
                raise HTTPException(status_code=404, detail=f"Очередь не для этапа 1: {queue}")
            if size is None:
                size = DEFAULT_ENRICH_BATCH_SIZE
            if size not in ENRICH_BATCH_SIZES:
                allowed = ", ".join(str(value) for value in ENRICH_BATCH_SIZES)
                raise HTTPException(status_code=400, detail=f"Размер батча должен быть одним из: {allowed}")

            with _lock:
                queue_df = _build_enrich_queue_df(queue, retry_found_false=retry_found_false)
                unlabeled_total = len(queue_df)
                selected = queue_df
                if only_ids is not None:
                    selected = queue_df[queue_df["row_idx"].map(_row_key).isin(only_ids)]
                selected = selected.head(size).reset_index(drop=True)
                prompt = _build_enrich_prompt(queue, selected)
                _write_enrich_prompt(prompt)
                progress = _compute_progress()

            rows = []
            for _, row in selected.iterrows():
                rows.append(
                    {
                        "row_idx": _text(row.get("row_idx", "")),
                        "Title": _text(row.get("Title", "")),
                        "Type": _cell(row, "Type"),
                        "BodyPart": _cell(row, "BodyPart"),
                        "Equipment": _cell(row, "Equipment"),
                        "Is_Compound": _text(row.get("Is_Compound", "")),
                        "compound": _compound_label(row),
                        "has_desc": False,
                        "desc": "",
                        "desc_source": "not_found",
                        "line": _compact_enrich_line(row),
                    }
                )

            return {
                "stage": STAGE_ENRICH,
                "queue": queue,
                "size": size,
                "batch": rows,
                "batch_ids": [row["row_idx"] for row in rows],
                "unlabeled_total": unlabeled_total,
                "remaining_after": max(0, unlabeled_total - len(rows)),
                "prompt": prompt,
                "prompt_path": str(ENRICH_PROMPT_PATH),
                "retry_found_false": retry_found_false,
                "progress": progress,
            }

        if queue is None:
            queue = LABEL_QUEUES[0]
        if queue not in LABEL_QUEUES:
            raise HTTPException(status_code=404, detail=f"Очередь не для этапа 2: {queue}")
        if size is None:
            size = DEFAULT_LABEL_BATCH_SIZE
        if size not in LABEL_BATCH_SIZES:
            allowed = ", ".join(str(value) for value in LABEL_BATCH_SIZES)
            raise HTTPException(status_code=400, detail=f"Размер батча должен быть одним из: {allowed}")

        cache = _load_enriched()
        with _lock:
            queue_df = _build_queue_df(queue, only_with_desc=only_with_desc)
            unlabeled_total = len(queue_df)
            selected = queue_df
            if only_ids is not None:
                selected = queue_df[queue_df["row_idx"].map(_row_key).isin(only_ids)]
            selected = selected.head(size).reset_index(drop=True)
            prompt = _build_prompt(queue, selected)
            _write_prompt(prompt)
            progress = _compute_progress()

        rows = []
        for _, row in selected.iterrows():
            desc, desc_source = _effective_desc(row, cache)
            rows.append(
                {
                    "row_idx": _text(row.get("row_idx", "")),
                    "Title": _text(row.get("Title", "")),
                    "Type": _cell(row, "Type"),
                    "BodyPart": _cell(row, "BodyPart"),
                    "Equipment": _cell(row, "Equipment"),
                    "Is_Compound": _text(row.get("Is_Compound", "")),
                    "compound": _compound_label(row),
                    "has_desc": _row_has_desc(row),
                    "desc": _preview(desc, 360),
                    "desc_source": desc_source,
                    "line": _compact_row_line(row, desc_override=desc),
                }
            )

        return {
            "stage": STAGE_LABEL,
            "queue": queue,
            "size": size,
            "batch": rows,
            "batch_ids": [row["row_idx"] for row in rows],
            "unlabeled_total": unlabeled_total,
            "remaining_after": max(0, unlabeled_total - len(rows)),
            "prompt": prompt,
            "prompt_path": str(PROMPT_PATH),
            "only_with_desc": only_with_desc,
            "progress": progress,
        }

    @app.post("/api/save")
    def save(payload: SavePayload) -> dict[str, Any]:
        if payload.stage not in STAGES:
            raise HTTPException(status_code=400, detail=f"Неизвестный этап: {payload.stage}")
        requested_ids = list(dict.fromkeys(_row_key(value) for value in payload.batch_ids if _text(value)))
        if not requested_ids:
            raise HTTPException(status_code=400, detail="Пустой список batch_ids")
        if payload.stage == STAGE_ENRICH:
            return _handle_enrich_save(payload, requested_ids)
        return _handle_label_save(payload, requested_ids)

    return app


app = create_app()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Пакетная разметка упражнений через внешний веб-чат Gemini.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Хост (по умолчанию 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8001, help="Порт (по умолчанию 8001)")
    parser.add_argument("--no-browser", action="store_true", help="Не открывать браузер автоматически")
    parser.add_argument(
        "--no-startup-backup",
        action="store_true",
        help="Не создавать стартовые бэкапы в research/data/caches/backups/",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    instance = create_app(enable_startup_backups=not args.no_startup_backup)
    url = f"http://{args.host}:{args.port}/"
    print("=" * 70)
    print("Batch Labeler — пакетная разметка через Gemini")
    print(f"Открой в браузере: {url}")
    print(f"Промпт этапа 2: {PROMPT_PATH}")
    print(f"Промпт этапа 1: {ENRICH_PROMPT_PATH}")
    print(f"Кэш описаний: {ENRICHED_PATH}")
    print(f"Лог ответов: {BATCH_LOG_PATH}")
    print("=" * 70)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(instance, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
