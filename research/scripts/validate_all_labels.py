#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Финальная проверка и статистика разметки gold_dev / gold_test / silver_labeled.

Проверяет:
  * полноту 14 меток (`0`/`1`, сумма ≥ 1);
  * инварианты 2909 строк: без пропусков, дублей и пересечений между выборками;
  * silver_labeled как подмножество silver_pool по `row_idx`;
  * воронку обогащения пустых `Desc` из `enriched_descriptions.json`;
  * подозрительные аномалии по метаданным и названиям;
  * статистику: среднее число меток, частоты 14 классов, топ-10 пар,
    долю `has_desc`.

Артефакты:
  research/data/processed/all_exercises_labeled.csv
  research/reports/stage_03_labeling_audit.md
  research/artifacts/figures/all_splits_label_distribution.png  (если есть matplotlib)
  research/EXPERIMENT_LOG.md — обновляет только авто-блоки в Блоках 1, 2 и 3.

Запуск:
    python research/scripts/validate_all_labels.py
    python research/scripts/validate_all_labels.py --strict
    python research/scripts/validate_all_labels.py --no-figure --no-log

Зависимости: pandas. matplotlib/seaborn — опционально.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


# ---------------------------------------------------------------------------
# Пути, константы, таксономия
# ---------------------------------------------------------------------------

RESEARCH_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = RESEARCH_DIR / "data" / "splits"
DEFAULT_REPORT_PATH = RESEARCH_DIR / "reports" / "stage_03_labeling_audit.md"
DEFAULT_FIGURE_PATH = RESEARCH_DIR / "artifacts" / "figures" / "all_splits_label_distribution.png"
DEFAULT_LOG_PATH = RESEARCH_DIR / "EXPERIMENT_LOG.md"
DEFAULT_ENRICHED_PATH = RESEARCH_DIR / "data" / "caches" / "enriched_descriptions.json"
DEFAULT_PROCESSED_PATH = RESEARCH_DIR / "data" / "processed" / "all_exercises_labeled.csv"

EXPECTED_TOTAL = 2909
EXPECTED_EMPTY_DESC = 1550
SPLIT_CONFIG: list[tuple[str, str, int]] = [
    ("gold_dev", "gold_dev.csv", 150),
    ("gold_test", "gold_test.csv", 300),
    ("silver_labeled", "silver_labeled.csv", 2459),
]

LABELS: list[str] = [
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

LABEL_RU: dict[str, str] = {
    "knee_dominant": "Коленно-доминантное",
    "hip_dominant": "Тазово-доминантное",
    "lunge_unilateral": "Выпад / односторонняя опора",
    "horizontal_push": "Горизонтальный жим",
    "vertical_push": "Вертикальный жим",
    "horizontal_pull": "Горизонтальная тяга",
    "vertical_pull": "Вертикальная тяга",
    "core_flexion_ext": "Сгибание / разгибание корпуса",
    "core_anti_movement": "Стабилизация кора / изометрия",
    "rotation_spiral": "Вращение / ротация",
    "carry_locomotion": "Перенос груза / локомоция",
    "explosive_plyometric": "Взрывное / плиометрика",
    "mobility_stretch": "Растяжка / мобильность",
    "local_isolation": "Локальная изоляция",
}

LABEL_SHORT: dict[str, str] = {
    "knee_dominant": "Колено",
    "hip_dominant": "Таз",
    "lunge_unilateral": "Выпад",
    "horizontal_push": "Жим",
    "vertical_push": "Жим↑",
    "horizontal_pull": "Тяга",
    "vertical_pull": "Тяга↑",
    "core_flexion_ext": "Кор",
    "core_anti_movement": "Анти",
    "rotation_spiral": "Ротац.",
    "carry_locomotion": "Кэрри",
    "explosive_plyometric": "Взрыв",
    "mobility_stretch": "Моб.",
    "local_isolation": "Изол.",
}

LABEL_GROUP: dict[str, str] = {
    "knee_dominant": "legs",
    "hip_dominant": "legs",
    "lunge_unilateral": "legs",
    "horizontal_push": "upper",
    "vertical_push": "upper",
    "horizontal_pull": "upper",
    "vertical_pull": "upper",
    "core_flexion_ext": "core",
    "core_anti_movement": "core",
    "rotation_spiral": "core",
    "carry_locomotion": "other",
    "explosive_plyometric": "other",
    "mobility_stretch": "other",
    "local_isolation": "other",
}

GROUP_TITLES: dict[str, str] = {
    "legs": "Ноги и таз",
    "upper": "Верх: жимы и тяги",
    "core": "Кор и вращение",
    "other": "Прочие паттерны",
}

GROUP_COLORS: dict[str, str] = {
    "legs": "#2563eb",
    "upper": "#7c3aed",
    "core": "#059669",
    "other": "#d97706",
}

SPLIT_COLORS: dict[str, str] = {
    "gold_dev": "#2563eb",
    "gold_test": "#7c3aed",
    "silver_labeled": "#d97706",
}

GOLD_REQUIRED = [
    "row_idx",
    "Title",
    "Desc",
    "has_desc",
    "Type",
    "BodyPart",
    "Equipment",
    "Level",
    "Is_Compound",
    *LABELS,
    "annotation_notes",
]

SILVER_REQUIRED = [
    *GOLD_REQUIRED,
    "label_source",
]

ANOMALY_RULES: list[tuple[str, str]] = [
    ("stretching_without_mobility", "`Type=Stretching`, но `mobility_stretch=0`"),
    ("stretching_multi_label", "`Type=Stretching`, больше одной метки, Desc не про пресс"),
    ("plyometrics_without_explosive", "`Type=Plyometrics`, но `explosive_plyometric=0`"),
    ("compound_only_isolation", "`Is_Compound=1`, но единственная метка — `local_isolation`"),
    ("isolation_many_patterns", "`Is_Compound=0`, но выбрано ≥3 паттернов"),
    ("loaded_mobility_only", "Barbell/Dumbbell и только `mobility_stretch`"),
    ("lunge_without_leg_driver", "`lunge_unilateral` без `knee_dominant`/`hip_dominant`"),
    ("isolation_keyword_wrong_pattern", "Reverse Fly/Back Fly/Tricep/Bicep/Curl/Lateral Raise/Shrug с составной тягой или жимом"),
    ("press_keyword_local_isolation", "Shoulder/Bench/Arnold Press с `local_isolation`"),
    ("pulse_good_morning_explosive", "Pulse/Good Morning с `explosive_plyometric`"),
    ("fly_without_horizontal_push", "Dumbbell Fly/Cable Crossover/Pec Deck без `horizontal_push`"),
    ("plank_tap_stir_pot_rotation", "Plank Hand Tap / Stir-The-Pot с `rotation_spiral` или без `core_anti_movement`"),
    ("has_desc_mismatch", "`has_desc` не совпадает с фактической пустотой `Desc`"),
    ("silver_source_not_gemini", "В silver_labeled `label_source` не `gemini_batch`/`opencode_deepseek`/`opencode_deepseek_critic`"),
]

LOG_STAGE1_START = "<!-- STAGE1_LABELING:START -->"
LOG_STAGE1_END = "<!-- STAGE1_LABELING:END -->"
LOG_STAGE2_START = "<!-- STAGE2_ENRICH:START -->"
LOG_STAGE2_END = "<!-- STAGE2_ENRICH:END -->"
LOG_STAGE3_START = "<!-- STAGE3_LABELING:START -->"
LOG_STAGE3_END = "<!-- STAGE3_LABELING:END -->"


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------

TRUE_VALUES = {"1", "1.0", "true", "t", "yes", "y", "да"}
FALSE_VALUES = {"0", "0.0", "false", "f", "no", "n", "нет"}


def _text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.casefold() in {"nan", "none", "<na>"}:
        return ""
    return text


def _parse_bool(value: Any) -> bool | None:
    text = _text(value).casefold()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    return None


def _parse_label(value: Any) -> str:
    text = _text(value)
    return text if text in {"0", "1"} else ""


def _row_key(value: Any) -> str:
    text = _text(value)
    match = re.fullmatch(r"(\d+)(?:\.0+)?", text)
    return str(int(match.group(1))) if match else text


def _key_sort(key: str) -> tuple[int, int, str]:
    return (0, int(key), "") if key.isdigit() else (1, 0, key)


def _pct(count: int, denominator: int, digits: int = 1) -> str:
    if denominator <= 0:
        return "—"
    return f"{count / denominator * 100:.{digits}f}%"


def _fmt(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _md_cell(value: Any) -> str:
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("|", "\\|").replace("\n", "<br>")
    return text


def _md_table(
    headers: Iterable[str],
    rows: Iterable[Iterable[Any]],
    aligns: Iterable[str] | None = None,
) -> str:
    headers = list(headers)
    rows = list(rows)
    aligns = list(aligns) if aligns is not None else ["---"] * len(headers)
    lines = [
        "| " + " | ".join(_md_cell(header) for header in headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(value) for value in row) + " |")
    return "\n".join(lines) + "\n"


def _display_path(path: Path, base: Path = RESEARCH_DIR) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _log_link(path: Path) -> str:
    display = _display_path(path)
    return f"[`{display}`]({display})"


def _has_abs_words(desc: str) -> bool:
    return bool(
        re.search(
            r"\b(abs|abdominal|abdominals|crunch|crunching|sit[- ]?ups?|rectus|six[- ]?pack|oblique)\b",
            desc.casefold(),
        )
    )


def _has_combo(title: str) -> bool:
    return " to " in f" {title.casefold()} "


# ---------------------------------------------------------------------------
# Модель строки и загрузка
# ---------------------------------------------------------------------------

@dataclass
class RowAudit:
    split: str
    csv_index: int
    row_idx: str
    title: str
    desc: str
    labels: dict[str, str]
    invalid: dict[str, str]
    complete: bool
    positive: list[str]
    has_desc: bool
    exercise_type: str
    body_part: str
    equipment: str
    is_compound: bool | None
    notes: str
    label_source: str

    @property
    def label_count(self) -> int:
        return len(self.positive)

    @property
    def title_lower(self) -> str:
        return self.title.casefold()


def load_split(path: Path, required: list[str]) -> tuple[pd.DataFrame, str | None]:
    if not path.exists():
        return pd.DataFrame(columns=required), f"файл не найден: {path.name}"
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001
        return pd.DataFrame(columns=required), f"не удалось прочитать {path.name}: {exc}"
    missing = [column for column in required if column not in df.columns]
    if missing:
        return df, f"в {path.name} нет столбцов: {', '.join(missing)}"
    return df, None


def audit_split(split: str, df: pd.DataFrame) -> list[RowAudit]:
    records: list[RowAudit] = []
    for position, row in df.iterrows():
        labels = {label: _parse_label(row.get(label, "")) for label in LABELS}
        invalid = {label: _text(row.get(label, "")) for label in LABELS if labels[label] == ""}
        positive = [label for label in LABELS if labels[label] == "1"]
        desc = _text(row.get("Desc", ""))
        has_desc_raw = _parse_bool(row.get("has_desc", ""))
        has_desc = has_desc_raw if has_desc_raw is not None else bool(desc)
        records.append(
            RowAudit(
                split=split,
                csv_index=int(position),
                row_idx=_row_key(row.get("row_idx", "")),
                title=_text(row.get("Title", "")),
                desc=desc,
                labels=labels,
                invalid=invalid,
                complete=not invalid,
                positive=positive,
                has_desc=has_desc,
                exercise_type=_text(row.get("Type", "")),
                body_part=_text(row.get("BodyPart", "")),
                equipment=_text(row.get("Equipment", "")),
                is_compound=_parse_bool(row.get("Is_Compound", "")),
                notes=_text(row.get("annotation_notes", "")),
                label_source=_text(row.get("label_source", "")),
            )
        )
    return records


def load_enriched(path: Path) -> tuple[dict[str, dict[str, Any]], str | None]:
    if not path.exists():
        return {}, f"файл не найден: {path.name}"
    if path.stat().st_size == 0:
        return {}, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {}, f"не удалось прочитать {path.name}: {exc}"
    raw = data.get("descriptions", data) if isinstance(data, dict) else {}
    if not isinstance(raw, dict):
        return {}, f"в {path.name} ожидался словарь row_idx → объект"
    entries: dict[str, dict[str, Any]] = {}
    for raw_key, raw_value in raw.items():
        if not isinstance(raw_value, dict):
            continue
        found = _parse_bool(raw_value.get("found")) is True
        desc = _text(raw_value.get("desc_enriched", raw_value.get("desc", "")))
        if not found or not desc:
            found = False
            desc = ""
        entries[_row_key(raw_key)] = {
            "desc_enriched": desc,
            "found": found,
            "checked": _parse_bool(raw_value.get("checked")) is True,
            "conflict": _text(raw_value.get("conflict", "")),
            "split": _text(raw_value.get("split", "")),
        }
    return entries, None


PROCESSED_COLUMNS = [
    "split",
    "row_idx",
    "Title",
    "Desc",
    "desc_enriched",
    "desc_effective",
    "desc_source",
    "has_desc",
    "Type",
    "BodyPart",
    "Equipment",
    "Level",
    "Is_Compound",
    *LABELS,
    "annotation_notes",
]


def build_processed_dataset(
    frames: dict[str, pd.DataFrame],
    enriched: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for split, _, _ in SPLIT_CONFIG:
        df = frames.get(split, pd.DataFrame())
        for _, row in df.iterrows():
            key = _row_key(row.get("row_idx", ""))
            original_desc = _text(row.get("Desc", ""))
            entry = enriched.get(key, {})
            enriched_desc = (
                _text(entry.get("desc_enriched", "")) if entry.get("found") else ""
            )
            if original_desc:
                desc_effective = original_desc
                desc_source = "original"
            elif enriched_desc:
                desc_effective = enriched_desc
                desc_source = "gemini_search"
            else:
                desc_effective = ""
                desc_source = "not_found"

            has_desc_raw = _parse_bool(row.get("has_desc", ""))
            has_desc = has_desc_raw if has_desc_raw is not None else bool(original_desc)

            record: dict[str, Any] = {
                "split": split,
                "row_idx": key,
                "Title": _text(row.get("Title", "")),
                "Desc": original_desc,
                "desc_enriched": enriched_desc,
                "desc_effective": desc_effective,
                "desc_source": desc_source,
                "has_desc": has_desc,
                "Type": _text(row.get("Type", "")),
                "BodyPart": _text(row.get("BodyPart", "")),
                "Equipment": _text(row.get("Equipment", "")),
                "Level": _text(row.get("Level", "")),
                "Is_Compound": _text(row.get("Is_Compound", "")),
                "annotation_notes": _text(row.get("annotation_notes", "")),
            }
            for label in LABELS:
                record[label] = _parse_label(row.get(label, ""))
            records.append(record)

    dataset = pd.DataFrame(records, columns=PROCESSED_COLUMNS)
    if dataset.empty:
        return dataset
    split_order = {split: index for index, (split, _, _) in enumerate(SPLIT_CONFIG)}
    dataset["_split_order"] = dataset["split"].map(split_order).fillna(99).astype(int)
    dataset["_row_order"] = dataset["row_idx"].map(
        lambda key: int(key) if str(key).isdigit() else 10**9
    )
    dataset = dataset.sort_values(
        ["_split_order", "_row_order"], kind="mergesort"
    ).drop(columns=["_split_order", "_row_order"])
    return dataset.reset_index(drop=True)


def compute_enrichment_stats(
    source_frames: dict[str, pd.DataFrame],
    enriched: dict[str, dict[str, Any]],
    enriched_error: str | None,
) -> dict[str, Any]:
    per_split: dict[str, dict[str, int]] = {
        split: {
            "total": 0,
            "original": 0,
            "empty": 0,
            "checked": 0,
            "found": 0,
            "not_found": 0,
            "conflicts": 0,
            "unchecked": 0,
        }
        for split, _, _ in SPLIT_CONFIG
    }

    for split, _, _ in SPLIT_CONFIG:
        df = source_frames.get(split, pd.DataFrame())
        stats = per_split[split]
        for _, row in df.iterrows():
            stats["total"] += 1
            original_desc = _text(row.get("Desc", ""))
            if original_desc:
                stats["original"] += 1
                continue
            stats["empty"] += 1
            entry = enriched.get(_row_key(row.get("row_idx", "")))
            if entry and entry.get("checked"):
                stats["checked"] += 1
                if entry.get("found") and _text(entry.get("desc_enriched", "")):
                    stats["found"] += 1
                else:
                    stats["not_found"] += 1
                if _text(entry.get("conflict", "")):
                    stats["conflicts"] += 1

    total = sum(stats["total"] for stats in per_split.values())
    original = sum(stats["original"] for stats in per_split.values())
    empty = sum(stats["empty"] for stats in per_split.values())
    checked = sum(stats["checked"] for stats in per_split.values())
    found = sum(stats["found"] for stats in per_split.values())
    not_found = sum(stats["not_found"] for stats in per_split.values())
    conflicts = sum(stats["conflicts"] for stats in per_split.values())

    for stats in per_split.values():
        stats["unchecked"] = stats["empty"] - stats["checked"]
        stats["coverage_pct"] = (
            (stats["original"] + stats["found"]) / stats["total"] * 100
            if stats["total"]
            else 0.0
        )
        stats["found_pct"] = stats["found"] / stats["empty"] * 100 if stats["empty"] else 0.0

    return {
        "total": total,
        "original": original,
        "empty": empty,
        "checked": checked,
        "found": found,
        "not_found": not_found,
        "conflicts": conflicts,
        "unchecked": empty - checked,
        "coverage_pct": (original + found) / total * 100 if total else 0.0,
        "found_pct": found / empty * 100 if empty else 0.0,
        "per_split": per_split,
        "error": enriched_error,
    }


# ---------------------------------------------------------------------------
# Полнота и инвентаризация 2909 строк
# ---------------------------------------------------------------------------

def summarize(records: list[RowAudit]) -> dict[str, Any]:
    complete = [row for row in records if row.complete]
    incomplete = [row for row in records if not row.complete]
    zero_label = [row for row in complete if row.label_count == 0]
    return {
        "total": len(records),
        "complete": len(complete),
        "incomplete": len(incomplete),
        "missing_cells": sum(len(row.invalid) for row in records),
        "zero_label": zero_label,
        "notes": sum(1 for row in records if row.notes),
        "label_source_gemini": sum(1 for row in records if row.label_source == "gemini_batch"),
    }


def check_inventory(
    records_by_split: dict[str, list[RowAudit]],
    pool_keys: set[str] | None,
    pool_error: str | None,
) -> dict[str, Any]:
    expected_keys = {str(index) for index in range(EXPECTED_TOTAL)}
    per_split_keys: dict[str, list[str]] = {}
    duplicate_within: dict[str, list[str]] = {}
    for split, records in records_by_split.items():
        keys = [row.row_idx for row in records]
        per_split_keys[split] = keys
        counter = Counter(keys)
        duplicate_within[split] = sorted(
            [key for key, count in counter.items() if count > 1 and key],
            key=_key_sort,
        )

    union_keys: set[str] = set()
    for keys in per_split_keys.values():
        union_keys.update(key for key in keys if key)

    overlaps: list[tuple[str, str, int]] = []
    split_names = list(per_split_keys)
    for first_index, first in enumerate(split_names):
        first_set = set(per_split_keys[first])
        for second in split_names[first_index + 1 :]:
            overlap = first_set & set(per_split_keys[second])
            if overlap:
                overlaps.append((first, second, len(overlap)))

    missing_keys = sorted(expected_keys - union_keys, key=_key_sort)
    extra_keys = sorted(union_keys - expected_keys, key=_key_sort)
    split_sizes = {
        split: len(keys) for split, keys in per_split_keys.items()
    }
    expected_sizes = {split: size for split, _, size in SPLIT_CONFIG}
    size_mismatches = {
        split: (split_sizes.get(split, 0), expected_sizes[split])
        for split in expected_sizes
        if split_sizes.get(split, 0) != expected_sizes[split]
    }

    silver_keys = set(per_split_keys.get("silver_labeled", []))
    silver_not_in_pool: list[str] = []
    silver_pool_missing: list[str] = []
    if pool_keys is not None:
        silver_not_in_pool = sorted(silver_keys - pool_keys, key=_key_sort)
        silver_pool_missing = sorted(pool_keys - silver_keys, key=_key_sort)

    problems: list[str] = []
    if duplicate_within and any(duplicate_within.values()):
        problems.append("есть дубли row_idx внутри выборок")
    if overlaps:
        problems.append("есть пересечения row_idx между выборками")
    if missing_keys:
        problems.append(f"не хватает {len(missing_keys)} row_idx")
    if extra_keys:
        problems.append(f"есть {len(extra_keys)} row_idx вне 0..2908")
    if size_mismatches:
        problems.append("размеры выборок не совпадают с ожидаемыми")
    if pool_error:
        problems.append(f"silver_pool: {pool_error}")
    elif silver_pool_missing:
        problems.append(f"в silver_labeled не хватает {len(silver_pool_missing)} строк из silver_pool")
    if silver_not_in_pool:
        problems.append(f"в silver_labeled есть {len(silver_not_in_pool)} row_idx, которых нет в silver_pool")

    return {
        "ok": not problems,
        "problems": problems,
        "expected_keys": expected_keys,
        "union_keys": union_keys,
        "missing_keys": missing_keys,
        "extra_keys": extra_keys,
        "duplicate_within": duplicate_within,
        "overlaps": overlaps,
        "split_sizes": split_sizes,
        "expected_sizes": expected_sizes,
        "size_mismatches": size_mismatches,
        "silver_not_in_pool": silver_not_in_pool,
        "silver_pool_missing": silver_pool_missing,
        "pool_error": pool_error,
    }


# ---------------------------------------------------------------------------
# Аномалии
# ---------------------------------------------------------------------------

def find_anomalies(records: list[RowAudit]) -> dict[str, list[RowAudit]]:
    findings: dict[str, list[RowAudit]] = {rule_id: [] for rule_id, _ in ANOMALY_RULES}

    for row in records:
        if not row.complete:
            continue
        selected = set(row.positive)
        title = row.title_lower
        exercise_type = row.exercise_type.casefold()
        equipment = row.equipment.casefold()
        combo = _has_combo(row.title)

        if exercise_type == "stretching" and "mobility_stretch" not in selected:
            findings["stretching_without_mobility"].append(row)
        if (
            exercise_type == "stretching"
            and row.label_count > 1
            and not _has_abs_words(row.desc)
        ):
            findings["stretching_multi_label"].append(row)
        if exercise_type == "plyometrics" and "explosive_plyometric" not in selected:
            findings["plyometrics_without_explosive"].append(row)
        if row.is_compound is True and row.label_count == 1 and selected == {"local_isolation"}:
            findings["compound_only_isolation"].append(row)
        if row.is_compound is False and row.label_count >= 3:
            findings["isolation_many_patterns"].append(row)
        if equipment in {"barbell", "dumbbell"} and row.label_count == 1 and selected == {"mobility_stretch"}:
            findings["loaded_mobility_only"].append(row)

        if "lunge_unilateral" in selected and not (selected & {"knee_dominant", "hip_dominant"}):
            findings["lunge_without_leg_driver"].append(row)

        isolation_words = ("reverse fly", "back fly", "tricep", "bicep", "curl", "lateral raise", "shrug")
        if not combo and any(word in title for word in isolation_words):
            if selected & {"horizontal_pull", "horizontal_push", "vertical_pull"}:
                findings["isolation_keyword_wrong_pattern"].append(row)

        press_words = ("shoulder press", "bench press", "arnold press")
        if not combo and any(word in title for word in press_words) and "local_isolation" in selected:
            findings["press_keyword_local_isolation"].append(row)

        if ("pulse" in title or "good morning" in title) and "explosive_plyometric" in selected:
            findings["pulse_good_morning_explosive"].append(row)

        fly_words = ("dumbbell fly", "cable crossover", "pec deck", "chest fly")
        if any(word in title for word in fly_words):
            if "horizontal_push" not in selected or "local_isolation" in selected:
                findings["fly_without_horizontal_push"].append(row)

        if (
            ("hand tap" in title or "stir-the-pot" in title or "stir the pot" in title)
            and ("rotation_spiral" in selected or "core_anti_movement" not in selected)
        ):
            findings["plank_tap_stir_pot_rotation"].append(row)

        if row.has_desc != bool(row.desc.strip()):
            findings["has_desc_mismatch"].append(row)

        if row.split == "silver_labeled" and row.label_source not in {
            "gemini_batch",
            "opencode_deepseek",
            "opencode_deepseek_critic",
        }:
            findings["silver_source_not_gemini"].append(row)

    return findings


# ---------------------------------------------------------------------------
# Статистика
# ---------------------------------------------------------------------------

def compute_statistics(records: list[RowAudit]) -> dict[str, Any]:
    complete = [row for row in records if row.complete]
    n = len(complete)
    counts = [row.label_count for row in complete]
    if n:
        mean = statistics.fmean(counts)
        median = statistics.median(counts)
        minimum = min(counts)
        maximum = max(counts)
    else:
        mean = median = minimum = maximum = None

    distribution = {
        "0": sum(1 for count in counts if count == 0),
        "1": sum(1 for count in counts if count == 1),
        "2": sum(1 for count in counts if count == 2),
        "3": sum(1 for count in counts if count == 3),
        "4+": sum(1 for count in counts if count >= 4),
    }

    label_counts = {
        label: sum(1 for row in complete if row.labels[label] == "1")
        for label in LABELS
    }
    desc_true = sum(1 for row in complete if row.has_desc)

    pair_counter: Counter[tuple[str, str]] = Counter()
    for row in complete:
        for first, second in combinations(row.positive, 2):
            pair_counter[tuple(sorted((first, second)))] += 1
    top_pairs = sorted(pair_counter.items(), key=lambda item: (-item[1], item[0]))[:10]

    notes = sum(1 for row in complete if row.notes)
    return {
        "n": n,
        "total": len(records),
        "mean": mean,
        "median": median,
        "min": minimum,
        "max": maximum,
        "distribution": distribution,
        "label_counts": label_counts,
        "top_pairs": top_pairs,
        "desc_true": desc_true,
        "desc_false": n - desc_true,
        "desc_pct": (desc_true / n * 100) if n else None,
        "notes": notes,
        "label_source_gemini": sum(1 for row in complete if row.label_source == "gemini_batch"),
    }


# ---------------------------------------------------------------------------
# График
# ---------------------------------------------------------------------------

def build_figure(stats: dict[str, dict[str, Any]], path: Path) -> tuple[bool, str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001 - библиотека опциональна
        return False, f"matplotlib недоступен ({exc.__class__.__name__})"

    try:
        try:
            import seaborn as sns

            sns.set_theme(style="whitegrid", context="notebook")
        except Exception:
            pass

        plt.rcParams["font.family"] = "DejaVu Sans"
        plt.rcParams["axes.edgecolor"] = "#cbd5e1"
        plt.rcParams["axes.labelcolor"] = "#334155"
        plt.rcParams["xtick.color"] = "#475569"
        plt.rcParams["ytick.color"] = "#0f172a"

        splits = ["gold_dev", "gold_test", "silver_labeled"]
        available = [split for split in splits if stats[split]["n"] > 0]
        if not available:
            return False, "нет полностью размеченных строк"

        order = sorted(
            LABELS,
            key=lambda label: -sum(stats[split]["label_counts"][label] for split in available),
        )
        y_positions = list(range(len(order)))
        height = 0.25

        fig, ax = plt.subplots(figsize=(12.5, 8.4), dpi=200)
        for index, split in enumerate(available):
            split_stats = stats[split]
            n = max(1, split_stats["n"])
            values = [split_stats["label_counts"][label] / n * 100 for label in order]
            offset = (index - (len(available) - 1) / 2) * height
            bars = ax.barh(
                [position + offset for position in y_positions],
                values,
                height=height,
                color=SPLIT_COLORS[split],
                edgecolor="white",
                linewidth=0.7,
                label=f"{split} (N={split_stats['n']})",
            )
            for bar, label in zip(bars, order):
                count = split_stats["label_counts"][label]
                ax.text(
                    bar.get_width() + 0.18,
                    bar.get_y() + bar.get_height() / 2,
                    f"{count}",
                    va="center",
                    ha="left",
                    fontsize=6.6,
                    color="#334155",
                )

        ax.set_yticks(y_positions)
        ax.set_yticklabels([f"{label} — {LABEL_SHORT[label]}" for label in order], fontsize=9)
        ax.invert_yaxis()
        max_pct = max(
            [
                stats[split]["label_counts"][label] / max(1, stats[split]["n"]) * 100
                for split in available
                for label in order
            ]
            or [1]
        )
        ax.set_xlim(0, max(1, max_pct * 1.22))
        ax.set_xlabel("Доля строк выборки, %", fontsize=10.5)
        ax.set_title(
            "Распределение 14 паттернов движения по выборкам",
            fontsize=15,
            fontweight="bold",
            loc="left",
            pad=14,
            color="#0f172a",
        )
        ax.grid(axis="x", color="#e2e8f0", linestyle="--", linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=3, labelsize=8.5)
        ax.legend(loc="lower right", frameon=False, fontsize=9, title="Выборка", title_fontsize=9)

        fig.text(
            0.01,
            0.012,
            "Multi-label: доли не суммируются в 100%. Числа у столбцов — количество упражнений.",
            fontsize=8,
            color="#64748b",
        )
        fig.tight_layout(rect=(0, 0.035, 1, 1))
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        return True, str(path)
    except Exception as exc:  # noqa: BLE001 - график не должен ронять отчёт
        return False, f"ошибка построения ({exc.__class__.__name__}: {exc})"
    finally:
        try:
            plt.close("all")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Markdown-отчёт
# ---------------------------------------------------------------------------

def build_report(
    timestamp: str,
    data_dir: Path,
    records_by_split: dict[str, list[RowAudit]],
    summaries: dict[str, dict[str, Any]],
    stats: dict[str, dict[str, Any]],
    findings: dict[str, dict[str, list[RowAudit]]],
    inventory: dict[str, Any],
    load_errors: dict[str, str | None],
    enrichment_stats: dict[str, Any],
    processed_path: Path,
    processed_rows: int,
    enriched_path: Path,
    figure_status: str,
    report_path: Path,
    log_path: Path,
    max_detail: int,
) -> tuple[str, bool]:
    all_records = [row for records in records_by_split.values() for row in records]
    total_rows = len(all_records)
    total_complete = sum(summary["complete"] for summary in summaries.values())
    total_zero = sum(len(summary["zero_label"]) for summary in summaries.values())

    ready = (
        inventory["ok"]
        and total_rows == EXPECTED_TOTAL
        and total_complete == EXPECTED_TOTAL
        and total_zero == 0
        and not any(load_errors.values())
    )

    lines: list[str] = []

    def add(value: str = "") -> None:
        lines.append(value)

    add("# Stage 03 — Labeling audit & statistics")
    add()
    add(f"- **Сгенерировано:** `{timestamp}`")
    add(f"- **Каталог данных:** `{data_dir}`")
    add(
        "- **Выборки:** `gold_dev.csv` (150), `gold_test.csv` (300), "
        "`silver_labeled.csv` (2459); ожидается **2909** строк."
    )
    add(
        "- **Критерий готовности:** все 14 меток — строго `0`/`1`, сумма ≥ 1; "
        "`row_idx` 0..2908 распределены без пропусков, дублей и пересечений."
    )
    add(f"- **Статус:** **{'ГОТОВО' if ready else 'НЕ ГОТОВО'}**")
    add(f"- **Полностью размечено:** {total_complete} / {EXPECTED_TOTAL}")
    add(f"- **Строк с суммой меток 0:** {total_zero}")
    add(
        f"- **Обогащение пустых Desc:** найдено {enrichment_stats['found']} / "
        f"{enrichment_stats['empty']} ({_fmt(enrichment_stats['found_pct'], 1)}%); "
        f"итоговое покрытие описаниями — {_fmt(enrichment_stats['coverage_pct'], 1)}%."
    )
    add(f"- **Найдено аномалий:** {sum(len(items) for rule in findings.values() for items in rule.values())}")
    add()

    # ------------------------------------------------------------------
    add("## 1. Полнота и инварианты 2909 строк")
    add()
    add("### 1.1 Сводка по выборкам")
    add()
    summary_rows = []
    for split, _, expected in SPLIT_CONFIG:
        summary = summaries[split]
        summary_rows.append(
            [
                split,
                summary["total"],
                expected,
                summary["complete"],
                summary["incomplete"],
                summary["missing_cells"],
                len(summary["zero_label"]),
                summary["notes"],
            ]
        )
    add(
        _md_table(
            [
                "Выборка",
                "Строк",
                "Ожидается",
                "Полностью размечено",
                "Неполных",
                "Пропущено ячеек",
                "Строк с 0 меток",
                "annotation_notes",
            ],
            summary_rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
    )

    add("### 1.2 Инварианты распределения")
    add()
    checks = [
        ("Нет дублей `row_idx` внутри выборок", not any(inventory["duplicate_within"].values())),
        ("Нет пересечений `row_idx` между выборками", not inventory["overlaps"]),
        ("Все `row_idx` 0..2908 присутствуют", not inventory["missing_keys"]),
        ("Нет `row_idx` вне диапазона 0..2908", not inventory["extra_keys"]),
        ("Размеры выборок совпадают с ожидаемыми", not inventory["size_mismatches"]),
        ("`silver_labeled` — подмножество `silver_pool`", not inventory["silver_not_in_pool"]),
        ("В `silver_labeled` присутствуют все строки `silver_pool`", not inventory["silver_pool_missing"]),
    ]
    for label, ok in checks:
        add(f"- [{'x' if ok else ' '}] {label}")
    add()
    if inventory["problems"]:
        add("**Проблемы:**")
        add()
        for problem in inventory["problems"]:
            add(f"- {problem}")
        add()

    if inventory["missing_keys"]:
        add("#### Первые отсутствующие row_idx")
        add()
        add(", ".join(f"`{key}`" for key in inventory["missing_keys"][:max_detail]))
        if len(inventory["missing_keys"]) > max_detail:
            add(f"_… всего {len(inventory['missing_keys'])}._")
        add()
    if inventory["extra_keys"]:
        add("#### Первые row_idx вне диапазона")
        add()
        add(", ".join(f"`{key}`" for key in inventory["extra_keys"][:max_detail]))
        add()
    if inventory["overlaps"]:
        add("#### Пересечения между выборками")
        add()
        add(
            _md_table(
                ["Выборка A", "Выборка B", "Общих row_idx"],
                [[first, second, count] for first, second, count in inventory["overlaps"]],
                ["---", "---", "---:"],
            )
        )
    for split, duplicates in inventory["duplicate_within"].items():
        if not duplicates:
            continue
        add(f"#### Дубли `row_idx` в `{split}`")
        add()
        add(", ".join(f"`{key}`" for key in duplicates[:max_detail]))
        add()
    if inventory["silver_not_in_pool"]:
        add("#### `silver_labeled` содержит row_idx не из `silver_pool`")
        add()
        add(", ".join(f"`{key}`" for key in inventory["silver_not_in_pool"][:max_detail]))
        add()
    if inventory["silver_pool_missing"]:
        add("#### Ещё не размечено в `silver_labeled` (первые)")
        add()
        add(", ".join(f"`{key}`" for key in inventory["silver_pool_missing"][:max_detail]))
        if len(inventory["silver_pool_missing"]) > max_detail:
            add(f"_… всего {len(inventory['silver_pool_missing'])}._")
        add()

    add("### 1.3 Неполные строки и недопустимые значения")
    add()
    incomplete = [row for row in all_records if not row.complete]
    if not incomplete:
        add("_Все строки имеют полную разметку 14 меток._")
        add()
    else:
        add(f"Найдено **{len(incomplete)}** строк с пропусками. Показаны первые {min(len(incomplete), max_detail)}.")
        add()
        rows = []
        for row in incomplete[:max_detail]:
            issue = "все 14" if len(row.invalid) == len(LABELS) else ", ".join(row.invalid)
            rows.append([row.split, f"`{row.row_idx}`", row.title, len(row.invalid), issue])
        add(
            _md_table(
                ["Выборка", "row_idx", "Title", "Пропущено", "Проблемные метки"],
                rows,
                ["---", "---", "---", "---:", "---"],
            )
        )
        add()

    add("### 1.4 Полностью размеченные строки с суммой меток 0")
    add()
    zero_rows = [row for row in all_records if row.complete and row.label_count == 0]
    if not zero_rows:
        add("_Нет строк с суммой меток `0`._")
        add()
    else:
        add(f"Найдено **{len(zero_rows)}** строк — нарушение правила «минимум одна метка».")
        add()
        add(
            _md_table(
                ["Выборка", "row_idx", "Title", "Type", "Equipment"],
                [
                    [row.split, f"`{row.row_idx}`", row.title, row.exercise_type, row.equipment]
                    for row in zero_rows[:max_detail]
                ],
                ["---", "---", "---", "---", "---"],
            )
        )
        add()

    if any(load_errors.values()):
        add("### 1.5 Ошибки загрузки")
        add()
        for split, error in load_errors.items():
            if error:
                add(f"- `{split}`: {error}")
        add()

    # ------------------------------------------------------------------
    add("## 2. Воронка обогащения `desc_enriched`")
    add()
    add(f"- **Кэш описаний:** `{enriched_path}`")
    add(
        f"- **Итоговый датасет:** `{processed_path}` "
        f"({processed_rows} / {EXPECTED_TOTAL} строк)"
    )
    if enrichment_stats.get("error"):
        add(f"- **Ошибка кэша:** {enrichment_stats['error']}")
    add()
    add("### 2.1 Общая воронка")
    add()
    overall_enrichment_rows = [
        ["Всего строк источника", enrichment_stats["total"]],
        ["С оригинальным `Desc`", enrichment_stats["original"]],
        ["Пустых `Desc`", enrichment_stats["empty"]],
        ["Проверено Gemini (`checked=true`)", enrichment_stats["checked"]],
        ["Найдено описаний (`found=true`)", enrichment_stats["found"]],
        ["`found=false`", enrichment_stats["not_found"]],
        ["Ещё не проверено", enrichment_stats["unchecked"]],
        ["Выявлено `conflict`", enrichment_stats["conflicts"]],
        [
            "Покрытие пустых `Desc`",
            f"{enrichment_stats['found']} / {enrichment_stats['empty']} "
            f"({_fmt(enrichment_stats['found_pct'], 1)}%)",
        ],
        [
            "Итоговое покрытие описаниями",
            f"{enrichment_stats['original'] + enrichment_stats['found']} / "
            f"{enrichment_stats['total']} ({_fmt(enrichment_stats['coverage_pct'], 1)}%)",
        ],
    ]
    add(
        _md_table(
            ["Показатель", "Значение"],
            overall_enrichment_rows,
            ["---", "---:"],
        )
    )

    add("### 2.2 По выборкам")
    add()
    enrichment_rows = []
    for split, _, _ in SPLIT_CONFIG:
        item = enrichment_stats["per_split"].get(split, {})
        enrichment_rows.append(
            [
                split,
                item.get("total", 0),
                item.get("original", 0),
                item.get("empty", 0),
                item.get("checked", 0),
                item.get("found", 0),
                item.get("not_found", 0),
                item.get("conflicts", 0),
                item.get("unchecked", 0),
                _pct(item.get("original", 0) + item.get("found", 0), item.get("total", 0)),
            ]
        )
    add(
        _md_table(
            [
                "Выборка",
                "Всего",
                "Оригинальный Desc",
                "Пустых Desc",
                "Проверено",
                "found=true",
                "found=false",
                "conflict",
                "Не проверено",
                "Покрытие описаниями",
            ],
            enrichment_rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
    )
    add(
        "_`desc_effective` = `Desc`, если он не пуст, иначе `desc_enriched`; "
        "исходные `Desc`/`has_desc` в CSV не перезаписываются._"
    )
    add()

    # ------------------------------------------------------------------
    add("## 3. Аудит подозрительных аномалий")
    add()
    add("Проверяются только полностью размеченные строки. Аномалии не блокируют готовность — их нужно просмотреть вручную.")
    add()
    add("### 3.1 Сводка")
    add()
    rule_rows = []
    for rule_id, description in ANOMALY_RULES:
        counts = [len(findings[split][rule_id]) for split, _, _ in SPLIT_CONFIG]
        rule_rows.append([f"`{rule_id}`", description, *counts, sum(counts)])
    add(
        _md_table(
            ["Правило", "Условие", "gold_dev", "gold_test", "silver_labeled", "Всего"],
            rule_rows,
            ["---", "---", "---:", "---:", "---:", "---:"],
        )
    )

    add("### 3.2 Детали")
    add()
    any_detail = False
    for rule_id, description in ANOMALY_RULES:
        split_items = {
            split: findings[split][rule_id]
            for split, _, _ in SPLIT_CONFIG
            if findings[split][rule_id]
        }
        if not split_items:
            continue
        any_detail = True
        add(f"#### `{rule_id}` — {description}")
        add()
        for split, items in split_items.items():
            add(f"**{split}: {len(items)}**")
            add()
            rows = []
            for row in items[:max_detail]:
                rows.append(
                    [
                        f"`{row.row_idx}`",
                        row.title,
                        row.exercise_type or "—",
                        row.equipment or "—",
                        ", ".join(row.positive) or "0",
                        row.notes,
                    ]
                )
            add(
                _md_table(
                    ["row_idx", "Title", "Type", "Equipment", "Метки", "annotation_notes"],
                    rows,
                    ["---", "---", "---", "---", "---", "---"],
                )
            )
            if len(items) > max_detail:
                add(f"_Показаны первые {max_detail} из {len(items)}._")
            add()
    if not any_detail:
        add("_Аномалий по заданным правилам не найдено._")
        add()

    # ------------------------------------------------------------------
    add("## 4. Статистика для курсовой")
    add()
    add("### 4.1 Число меток на упражнение")
    add()
    stat_rows = []
    for label, getter in (
        ("Всего строк", lambda s: s["total"]),
        ("Полностью размечено", lambda s: s["n"]),
        ("Среднее", lambda s: _fmt(s["mean"])),
        ("Медиана", lambda s: _fmt(s["median"])),
        ("Минимум", lambda s: _fmt(s["min"])),
        ("Максимум", lambda s: _fmt(s["max"])),
    ):
        stat_rows.append(
            [label, *[getter(stats[split]) for split, _, _ in SPLIT_CONFIG]]
        )
    add(
        _md_table(
            ["Показатель", "gold_dev", "gold_test", "silver_labeled"],
            stat_rows,
            ["---", "---:", "---:", "---:"],
        )
    )

    add("### 4.2 Распределение числа меток")
    add()
    distribution_rows = []
    for bucket in ("0", "1", "2", "3", "4+"):
        distribution_rows.append(
            [
                bucket,
                *[
                    f"{stats[split]['distribution'][bucket]} ({_pct(stats[split]['distribution'][bucket], stats[split]['n'])})"
                    for split, _, _ in SPLIT_CONFIG
                ],
            ]
        )
    add(
        _md_table(
            ["Число меток", "gold_dev", "gold_test", "silver_labeled"],
            distribution_rows,
            ["---", "---:", "---:", "---:"],
        )
    )
    add("_`4+` — четыре и более меток; `0` показан отдельно как нарушение полноты._")
    add()

    add("### 4.3 Частота 14 классов")
    add()
    for split, _, _ in SPLIT_CONFIG:
        stat = stats[split]
        add(f"#### {split} (N={stat['n']})")
        add()
        frequency_rows = []
        for label in LABELS:
            count = stat["label_counts"][label]
            frequency_rows.append(
                [
                    f"`{label}` — {LABEL_RU[label]}",
                    count,
                    _pct(count, stat["n"]),
                ]
            )
        add(
            _md_table(
                ["Метка", "Всего", "Доля выборки"],
                frequency_rows,
                ["---", "---:", "---:"],
            )
        )
        add()

    add("### 4.4 Топ-10 пар совместно встречающихся меток")
    add()
    for split, _, _ in SPLIT_CONFIG:
        stat = stats[split]
        add(f"#### {split}")
        add()
        if not stat["top_pairs"]:
            add("_Пар не найдено: нет полностью размеченных строк с ≥2 метками._")
            add()
            continue
        pair_rows = []
        for rank, ((first, second), count) in enumerate(stat["top_pairs"], 1):
            pair_rows.append([rank, f"`{first}` + `{second}`", count, _pct(count, stat["n"])])
        add(
            _md_table(
                ["#", "Пара меток", "Совместно", "Доля строк"],
                pair_rows,
                ["---:", "---", "---:", "---:"],
            )
        )
        add()

    add("### 4.5 Заполненность `has_desc`")
    add()
    desc_rows = []
    for split, _, _ in SPLIT_CONFIG:
        stat = stats[split]
        desc_rows.append(
            [
                split,
                stat["n"],
                stat["desc_true"],
                stat["desc_false"],
                _pct(stat["desc_true"], stat["n"]),
            ]
        )
    add(
        _md_table(
            ["Выборка", "Строк", "has_desc=True", "has_desc=False", "Доля True"],
            desc_rows,
            ["---", "---:", "---:", "---:", "---:"],
        )
    )

    # ------------------------------------------------------------------
    add("## 5. Артефакты и воспроизводимость")
    add()
    add(f"- Отчёт: `{report_path}`")
    add(f"- Кэш описаний: `{enriched_path}`")
    add(f"- Итоговый датасет: `{processed_path}`")
    add(f"- График: {figure_status}")
    add(f"- Журнал: `{log_path}`")
    add("- Команда: `python research/scripts/validate_all_labels.py`")
    add("- Строгий режим: `python research/scripts/validate_all_labels.py --strict`")
    add()

    add("## 6. Краткий вывод")
    add()
    if ready:
        add("- Полнота: **OK** — все 2909 строк размечены, пропусков и нулевых сумм нет.")
    else:
        add(
            f"- Полнота: **не OK** — полностью размечено {total_complete} из {EXPECTED_TOTAL}; "
            f"нулевых сумм: {total_zero}. Смотри раздел 1."
        )
    if all(not values for values in findings.values()):
        add("- Аномалии: **не найдено**.")
    else:
        add(
            "- Аномалии: **"
            + str(sum(len(items) for rule in findings.values() for items in rule.values()))
            + "** находок; они требуют ручной проверки, но не блокируют формальную готовность."
        )
    add(
        "- Статистика: среднее число меток — "
        + ", ".join(
            f"{split} {_fmt(stats[split]['mean'])}"
            for split, _, _ in SPLIT_CONFIG
        )
        + "."
    )
    add(
        f"- Обогащение: найдено **{enrichment_stats['found']}** описаний для "
        f"{enrichment_stats['empty']} пустых `Desc` "
        f"({_fmt(enrichment_stats['found_pct'], 1)}%); "
        f"итоговое покрытие описаниями — **{_fmt(enrichment_stats['coverage_pct'], 1)}%**."
    )
    add()

    return "\n".join(lines).rstrip() + "\n", ready


# ---------------------------------------------------------------------------
# Обновление EXPERIMENT_LOG.md
# ---------------------------------------------------------------------------

def _upsert_marker_block(text: str, start: str, end: str, block: str, anchor: str) -> str:
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), flags=re.DOTALL)
    payload = f"{start}\n\n{block.strip()}\n\n{end}"
    if pattern.search(text):
        return pattern.sub(lambda _match: payload, text, count=1)

    index = text.find(anchor)
    if index == -1:
        return text.rstrip() + "\n\n" + payload + "\n"

    prefix = text[:index].rstrip()
    if prefix.endswith("---"):
        prefix = prefix[:-3].rstrip()
    suffix = text[index:]
    return prefix + "\n\n---\n\n" + payload + "\n\n---\n\n" + suffix


def _fill_silver_train_volume(text: str, value: int) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("| Объём `silver_train` |"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) >= 2:
                cells[1] = str(value)
                lines[index] = "| " + " | ".join(cells) + " |"
            break
    return "\n".join(lines)


def _set_table_value(text: str, prefix: str, value: Any) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith(prefix):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) >= 2:
                cells[1] = str(value)
                lines[index] = "| " + " | ".join(cells) + " |"
            break
    return "\n".join(lines)


def _stage2_block(
    enrichment_stats: dict[str, Any],
    report_path: Path,
    processed_path: Path,
    enriched_path: Path,
) -> str:
    rows = []
    for split, _, _ in SPLIT_CONFIG:
        item = enrichment_stats["per_split"].get(split, {})
        rows.append(
            [
                split,
                item.get("total", 0),
                item.get("original", 0),
                item.get("empty", 0),
                item.get("checked", 0),
                item.get("found", 0),
                item.get("not_found", 0),
                item.get("conflicts", 0),
                item.get("unchecked", 0),
                _pct(item.get("original", 0) + item.get("found", 0), item.get("total", 0)),
            ]
        )
    error_line = (
        f"- **Ошибка кэша:** {enrichment_stats['error']}"
        if enrichment_stats.get("error")
        else "- Кэш описаний прочитан успешно."
    )
    return "\n".join(
        [
            "### Обогащение пустых Desc (авто)",
            "",
            _md_table(
                [
                    "Выборка",
                    "Всего",
                    "Оригинальный Desc",
                    "Пустых Desc",
                    "Проверено",
                    "found=true",
                    "found=false",
                    "conflict",
                    "Не проверено",
                    "Покрытие описаниями",
                ],
                rows,
                ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
            ).strip(),
            "",
            f"- Всего пустых `Desc`: **{enrichment_stats['empty']}**; "
            f"найдено Gemini: **{enrichment_stats['found']}**; "
            f"`found=false`: **{enrichment_stats['not_found']}**; "
            f"`conflict`: **{enrichment_stats['conflicts']}**; "
            f"проверено: **{enrichment_stats['checked']}**; "
            f"не проверено: **{enrichment_stats['unchecked']}**.",
            f"- Покрытие пустых: **{_pct(enrichment_stats['found'], enrichment_stats['empty'])}**; "
            f"итоговое покрытие описаниями: "
            f"**{_pct(enrichment_stats['original'] + enrichment_stats['found'], enrichment_stats['total'])}**.",
            "- Отдельная open-source БД не использовалась; поиск выполнялся через Gemini/веб.",
            error_line,
            f"- Кэш: `{enriched_path}`",
            f"- Итоговый датасет: `{processed_path}`",
            f"- Аудит: {_log_link(report_path)}.",
        ]
    )


def _stage1_block(summaries: dict[str, dict[str, Any]], stats: dict[str, dict[str, Any]], report_path: Path, ready: bool) -> str:
    rows = []
    for split, _, expected in SPLIT_CONFIG:
        summary = summaries[split]
        rows.append(
            [
                split,
                summary["complete"],
                expected,
                _pct(summary["complete"], expected),
                _fmt(stats[split]["mean"]),
                len(summary["zero_label"]),
            ]
        )
    total_complete = sum(summary["complete"] for summary in summaries.values())
    return "\n".join(
        [
            "### Текущий прогресс разметки (авто)",
            "",
            _md_table(
                ["Выборка", "Размечено", "Всего", "Готовность", "Ср. меток", "0 меток"],
                rows,
                ["---", "---:", "---:", "---:", "---:", "---:"],
            ).strip(),
            "",
            f"- Всего размечено: **{total_complete} / {EXPECTED_TOTAL}** "
            f"({_pct(total_complete, EXPECTED_TOTAL)}).",
            f"- Статус: **{'ГОТОВО' if ready else 'НЕ ГОТОВО'}**.",
            f"- Подробный аудит: {_log_link(report_path)}.",
        ]
    )


def _stage3_block(summaries: dict[str, dict[str, Any]], stats: dict[str, dict[str, Any]], report_path: Path, figure_ok: bool, figure_path: Path, ready: bool) -> str:
    rows = []
    for split, _, expected in SPLIT_CONFIG:
        summary = summaries[split]
        rows.append(
            [
                split,
                summary["total"],
                summary["complete"],
                _pct(summary["complete"], EXPECTED_TOTAL),
                _fmt(stats[split]["mean"]),
                _pct(stats[split]["desc_true"], stats[split]["n"]),
                summary["notes"],
            ]
        )
    silver = stats["silver_labeled"]
    top_labels = sorted(
        LABELS,
        key=lambda label: (-silver["label_counts"][label], label),
    )[:5]
    top_text = ", ".join(
        f"`{label}` ({silver['label_counts'][label]})" for label in top_labels
    ) if silver["n"] else "—"
    figure_text = _log_link(figure_path) if figure_ok else f"не построен ({_display_path(figure_path)})"
    return "\n".join(
        [
            "### Фактический объём и статистика разметки (авто)",
            "",
            _md_table(
                [
                    "Выборка",
                    "Строк",
                    "Полностью размечено",
                    "Доля от 2909",
                    "Ср. меток",
                    "has_desc=True",
                    "Заметок",
                ],
                rows,
                ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
            ).strip(),
            "",
            f"- `silver_train` / `silver_labeled`: **{summaries['silver_labeled']['complete']}** строк.",
            f"- Топ-5 меток silver_labeled: {top_text}.",
            f"- Статус разметки: **{'ГОТОВО' if ready else 'НЕ ГОТОВО'}**.",
            f"- Отчёт: {_log_link(report_path)}.",
            f"- График: {figure_text}.",
        ]
    )


def update_experiment_log(
    log_path: Path,
    summaries: dict[str, dict[str, Any]],
    stats: dict[str, dict[str, Any]],
    enrichment_stats: dict[str, Any],
    processed_path: Path,
    enriched_path: Path,
    report_path: Path,
    figure_ok: bool,
    figure_path: Path,
    ready: bool,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = log_path.read_text(encoding="utf-8") if log_path.exists() else "# EXPERIMENT LOG\n"

    text = _upsert_marker_block(
        text,
        LOG_STAGE1_START,
        LOG_STAGE1_END,
        _stage1_block(summaries, stats, report_path, ready),
        "## Блок 2.",
    )
    text = _upsert_marker_block(
        text,
        LOG_STAGE2_START,
        LOG_STAGE2_END,
        _stage2_block(enrichment_stats, report_path, processed_path, enriched_path),
        "## Блок 3.",
    )
    text = _upsert_marker_block(
        text,
        LOG_STAGE3_START,
        LOG_STAGE3_END,
        _stage3_block(summaries, stats, report_path, figure_ok, figure_path, ready),
        "## Блок 4.",
    )

    silver = enrichment_stats["per_split"].get("silver_labeled", {})
    text = _set_table_value(text, "| Строк с пустым `Desc` в `silver_pool` |", silver.get("empty", 0))
    text = _set_table_value(text, "| Найдено в open-source БД |", 0)
    text = _set_table_value(text, "| Найдено через веб-поиск + LLM |", silver.get("found", 0))
    text = _set_table_value(text, "| `found=false` |", silver.get("not_found", 0))
    text = _set_table_value(text, "| Выявлено `metadata_conflict` |", silver.get("conflicts", 0))
    text = _set_table_value(
        text,
        "| Итоговый охват обогащения, % |",
        _pct(
            silver.get("original", 0) + silver.get("found", 0),
            silver.get("total", 0),
        ),
    )
    text = _fill_silver_train_volume(text, summaries["silver_labeled"]["complete"])
    log_path.write_text(text.rstrip() + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Консольный вывод и CLI
# ---------------------------------------------------------------------------

def _print_summary(
    summaries: dict[str, dict[str, Any]],
    stats: dict[str, dict[str, Any]],
    inventory: dict[str, Any],
    findings: dict[str, dict[str, list[RowAudit]]],
    enrichment_stats: dict[str, Any],
    processed_path: Path,
    report_path: Path,
    figure_message: str,
    log_path: Path,
    log_updated: bool,
    ready: bool,
) -> None:
    print("=" * 78)
    print("Labeling validation — gold_dev / gold_test / silver_labeled")
    print("=" * 78)
    for split, _, expected in SPLIT_CONFIG:
        summary = summaries[split]
        print(
            f"{split:14s}: {summary['complete']:4d}/{expected:<4d} полностью, "
            f"{summary['incomplete']:4d} неполных, "
            f"{summary['missing_cells']:5d} пустых ячеек, "
            f"{len(summary['zero_label']):4d} с 0 меток, "
            f"mean={_fmt(stats[split]['mean'])}"
        )
    print()
    print(f"Инварианты 2909 строк: {'OK' if inventory['ok'] else 'НЕ OK'}")
    for problem in inventory["problems"]:
        print(f"  [!] {problem}")
    anomaly_total = sum(len(items) for rule in findings.values() for items in rule.values())
    print(f"Аномалии: {anomaly_total}")
    print(
        f"Обогащение Desc: найдено {enrichment_stats['found']}/{enrichment_stats['empty']} "
        f"({_fmt(enrichment_stats['found_pct'], 1)}%), "
        f"found=false {enrichment_stats['not_found']}, "
        f"conflict {enrichment_stats['conflicts']}, "
        f"покрытие {_fmt(enrichment_stats['coverage_pct'], 1)}%"
    )
    print(f"Статус: {'ГОТОВО' if ready else 'НЕ ГОТОВО'}")
    print(f"Отчёт: {report_path}")
    print(f"Итоговый датасет: {processed_path}")
    print(f"График: {figure_message}")
    print(f"Журнал: {log_path if log_updated else 'не обновлялся'}")
    print("=" * 78)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Финальная проверка и статистика разметки 2909 упражнений.",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help=f"Каталог с CSV (по умолчанию {DEFAULT_DATA_DIR})",
    )
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH), help="Путь к Markdown-отчёту")
    parser.add_argument("--figure", default=str(DEFAULT_FIGURE_PATH), help="Путь к PNG-графику")
    parser.add_argument("--log", default=str(DEFAULT_LOG_PATH), help="Путь к EXPERIMENT_LOG.md")
    parser.add_argument(
        "--enriched",
        default=str(DEFAULT_ENRICHED_PATH),
        help=f"Путь к enriched_descriptions.json (по умолчанию {DEFAULT_ENRICHED_PATH})",
    )
    parser.add_argument(
        "--processed",
        default=str(DEFAULT_PROCESSED_PATH),
        help=f"Путь к all_exercises_labeled.csv (по умолчанию {DEFAULT_PROCESSED_PATH})",
    )
    parser.add_argument("--no-figure", action="store_true", help="Не строить график")
    parser.add_argument("--no-log", action="store_true", help="Не обновлять EXPERIMENT_LOG.md")
    parser.add_argument(
        "--max-detail",
        type=int,
        default=300,
        help="Максимум строк в детальных таблицах (по умолчанию 300)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Вернуть код 1, если разметка не готова (неполнота/дубли/пересечения/0 меток)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    report_path = Path(args.report)
    figure_path = Path(args.figure)
    log_path = Path(args.log)
    enriched_path = Path(args.enriched)
    processed_path = Path(args.processed)
    max_detail = max(1, args.max_detail)

    records_by_split: dict[str, list[RowAudit]] = {}
    load_errors: dict[str, str | None] = {}
    frames: dict[str, pd.DataFrame] = {}

    for split, filename, _expected in SPLIT_CONFIG:
        required = SILVER_REQUIRED if split == "silver_labeled" else GOLD_REQUIRED
        df, error = load_split(data_dir / filename, required)
        frames[split] = df
        load_errors[split] = error
        records_by_split[split] = audit_split(split, df) if not df.empty else []

    pool_df, pool_error = load_split(
        data_dir / "silver_pool.csv",
        [
            "row_idx",
            "Title",
            "Desc",
            "has_desc",
            "Type",
            "BodyPart",
            "Equipment",
            "Level",
            "Is_Compound",
        ],
    )
    pool_keys = set(pool_df["row_idx"].map(_row_key)) if not pool_df.empty else None

    enriched, enriched_error = load_enriched(enriched_path)
    processed = build_processed_dataset(frames, enriched)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(processed_path, index=False, encoding="utf-8-sig")
    source_frames = {
        "gold_dev": frames["gold_dev"],
        "gold_test": frames["gold_test"],
        "silver_labeled": pool_df,
    }
    enrichment_stats = compute_enrichment_stats(source_frames, enriched, enriched_error)

    summaries = {
        split: summarize(records_by_split[split])
        for split, _, _ in SPLIT_CONFIG
    }
    stats = {
        split: compute_statistics(records_by_split[split])
        for split, _, _ in SPLIT_CONFIG
    }
    findings = {
        split: find_anomalies(records_by_split[split])
        for split, _, _ in SPLIT_CONFIG
    }
    inventory = check_inventory(records_by_split, pool_keys, pool_error)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if args.no_figure:
        figure_ok = False
        figure_message = "отключён (--no-figure)"
        figure_status = figure_message
    else:
        figure_ok, figure_message = build_figure(stats, figure_path)
        figure_status = f"`{_display_path(figure_path)}`" if figure_ok else f"не построен — {figure_message}"

    report, ready = build_report(
        timestamp=timestamp,
        data_dir=data_dir,
        records_by_split=records_by_split,
        summaries=summaries,
        stats=stats,
        findings=findings,
        inventory=inventory,
        load_errors=load_errors,
        enrichment_stats=enrichment_stats,
        processed_path=processed_path,
        processed_rows=len(processed),
        enriched_path=enriched_path,
        figure_status=figure_status,
        report_path=report_path,
        log_path=log_path,
        max_detail=max_detail,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    log_updated = False
    if not args.no_log:
        update_experiment_log(
            log_path=log_path,
            summaries=summaries,
            stats=stats,
            enrichment_stats=enrichment_stats,
            processed_path=processed_path,
            enriched_path=enriched_path,
            report_path=report_path,
            figure_ok=figure_ok,
            figure_path=figure_path,
            ready=ready,
        )
        log_updated = True

    _print_summary(
        summaries=summaries,
        stats=stats,
        inventory=inventory,
        findings=findings,
        enrichment_stats=enrichment_stats,
        processed_path=processed_path,
        report_path=report_path,
        figure_message=figure_message,
        log_path=log_path,
        log_updated=log_updated,
        ready=ready,
    )

    if args.strict and not ready:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
