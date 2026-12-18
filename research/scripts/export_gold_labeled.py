#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Экспорт размеченного Golden-датасета (gold_dev + gold_test).

Создаёт единый датасет из 450 упражнений:
  research/data/processed/gold_labeled.csv

Колонки:
  * split — gold_dev / gold_test;
  * row_idx, Title, Desc, has_desc, метаданные;
  * desc_enriched — описание из кэша обогащения (для строк без Desc);
  * text — Desc, а при его отсутствии desc_enriched;
  * text_source — original / enriched / missing;
  * 14 бинарных меток паттернов движения;
  * label_count, labels — число и список положительных меток;
  * annotation_notes.

CSV сохраняется в UTF-8-SIG для корректного открытия в Excel.
Исходные gold_dev.csv / gold_test.csv не изменяются.

Запуск:
    python research/scripts/export_gold_labeled.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

RESEARCH_DIR = Path(__file__).resolve().parents[1]
SPLITS_DIR = RESEARCH_DIR / "data" / "splits"
ENRICHED_PATH = RESEARCH_DIR / "data" / "caches" / "enriched_descriptions.json"
OUTPUT_PATH = RESEARCH_DIR / "data" / "processed" / "gold_labeled.csv"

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

SPLITS: list[tuple[str, str, int]] = [
    ("gold_dev", "gold_dev.csv", 150),
    ("gold_test", "gold_test.csv", 300),
]

BASE_COLUMNS = [
    "split",
    "row_idx",
    "Title",
    "Desc",
    "has_desc",
    "desc_enriched",
    "text",
    "text_source",
    "Type",
    "BodyPart",
    "Equipment",
    "Level",
    "Is_Compound",
    *LABELS,
    "label_count",
    "labels",
    "annotation_notes",
]


def _text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.casefold() in {"nan", "none", "<na>"} else text


def load_split(name: str, filename: str, expected_rows: int) -> pd.DataFrame:
    path = SPLITS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл разметки: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if len(df) != expected_rows:
        raise ValueError(f"{name}: ожидалось {expected_rows} строк, получено {len(df)}")

    missing = [c for c in ["row_idx", "Title", "Desc", "has_desc", *LABELS] if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: отсутствуют колонки: {', '.join(missing)}")

    # Проверяем полноту меток и приводим их к строгому 0/1.
    for label in LABELS:
        values = df[label].map(_text)
        invalid = sorted(set(values) - {"0", "1"})
        if invalid:
            raise ValueError(f"{name}.{label}: недопустимые значения {invalid}")
        df[label] = values.astype(int)

    label_sum = df[LABELS].sum(axis=1)
    zero_rows = df.loc[label_sum == 0, "row_idx"].tolist()
    if zero_rows:
        raise ValueError(f"{name}: строки без меток: {zero_rows[:20]}")

    df["split"] = name
    return df


def load_enriched() -> dict[str, dict]:
    if not ENRICHED_PATH.exists():
        return {}
    with ENRICHED_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    enriched = load_enriched()
    frames = [load_split(name, filename, expected) for name, filename, expected in SPLITS]
    df = pd.concat(frames, ignore_index=True, sort=False)

    if len(df) != 450:
        raise ValueError(f"Ожидалось 450 строк, получено {len(df)}")
    if df["row_idx"].duplicated().any():
        dup = df.loc[df["row_idx"].duplicated(), "row_idx"].tolist()
        raise ValueError(f"Дубли row_idx: {dup[:20]}")

    source_text = df["Desc"].map(_text)
    enriched_text = df["row_idx"].map(
        lambda value: _text(enriched.get(str(int(value)), {}).get("desc_enriched", ""))
    )

    df["Desc"] = source_text
    df["desc_enriched"] = enriched_text
    df["text"] = source_text.where(source_text.ne(""), enriched_text)
    df["text_source"] = "missing"
    df.loc[source_text.ne(""), "text_source"] = "original"
    df.loc[source_text.eq("") & enriched_text.ne(""), "text_source"] = "enriched"
    df["has_desc"] = source_text.ne("")

    df["label_count"] = df[LABELS].sum(axis=1).astype(int)
    df["labels"] = df[LABELS].apply(
        lambda row: "|".join(label for label in LABELS if int(row[label]) == 1),
        axis=1,
    )

    df = df[BASE_COLUMNS].sort_values(
        ["split", "row_idx"],
        key=lambda s: s.map({"gold_dev": 0, "gold_test": 1}) if s.name == "split" else s,
    ).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("Экспорт Golden-датасета завершён.")
    print(f"  файл: {OUTPUT_PATH}")
    print(f"  строк: {len(df)}")
    for split, count in df.groupby("split", sort=False).size().items():
        print(f"  {split}: {count}")
    print(f"  text_source: {df['text_source'].value_counts().to_dict()}")
    print(f"  строк с непустым text: {int(df['text'].ne('').sum())}/{len(df)}")
    print(f"  среднее число меток: {df['label_count'].mean():.2f}")
    print("  частоты меток:")
    for label in LABELS:
        print(f"    {label:<22} {int(df[label].sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
