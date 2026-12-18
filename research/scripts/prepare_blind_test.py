"""Подготовка слепого LLM-бенчмарка на `gold_test` (Этап 4, Уровень 3).

Скрипт выгружает 300 строк `gold_test` в 6 батчей по 50 строк **без правильных
меток и без `annotation_notes`**. Входные файлы содержат только текст и
метаданные в режиме `Enriched (Text+Meta)` с полем `desc_effective`.

Дополнительно формируется компактный `few_shot_examples.json` из `gold_dev`
(только gold_dev, не gold_test) — калиброванные примеры, покрывающие все 14
меток и пограничные случаи из `ANNOTATION_GUIDE.md`.

Запуск:
    python research/scripts/prepare_blind_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_utils as eu  # noqa: E402

BENCH_DIR = eu.CACHE_DIR / "llm_benchmark"
BATCH_SIZE = 50
N_BATCHES = 6
RANDOM_SEED = eu.RANDOM_SEED

# Калиброванные примеры из gold_dev: покрывают все 14 меток и пограничные
# правила (анти-ротация vs ротация, reverse fly vs horizontal_pull,
# статическая растяжка, thruster, push-press, multi-label и т.п.).
FEW_SHOT_ROW_IDS = [
    # базовые механические паттерны
    1805,  # Barbell front squat -> knee_dominant
    1299,  # Good Morning -> hip_dominant
    1924,  # Dumbbell Pistol Squat -> knee_dominant + lunge_unilateral
    928,   # Wide-grip bench press -> horizontal_push
    2432,  # Seated Banded Barbell Shoulder Press -> vertical_push
    1657,  # Alternating Kettlebell Row -> horizontal_pull
    1408,  # Band Assisted Pull-up Pronated -> vertical_pull
    48,    # Dumbbell Fix Dumbbell Sit-Up -> core_flexion_ext
    163,   # Standing cable high-to-low twist -> rotation_spiral
    1333,  # Sled push -> carry_locomotion
    1331,  # Box jump -> knee_dominant + explosive_plyometric
    400,   # UNS Rocking Adductor Stretch -> mobility_stretch (static)
    2422,  # Back Flyes - With Bands -> local_isolation (not horizontal_pull)
    2796,  # Dumbbell Tricep Extension -Pronated Grip -> local_isolation
    # пограничные и составные случаи
    460,   # Plank with Hand Tap -> core_anti_movement (not rotation)
    657,   # Ball Stir-The-Pot -> core_anti_movement (not rotation)
    2136,  # All Fours Quad Stretch -> strictly mobility_stretch
    1795,  # Push-press -> vertical_push + explosive_plyometric
    2567,  # FYR Dumbbell Thruster -> knee_dominant + vertical_push
    294,   # Gorilla burpee -> 4 labels
    2187,  # Walking lunge with hip extension -> 3 labels
    489,   # Plank Pike to Renegade Row -> 3 labels
]


def clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).strip()


def build_blind_row(row: pd.Series) -> Dict[str, Any]:
    """Строка без меток и annotation_notes, только входные признаки."""
    desc = clean(row.get("desc_effective"))
    item = {
        "row_idx": int(row["row_idx"]),
        "Title": clean(row.get("Title")),
        "Type": clean(row.get("Type")),
        "BodyPart": clean(row.get("BodyPart")),
        "Equipment": clean(row.get("Equipment")),
        "Level": clean(row.get("Level")),
        "Is_Compound": int(row.get("Is_Compound", 0)),
        "has_desc": bool(row.get("has_desc", False)),
        "desc_effective": desc,
    }
    # Готовый текст в точном формате eval_utils.build_texts(include_meta=True).
    item["text"] = (
        f"Title: {item['Title']} | Type: {item['Type']} | "
        f"BodyPart: {item['BodyPart']} | Equipment: {item['Equipment']} | "
        f"Compound: {'Yes' if item['Is_Compound'] == 1 else 'No'} | "
        f"Description: {desc}"
    )
    return item


def build_few_shot(df: pd.DataFrame) -> List[Dict[str, Any]]:
    dev = df[df["split"] == eu.SPLIT_DEV].set_index("row_idx")
    missing = [idx for idx in FEW_SHOT_ROW_IDS if idx not in dev.index]
    if missing:
        raise ValueError(f"few-shot row_idx not found in gold_dev: {missing}")

    examples: List[Dict[str, Any]] = []
    for idx in FEW_SHOT_ROW_IDS:
        row = dev.loc[idx]
        if isinstance(row, pd.DataFrame):  # защита от дублей row_idx
            row = row.iloc[0]
        labels = [label for label in eu.LABEL_COLS if int(row[label]) == 1]
        examples.append(
            {
                "row_idx": int(idx),
                "Title": clean(row.get("Title")),
                "Type": clean(row.get("Type")),
                "BodyPart": clean(row.get("BodyPart")),
                "Equipment": clean(row.get("Equipment")),
                "Is_Compound": int(row.get("Is_Compound", 0)),
                "has_desc": bool(row.get("has_desc", False)),
                "desc_effective": clean(row.get("desc_effective")),
                "labels": labels,
                "annotation_notes": clean(row.get("annotation_notes")),
            }
        )
    return examples


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    df = eu.load_dataset()
    test = df[df["split"] == eu.SPLIT_TEST].copy()
    if len(test) != 300:
        raise ValueError(f"gold_test must contain 300 rows, got {len(test)}")

    # Детерминированное перемешивание: батчи не совпадают с порядком CSV.
    rng = np.random.default_rng(RANDOM_SEED)
    order = rng.permutation(len(test))
    test = test.iloc[order].reset_index(drop=True)

    rows = [build_blind_row(row) for _, row in test.iterrows()]
    forbidden = set(eu.LABEL_COLS) | {"annotation_notes", "split", "pred_labels"}
    for item in rows:
        leaked = forbidden.intersection(item)
        if leaked:
            raise AssertionError(f"Label leakage in blind item: {sorted(leaked)}")

    for batch_idx in range(N_BATCHES):
        chunk = rows[batch_idx * BATCH_SIZE : (batch_idx + 1) * BATCH_SIZE]
        if len(chunk) != BATCH_SIZE:
            raise AssertionError(f"Batch {batch_idx + 1} has {len(chunk)} rows")
        path = BENCH_DIR / f"in_{batch_idx + 1:03d}.json"
        path.write_text(json.dumps(chunk, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {path} ({len(chunk)} rows)")

    few_shot = build_few_shot(df)
    few_shot_path = BENCH_DIR / "few_shot_examples.json"
    few_shot_path.write_text(
        json.dumps(few_shot, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    covered = sorted({label for ex in few_shot for label in ex["labels"]})
    print(f"Saved {few_shot_path} ({len(few_shot)} examples, labels={len(covered)}/14)")

    manifest = {
        "source_split": eu.SPLIT_TEST,
        "n_rows": len(rows),
        "n_batches": N_BATCHES,
        "batch_size": BATCH_SIZE,
        "input_mode": "Enriched (Text+Meta)",
        "desc_field": "desc_effective",
        "contains_labels": False,
        "contains_annotation_notes": False,
        "random_seed": RANDOM_SEED,
        "few_shot_source": eu.SPLIT_DEV,
        "few_shot_n": len(few_shot),
        "few_shot_labels": covered,
        "columns": list(rows[0].keys()),
    }
    manifest_path = BENCH_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {manifest_path}")
    print("Blind test ready. Labels and annotation_notes are NOT exported.")


if __name__ == "__main__":
    main()
