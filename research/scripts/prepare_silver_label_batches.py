"""Stage 3, Step 1: подготовка батчей для multi-label разметки silver_pool.

Создаёт:
  research/data/caches/opencode_label/few_shot_examples.json
  research/data/caches/opencode_label/in_001.json ... (по 45 упражнений)

Запуск:
    python research/scripts/prepare_silver_label_batches.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

RESEARCH_DIR = Path(__file__).resolve().parents[1]
SILVER_PATH = RESEARCH_DIR / "data" / "splits" / "silver_pool.csv"
GOLD_DEV_PATH = RESEARCH_DIR / "data" / "splits" / "gold_dev.csv"
LABELED_PATH = RESEARCH_DIR / "data" / "splits" / "silver_labeled.csv"
CACHE_PATH = RESEARCH_DIR / "data" / "caches" / "enriched_descriptions.json"
OUT_DIR = RESEARCH_DIR / "data" / "caches" / "opencode_label"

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

BATCH_SIZE = 45

HARD_CASES = {
    9,
    32,
    460,
    657,
    790,
    976,
    1296,
    1554,
    1595,
    1924,
    2422,
    2461,
    2716,
    2796,
}


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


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


def build_few_shot(gold: pd.DataFrame, cache: dict) -> list[dict]:
    examples = []
    for _, row in gold.iterrows():
        idx = int(row["row_idx"])
        labels = [label for label in LABELS if str(row.get(label, "")).strip() == "1"]
        if not labels:
            continue

        original_desc = str(row.get("Desc", "") or "").strip()
        has_desc = as_bool(row.get("has_desc"))
        entry = cache.get(str(idx), {})
        enriched = ""
        enriched_source = ""
        if entry.get("found") and str(entry.get("desc_enriched", "")).strip():
            enriched = str(entry["desc_enriched"]).strip()
            enriched_source = str(entry.get("source") or "enriched")

        if has_desc and original_desc:
            desc_effective = original_desc
            desc_source = "original"
        elif enriched:
            desc_effective = enriched
            desc_source = enriched_source or "enriched"
        else:
            desc_effective = ""
            desc_source = "not_found"

        examples.append(
            {
                "row_idx": idx,
                "Title": str(row.get("Title", "")),
                "Type": str(row.get("Type", "")),
                "BodyPart": str(row.get("BodyPart", "")),
                "Equipment": str(row.get("Equipment", "")),
                "Level": str(row.get("Level", "")),
                "Is_Compound": int(row.get("Is_Compound", 0)),
                "desc_effective": desc_effective,
                "desc_source": desc_source,
                "labels": labels,
                "annotation_notes": str(row.get("annotation_notes", "") or ""),
                "hard_case": idx in HARD_CASES,
            }
        )

    examples.sort(key=lambda item: item["row_idx"])
    return examples


def effective_description(row: pd.Series, cache: dict) -> tuple[str, str]:
    original = str(row.get("Desc", "") or "").strip()
    has_desc = as_bool(row.get("has_desc"))
    if has_desc and original:
        return original, "original"

    entry = cache.get(str(int(row["row_idx"])), {})
    if entry.get("found") and str(entry.get("desc_enriched", "")).strip():
        return (
            str(entry["desc_enriched"]).strip(),
            str(entry.get("source") or "enriched"),
        )
    return "", "not_found"


def main() -> None:
    if not SILVER_PATH.exists():
        raise FileNotFoundError(SILVER_PATH)
    if not GOLD_DEV_PATH.exists():
        raise FileNotFoundError(GOLD_DEV_PATH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = load_json(CACHE_PATH, default={})
    if not isinstance(cache, dict):
        raise ValueError("enriched_descriptions.json должен быть JSON-объектом")

    gold = pd.read_csv(GOLD_DEV_PATH, dtype=str, keep_default_na=False)
    few_shot = build_few_shot(gold, cache)
    save_json(OUT_DIR / "few_shot_examples.json", few_shot)
    print(f"few-shot примеров: {len(few_shot)} (hard cases: {sum(1 for x in few_shot if x['hard_case'])})")

    silver = pd.read_csv(SILVER_PATH)
    silver = silver.sort_values("row_idx").reset_index(drop=True)

    already_labeled: set[int] = set()
    if LABELED_PATH.exists():
        labeled = pd.read_csv(LABELED_PATH, usecols=["row_idx"])
        already_labeled = {int(x) for x in labeled["row_idx"].tolist()}
        print(f"silver_labeled уже содержит: {len(already_labeled)} строк")

    pending = silver[~silver["row_idx"].astype(int).isin(already_labeled)].copy()
    print(f"silver_pool: {len(silver)}, к разметке: {len(pending)}")

    # Чистим только старые входные батчи; out-файлы не трогаем.
    for old in OUT_DIR.glob("in_*.json"):
        if old.name.startswith("in_"):
            old.unlink()
    retry_path = OUT_DIR / "retry_in.json"
    if retry_path.exists():
        retry_path.unlink()

    rows = []
    for _, row in pending.iterrows():
        desc_effective, _ = effective_description(row, cache)
        rows.append(
            {
                "row_idx": int(row["row_idx"]),
                "Title": str(row["Title"]),
                "Type": str(row["Type"]),
                "BodyPart": str(row["BodyPart"]),
                "Equipment": str(row["Equipment"]),
                "Level": str(row["Level"]),
                "Is_Compound": int(row["Is_Compound"]),
                "Knee_Load": int(row["Knee_Load"]),
                "Spine_Load": int(row["Spine_Load"]),
                "Overhead_Mvmt": int(row["Overhead_Mvmt"]),
                "desc_effective": desc_effective,
            }
        )

    total_batches = math.ceil(len(rows) / BATCH_SIZE) if rows else 0
    for number, start in enumerate(range(0, len(rows), BATCH_SIZE), start=1):
        chunk = rows[start : start + BATCH_SIZE]
        save_json(OUT_DIR / f"in_{number:03d}.json", chunk)

    print(f"батчей: {total_batches} по {BATCH_SIZE} (последний может быть меньше)")
    print(f"каталог: {OUT_DIR}")


if __name__ == "__main__":
    main()
