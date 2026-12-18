# -*- coding: utf-8 -*-
"""Live demo of the production movement classifier on 8 exercises.

Run from the project root with the backend venv:

    backend\\venv\\Scripts\\python.exe research/scripts/live_demo_8.py

The script writes ``research/artifacts/tables/live_demo_8.json``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.services.movement_classifier import MovementPatternClassifier  # noqa: E402

CSV = ROOT / "research" / "data" / "processed" / "all_exercises_labeled.csv"
LABELS = [
    "knee_dominant", "hip_dominant", "lunge_unilateral", "horizontal_push",
    "vertical_push", "horizontal_pull", "vertical_pull", "core_flexion_ext",
    "core_anti_movement", "rotation_spiral", "carry_locomotion",
    "explosive_plyometric", "mobility_stretch", "local_isolation",
]
REQUESTED = [
    "Push-press",
    "Single-leg depth squat",
    "Sledgehammer swing",
    "Dumbbell farmer's walk",
    "Toe Touchers",
    "FYR2 Banded Frog Pump",
    "Incline Dumbbell Curl",
    "Barbell Ab Rollout - On Knees",
]


def main() -> None:
    df = pd.read_csv(CSV)
    df["Title"] = df["Title"].astype(str).str.strip()
    clf = MovementPatternClassifier()

    rows = []
    for name in REQUESTED:
        sub = df[df["Title"] == name]
        if sub.empty:
            # Exact title is absent for "Incline Dumbbell Curl": use the
            # closest prefix variant and record this in the output.
            cand = df[df["Title"].str.contains(name, case=False, na=False)]
            if cand.empty:
                continue
            cand = cand.assign(
                _prefix=~cand["Title"].str.startswith(name, na=False),
                _d=(cand["Title"].str.len() - len(name)).abs(),
            ).sort_values(["_prefix", "_d"])
            row = cand.iloc[0]
            matched = row["Title"]
            note = f"exact title absent; used closest '{matched}'"
        else:
            row = sub.iloc[0]
            matched = name
            note = "exact title"

        title = row["Title"]
        desc = row.get("desc_effective")
        if pd.isna(desc):
            desc = None

        clf.classify(title, desc)  # warm-up
        n_rep = 100
        t0 = time.perf_counter()
        for _ in range(n_rep):
            clf.classify(title, desc)
        elapsed = (time.perf_counter() - t0) / n_rep * 1000.0

        probs = clf.predict_proba([title], [desc])[0]
        out = clf.classify(title, desc)
        rows.append({
            "requested": name,
            "matched": matched,
            "note": note,
            "row_idx": int(row["row_idx"]),
            "desc_source": row.get("desc_source"),
            "desc_len": len(str(desc)) if desc else 0,
            "true": [l for l in LABELS if int(row.get(l, 0) or 0) == 1],
            "pred": [p["pattern"] for p in out],
            "fallback": bool(out[0].get("is_fallback")) if out else None,
            "probs": {k: round(float(v), 4) for k, v in
                      sorted(zip(LABELS, probs), key=lambda x: x[1], reverse=True)[:6]},
            "all_probs": {k: round(float(v), 4) for k, v in zip(LABELS, probs)},
            "ms_per_call": round(elapsed, 4),
            "n_pred": len(out),
        })

    out_path = ROOT / "research" / "artifacts" / "tables" / "live_demo_8.json"
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
