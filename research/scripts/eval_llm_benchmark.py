"""Оценка LLM-бенчмарка (Уровень 3) на `gold_test` через единый `eval_utils.py`.

Читает слепые ответы субагентов:
    research/data/caches/llm_benchmark/zero_shot_out_001..006.json
    research/data/caches/llm_benchmark/few_shot_out_001..006.json

Переводит их в бинарные матрицы (300 x 14) и считает те же метрики, что и для
локальных моделей: Macro-F1, Micro-F1, Example-F1, Jaccard, Subset Accuracy,
Hamming Loss + срезы `has_desc` / `Is_Compound` на `gold_test`.

Запуск:
    python research/scripts/eval_llm_benchmark.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_utils as eu  # noqa: E402

BENCH_DIR = eu.CACHE_DIR / "llm_benchmark"
N_BATCHES = 6
EXPECTED_ROWS = 300

LABEL_SET = set(eu.LABEL_COLS)

# Нормализация распространённых вариантов записи меток LLM.
ALIASES: Dict[str, str] = {
    "knee": "knee_dominant",
    "knee_dominance": "knee_dominant",
    "kneedominant": "knee_dominant",
    "squat": "knee_dominant",
    "hip": "hip_dominant",
    "hip_dominance": "hip_dominant",
    "hinge": "hip_dominant",
    "hipdominant": "hip_dominant",
    "lunge": "lunge_unilateral",
    "unilateral": "lunge_unilateral",
    "single_leg": "lunge_unilateral",
    "horizontalpush": "horizontal_push",
    "push_horizontal": "horizontal_push",
    "verticalpush": "vertical_push",
    "push_vertical": "vertical_push",
    "overhead_press": "vertical_push",
    "horizontalpull": "horizontal_pull",
    "pull_horizontal": "horizontal_pull",
    "row": "horizontal_pull",
    "verticalpull": "vertical_pull",
    "pull_vertical": "vertical_pull",
    "pull_up": "vertical_pull",
    "core_flexion": "core_flexion_ext",
    "core_flexion_extension": "core_flexion_ext",
    "flexion_extension": "core_flexion_ext",
    "core_anti_rotation": "core_anti_movement",
    "anti_rotation": "core_anti_movement",
    "anti_extension": "core_anti_movement",
    "core_stability": "core_anti_movement",
    "anti_movement": "core_anti_movement",
    "rotation": "rotation_spiral",
    "rotational": "rotation_spiral",
    "carry": "carry_locomotion",
    "locomotion": "carry_locomotion",
    "explosive": "explosive_plyometric",
    "plyometric": "explosive_plyometric",
    "explosive_power": "explosive_plyometric",
    "mobility": "mobility_stretch",
    "stretch": "mobility_stretch",
    "stretching": "mobility_stretch",
    "isolation": "local_isolation",
    "local": "local_isolation",
}


def normalize_label(raw: Any) -> str:
    value = str(raw).strip().lower()
    value = re.sub(r"[\s\-/]+", "_", value)
    value = re.sub(r"[^a-z0-9_]+", "", value)
    value = re.sub(r"_+", "_", value).strip("_")
    if value in LABEL_SET:
        return value
    return ALIASES.get(value, value)


def load_outputs(prefix: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    files = sorted(BENCH_DIR.glob(f"{prefix}_out_*.json"))
    if len(files) != N_BATCHES:
        raise FileNotFoundError(
            f"Expected {N_BATCHES} files {prefix}_out_*.json, found {len(files)}: "
            f"{[p.name for p in files]}"
        )
    items: List[Dict[str, Any]] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for key in ("predictions", "items", "outputs", "data"):
                if key in payload and isinstance(payload[key], list):
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise ValueError(f"{path.name}: expected a JSON list, got {type(payload).__name__}")
        for obj in payload:
            if not isinstance(obj, dict) or "row_idx" not in obj:
                raise ValueError(f"{path.name}: invalid item {obj!r}")
            items.append(obj)
    return items, [str(p) for p in files]


def items_to_matrix(
    items: Sequence[Mapping[str, Any]],
    test: pd.DataFrame,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    index = {int(row_idx): i for i, row_idx in enumerate(test["row_idx"].tolist())}
    y_pred = np.zeros((len(test), eu.N_LABELS), dtype=np.int8)
    seen: Dict[int, str] = {}
    unknown: Dict[str, int] = {}
    empty_rows: List[int] = []
    too_many: List[Tuple[int, int]] = []
    duplicates: List[int] = []
    invalid_rows: List[int] = []

    for obj in items:
        try:
            row_idx = int(obj["row_idx"])
        except Exception:
            invalid_rows.append(-1)
            continue
        if row_idx not in index:
            invalid_rows.append(row_idx)
            continue
        if row_idx in seen:
            duplicates.append(row_idx)
            continue

        raw_labels = obj.get("labels", obj.get("patterns", obj.get("label", [])))
        if isinstance(raw_labels, str):
            raw_labels = [part for part in re.split(r"[;,]", raw_labels) if part.strip()]
        if not isinstance(raw_labels, (list, tuple, set)):
            raw_labels = [raw_labels]

        normalized: List[str] = []
        for raw in raw_labels:
            label = normalize_label(raw)
            if label in LABEL_SET:
                if label not in normalized:
                    normalized.append(label)
            else:
                unknown[str(raw)] = unknown.get(str(raw), 0) + 1

        if len(normalized) == 0:
            empty_rows.append(row_idx)
        if len(normalized) > 4:
            too_many.append((row_idx, len(normalized)))

        seen[row_idx] = "ok"
        for label in normalized:
            y_pred[index[row_idx], eu.LABEL_COLS.index(label)] = 1

    missing = [row_idx for row_idx in index if row_idx not in seen]
    stats = {
        "n_items": len(items),
        "n_unique_rows": len(seen),
        "n_missing_rows": len(missing),
        "missing_rows": missing[:20],
        "n_invalid_rows": len(invalid_rows),
        "invalid_rows": invalid_rows[:20],
        "n_duplicate_rows": len(duplicates),
        "duplicate_rows": duplicates[:20],
        "n_empty_predictions": len(empty_rows),
        "empty_prediction_rows": empty_rows[:20],
        "n_more_than_4_labels": len(too_many),
        "more_than_4_label_rows": too_many[:20],
        "unknown_labels": dict(sorted(unknown.items(), key=lambda kv: -kv[1])),
        "avg_predicted_labels": float(y_pred.sum(axis=1).mean()),
        "rows_with_zero_labels": int((y_pred.sum(axis=1) == 0).sum()),
    }
    return y_pred, stats


def save_llm_run(
    run_name: str,
    mode: str,
    test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    stats: Dict[str, Any],
    files: Sequence[str],
) -> Dict[str, Any]:
    metrics = eu.compute_metrics(y_true, y_pred, probs=None)
    metrics.update(
        {
            "n": int(len(y_true)),
            "level": "3",
            "model": "DeepSeek V4.1 Flash (opencode-go, isolated subagents)",
            "mode": mode,
            "fallback_rows": int((y_pred.sum(axis=1) == 0).sum()),
            "macro_map": float("nan"),
            "lrap": float("nan"),
            "llm_stats": stats,
        }
    )
    per_class = eu.per_class_table(y_true, y_pred, probs=None, thresholds=None)
    slices = eu.slice_metrics(test, y_true, y_pred, probs=None)

    run_dir = eu.PREDICTIONS_DIR / eu.slugify(run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    eu.save_json(run_dir / "metrics.json", metrics)
    per_class.to_csv(run_dir / "per_class.csv", index=False, encoding="utf-8-sig")
    slices.to_csv(run_dir / "slices.csv", index=False, encoding="utf-8-sig")

    pred_rows = pd.DataFrame(
        {
            "row_idx": test["row_idx"].to_numpy(),
            "Title": test["Title"].to_numpy(),
            "has_desc": test["has_desc"].to_numpy(),
            "Is_Compound": test["Is_Compound"].to_numpy(),
            "true_labels": [
                ";".join(eu.LABEL_COLS[k] for k in np.flatnonzero(y_true[i]))
                for i in range(len(y_true))
            ],
            "pred_labels": [
                ";".join(eu.LABEL_COLS[k] for k in np.flatnonzero(y_pred[i]))
                for i in range(len(y_pred))
            ],
        }
    )
    pred_rows.to_csv(run_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    eu.save_json(
        run_dir / "llm_meta.json",
        {"mode": mode, "files": list(files), "stats": stats, "run_name": run_name},
    )

    metrics_md = eu.markdown_table(
        pd.DataFrame(
            [{"metric": key, "value": metrics.get(key, np.nan)} for key in eu.METRIC_ORDER]
        )
    )
    report = [
        f"# {run_name}",
        "",
        "> Слепой прогон LLM на `gold_test`; ответы получены изолированными "
        "субагентами без доступа к правильным меткам. Метрики посчитаны "
        "`research/scripts/eval_llm_benchmark.py` через `eval_utils.py`.",
        "",
        f"Режим: **{mode}**",
        "",
        "### Метрики (gold_test)",
        "",
        metrics_md,
        "",
        "### Per-class (gold_test)",
        "",
        eu.markdown_table(per_class),
        "",
        "### Срезы (gold_test)",
        "",
        eu.markdown_table(slices),
        "",
        "### Валидность ответа",
        "",
        "```json",
        json.dumps(stats, ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    (run_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    return {
        "run_name": run_name,
        "mode": mode,
        "metrics": metrics,
        "per_class": per_class,
        "slices": slices,
        "stats": stats,
        "run_dir": str(run_dir),
    }


def main() -> None:
    df = eu.load_dataset()
    test = df[df["split"] == eu.SPLIT_TEST].copy().reset_index(drop=True)
    if len(test) != EXPECTED_ROWS:
        raise ValueError(f"gold_test must contain {EXPECTED_ROWS} rows, got {len(test)}")
    y_true = eu.get_labels(test)

    results: List[Dict[str, Any]] = []
    for prefix, mode, run_name in (
        (
            "zero_shot",
            "Zero-shot",
            "Уровень 3 — DeepSeek Zero-shot",
        ),
        (
            "few_shot",
            "Few-shot",
            "Уровень 3 — DeepSeek Few-shot",
        ),
    ):
        print(f"[{mode}] loading {prefix}_out_*.json ...", flush=True)
        items, files = load_outputs(prefix)
        y_pred, stats = items_to_matrix(items, test)
        print(
            f"[{mode}] rows={stats['n_unique_rows']}/{EXPECTED_ROWS}, "
            f"missing={stats['n_missing_rows']}, empty={stats['n_empty_predictions']}, "
            f"unknown={stats['unknown_labels']}, avg_labels={stats['avg_predicted_labels']:.2f}",
            flush=True,
        )
        result = save_llm_run(run_name, mode, test, y_true, y_pred, stats, files)
        tm = result["metrics"]
        print(
            f"[{mode}] Macro-F1={tm['macro_f1']:.4f}, Micro-F1={tm['micro_f1']:.4f}, "
            f"Example-F1={tm['example_f1']:.4f}, Subset Acc={tm['subset_accuracy']:.4f}",
            flush=True,
        )
        results.append(result)

    payload = {
        "model": "DeepSeek V4.1 Flash",
        "provider": "opencode-go",
        "harness": "OpenCode isolated subagents (1 subagent = 1 batch of 50)",
        "input_mode": "Enriched (Text+Meta), field desc_effective",
        "few_shot_examples": str(BENCH_DIR / "few_shot_examples.json"),
        "test_split": eu.SPLIT_TEST,
        "n_test": len(test),
        "results": {
            r["mode"]: {
                "run_name": r["run_name"],
                "metrics": r["metrics"],
                "stats": r["stats"],
                "run_dir": r["run_dir"],
            }
            for r in results
        },
    }
    eu.save_json(eu.MODELS_DIR / "llm_benchmark_results.json", payload)

    summary_rows = []
    for r in results:
        tm = r["metrics"]
        summary_rows.append(
            {
                "level": "3",
                "model": f"DeepSeek {r['mode']}",
                "dev_macro_f1": float("nan"),
                "macro_f1": tm["macro_f1"],
                "micro_f1": tm["micro_f1"],
                "weighted_f1": tm["weighted_f1"],
                "example_f1": tm["example_f1"],
                "jaccard_samples": tm["jaccard_samples"],
                "subset_accuracy": tm["subset_accuracy"],
                "hamming_loss": tm["hamming_loss"],
                "macro_map": float("nan"),
                "lrap": float("nan"),
                "latency_batch_ms": float("nan"),
                "latency_single_ms": float("nan"),
                "artifact_mb": float("nan"),
                "n_empty_predictions": r["stats"]["n_empty_predictions"],
                "avg_predicted_labels": r["stats"]["avg_predicted_labels"],
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        eu.TABLES_DIR / "stage_04c_llm_summary.csv", index=False, encoding="utf-8-sig"
    )
    (eu.TABLES_DIR / "stage_04c_llm_summary.md").write_text(
        "# Stage 4C — DeepSeek LLM benchmark (gold_test)\n\n"
        + eu.markdown_table(summary)
        + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 100)
    print("LLM BENCHMARK — ИТОГИ (gold_test)")
    print("=" * 100)
    print(eu.markdown_table(summary))
    print(f"\nSaved {eu.MODELS_DIR / 'llm_benchmark_results.json'}")


if __name__ == "__main__":
    main()
