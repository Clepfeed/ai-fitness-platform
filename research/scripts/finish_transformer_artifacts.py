"""Завершает артефакты Уровня 2Б после успешного обучения, но упавшего
ONNX-логирования (UnicodeEncodeError в консоли Windows).

Не переобучает модели: читает сохранённые чекпоинты, метрики, пороги и
predictions, повторно экспортирует ONNX, проверяет ORT vs PyTorch и собирает
`transformer_results.json` + сводные таблицы.

Запуск:
    python research/scripts/finish_transformer_artifacts.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_utils as eu  # noqa: E402
import train_transformer as tt  # noqa: E402


MODE_DIRS = {
    "Text-only": eu.MODELS_DIR / "transformer" / "2b_enriched_text-only",
    "Text+Meta": eu.MODELS_DIR / "transformer" / "2b_enriched_text_meta",
}
RUN_DIRS = {
    "Text-only": eu.PREDICTIONS_DIR / "2_bert-small_enriched_text-only",
    "Text+Meta": eu.PREDICTIONS_DIR / "2_bert-small_enriched_text_meta",
}


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_extra_from_report(path: Path) -> Dict[str, Any]:
    """Достаёт последний ```json ... ``` блок из report.md (extra payload)."""
    text = path.read_text(encoding="utf-8")
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text, flags=re.S)
    if not blocks:
        return {}
    return json.loads(blocks[-1])


def mode_entry(input_mode: str) -> Dict[str, Any]:
    mode_dir = MODE_DIRS[input_mode]
    run_dir = RUN_DIRS[input_mode]
    metrics = read_json(run_dir / "metrics.json")
    thresholds_payload = read_json(run_dir / "thresholds.json")
    history = read_json(mode_dir / "training_history.json")
    extra = parse_extra_from_report(run_dir / "report.md")

    dev_metrics = extra.get("dev_metrics", {})
    if not dev_metrics:
        best = max(history, key=lambda r: r["dev_macro_f1"])
        dev_metrics = {
            "macro_f1": best["dev_macro_f1"],
            "micro_f1": best["dev_micro_f1"],
            "example_f1": best["dev_example_f1"],
            "hamming_loss": best["dev_hamming_loss"],
        }
    latency = extra.get("latency", {})
    checkpoint = mode_dir / "best_model.pt"
    device = "cpu"
    model_name = "google/bert_uncased_L-4_H-512_A-8"
    model_label = "BERT-small"
    short_name = f"{model_label} | Enriched ({input_mode})"

    return {
        "short_name": short_name,
        "input_mode": input_mode,
        "include_meta": input_mode == "Text+Meta",
        "dev_metrics": dev_metrics,
        "test_metrics": {
            key: metrics[key]
            for key in [
                "macro_f1",
                "micro_f1",
                "weighted_f1",
                "example_f1",
                "jaccard_samples",
                "subset_accuracy",
                "hamming_loss",
                "macro_map",
                "lrap",
                "n",
                "fallback_rows",
            ]
            if key in metrics
        },
        "thresholds": {
            label: float(thresholds_payload["thresholds"][label])
            for label in eu.LABEL_COLS
        },
        "latency": latency,
        "artifact_mb": checkpoint.stat().st_size / (1024.0 ** 2),
        "best_epoch": int(metrics.get("best_epoch", max(history, key=lambda r: r["dev_macro_f1"])["epoch"])),
        "history": history,
        "run_dir": str(run_dir),
        "artifact_path": str(checkpoint),
        "model_name": model_name,
        "model_label": model_label,
        "device": device,
    }


def load_checkpoint(input_mode: str) -> tuple[Any, Any, Dict[str, Any]]:
    mode_dir = MODE_DIRS[input_mode]
    checkpoint = torch.load(
        mode_dir / "best_model.pt", map_location="cpu", weights_only=False
    )
    model_name = "google/bert_uncased_L-4_H-512_A-8"
    tokenizer = tt.AutoTokenizer.from_pretrained(model_name)
    try:
        model = tt.AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=eu.N_LABELS,
            problem_type="multi_label_classification",
            attn_implementation="eager",
        )
    except TypeError:
        model = tt.AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=eu.N_LABELS,
            problem_type="multi_label_classification",
        )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, tokenizer, checkpoint


def main() -> None:
    df = eu.load_dataset()
    _train, _dev, test = eu.split_dataset(df)
    y_test = eu.get_labels(test)

    entries = {mode: mode_entry(mode) for mode in MODE_DIRS}
    payload: Dict[str, Any] = {
        "model_name": "google/bert_uncased_L-4_H-512_A-8",
        "model_label": "BERT-small",
        "device": "cpu",
        "max_length": tt.MAX_LENGTH,
        "desc_dropout": tt.DESC_DROPOUT,
        "batch_size": tt.BATCH_SIZE,
        "learning_rate": tt.LEARNING_RATE,
        "weight_decay": tt.WEIGHT_DECAY,
        "epochs_max": tt.EPOCHS,
        "patience": tt.PATIENCE,
        "pos_weight": {},
        "modes": entries,
    }

    # pos_weight для отчёта.
    train = df[df["split"] == eu.SPLIT_TRAIN]
    y_train = eu.get_labels(train)
    pos = y_train.sum(axis=0).astype(np.float64)
    neg = len(y_train) - pos
    payload["pos_weight"] = dict(
        zip(eu.LABEL_COLS, map(float, np.clip(neg / np.maximum(pos, 1.0), 1.0, 15.0)))
    )

    # --- ONNX для Text+Meta -------------------------------------------------
    model, tokenizer, checkpoint = load_checkpoint("Text+Meta")
    run_dir = RUN_DIRS["Text+Meta"]
    test_probs = np.load(run_dir / "test_probs.npy").astype(np.float64)
    thresholds = np.array(
        [entries["Text+Meta"]["thresholds"][label] for label in eu.LABEL_COLS],
        dtype=np.float64,
    )
    best_result = {
        "model_obj": model,
        "tokenizer": tokenizer,
        "thresholds": thresholds,
        "test_probs": test_probs,
        "dev_metrics": entries["Text+Meta"]["dev_metrics"],
        "test_metrics": entries["Text+Meta"]["test_metrics"],
        "model_name": payload["model_name"],
        "model_label": payload["model_label"],
        "best_epoch": entries["Text+Meta"]["best_epoch"],
    }
    onnx_info = tt.export_onnx_and_verify(best_result, test, test_probs)
    payload["onnx"] = onnx_info

    eu.save_json(eu.MODELS_DIR / "transformer_results.json", payload)

    # --- сводные таблицы ----------------------------------------------------
    rows = []
    for mode, e in entries.items():
        tm = e["test_metrics"]
        dm = e["dev_metrics"]
        lat = e.get("latency", {})
        artifact_mb = e["artifact_mb"]
        model_name = f"BERT-small | Enriched ({mode})"
        if mode == "Text+Meta":
            model_name = "BERT-small | Enriched (Text+Meta) → ONNX"
            lat = onnx_info["latency"]
            artifact_mb = onnx_info["verification"]["onnx_size_mb"]
        rows.append(
            {
                "level": "2B",
                "model": model_name,
                "dev_macro_f1": dm.get("macro_f1", np.nan),
                "macro_f1": tm["macro_f1"],
                "micro_f1": tm["micro_f1"],
                "weighted_f1": tm["weighted_f1"],
                "example_f1": tm["example_f1"],
                "jaccard_samples": tm["jaccard_samples"],
                "subset_accuracy": tm["subset_accuracy"],
                "hamming_loss": tm["hamming_loss"],
                "macro_map": tm.get("macro_map", np.nan),
                "lrap": tm.get("lrap", np.nan),
                "latency_batch_ms": lat.get("batch_ms_per_item", np.nan),
                "latency_single_ms": lat.get("single_ms_per_item", np.nan),
                "artifact_mb": artifact_mb,
                "best_epoch": e["best_epoch"],
                "fallback_rows": tm.get("fallback_rows", np.nan),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(
        eu.TABLES_DIR / "stage_04b_transformer_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (eu.TABLES_DIR / "stage_04b_transformer_summary.md").write_text(
        "# Stage 4B — fine-tuned transformer (gold_test)\n\n"
        + eu.markdown_table(summary)
        + "\n",
        encoding="utf-8",
    )

    contrast_rows = []
    for metric in eu.METRIC_ORDER:
        a = entries["Text-only"]["test_metrics"].get(metric, np.nan)
        b = entries["Text+Meta"]["test_metrics"].get(metric, np.nan)
        contrast_rows.append(
            {"metric": metric, "Text-only": a, "Text+Meta": b, "Delta Meta-Text": b - a}
        )
    pd.DataFrame(contrast_rows).to_csv(
        eu.TABLES_DIR / "stage_04b_text_only_vs_meta.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 100)
    print("УРОВЕНЬ 2Б — ИТОГИ (gold_test)")
    print("=" * 100)
    print(eu.markdown_table(summary))
    print("\nONNX verification:")
    print(json.dumps(onnx_info["verification"], ensure_ascii=False, indent=2))
    print("\nONNX latency:")
    print(json.dumps(onnx_info["latency"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
