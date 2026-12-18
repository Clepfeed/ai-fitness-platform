#!/usr/bin/env python
"""Bootstrap 95% CI для Macro/Micro-F1 и p50/p95/p99 latency.

Что делает скрипт
------------------
1. Находит все сохранённые предсказания моделей на ``gold_test``:
   - ``research/artifacts/predictions/*/predictions.csv``;
   - ``research/artifacts/stage4_neural_outputs/runs/*/predictions.csv``.
2. Для каждой модели считает Bootstrap 95% доверительные интервалы
   для Macro-F1 и Micro-F1 (``n_resamples=1000``, ``RANDOM_SEED=42``).
   Ресемплинг общий (paired): все модели оцениваются на одних и тех же
   индексах строк, поэтому интервалы сопоставимы.
3. На локальном CPU замеряет поодиночный инференс (batch=1, 300 прогонов
   после 20 прогревочных) для доступной ONNX-модели и TF-IDF baseline
   и считает p50/p95/p99 latency (мс/упражнение).

Артефакты
---------
- ``research/artifacts/tables/stage_04_ci_latency.csv``
- ``research/artifacts/tables/stage_04_ci_latency.md``
- ``research/artifacts/tables/stage_04_ci_latency.json``

Запуск
------
    python research/scripts/compute_ci_and_latency.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_utils as eu  # noqa: E402

RANDOM_SEED = 42
N_RESAMPLES = 1000
CI_LEVEL = 95.0
N_LATENCY_ITEMS = 300
N_WARMUP = 20
N_THREADS = 8

LABELS = list(eu.LABEL_COLS)
N_LABELS = len(LABELS)

PREDICTIONS_DIR = RESEARCH_DIR / "artifacts" / "predictions"
COLAB_RUNS_DIR = RESEARCH_DIR / "artifacts" / "stage4_neural_outputs" / "runs"
TABLES_DIR = RESEARCH_DIR / "artifacts" / "tables"
MODELS_DIR = RESEARCH_DIR / "artifacts" / "models"
ONNX_DIR = MODELS_DIR / "movement_classifier_onnx"
TFIDF_PATH = MODELS_DIR / "baseline_tfidf.joblib"
EMBEDDINGS_HEAD_PATH = MODELS_DIR / "embeddings_head.joblib"

LOCAL_DISPLAY = {
    "1_tf-idf_logreg_enriched_text-only": "TF-IDF + LogReg | Enriched (Text-only)",
    "1_tf-idf_logreg_raw_text-only": "TF-IDF + LogReg | Raw (Text-only)",
    "1_tf-idf_logreg_enriched_text_meta": "TF-IDF + LogReg | Enriched (Text+Meta)",
    "1_tf-idf_logreg_raw_text_meta": "TF-IDF + LogReg | Raw (Text+Meta)",
    "1_tf-idf_lightgbm_enriched_text_meta": "TF-IDF + LightGBM | Enriched (Text+Meta)",
    "1_tf-idf_classifierchain_enriched_text_meta": "TF-IDF + ClassifierChain | Enriched (Text+Meta)",
    "2_bert-small_enriched_text-only": "BERT-small | Enriched (Text-only)",
    "2_bert-small_enriched_text_meta": "BERT-small | Enriched (Text+Meta)",
    "2_frozen_bge-small-en-v1.5_logreg_enriched_text-only": "Frozen bge-small-en-v1.5 + LogReg | Enriched (Text-only)",
    "2_frozen_bge-small-en-v1.5_logreg_enriched_text_meta": "Frozen bge-small-en-v1.5 + LogReg | Enriched (Text+Meta)",
    "2_frozen_bge-small-en-v1.5_mlp_enriched_text-only": "Frozen bge-small-en-v1.5 + MLP | Enriched (Text-only)",
    "2_frozen_bge-small-en-v1.5_mlp_enriched_text_meta": "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)",
    "3_deepseek_zero-shot": "DeepSeek Zero-shot (LLM)",
    "3_deepseek_few-shot": "DeepSeek Few-shot (LLM)",
}


# ---------------------------------------------------------------------------
# Предсказания и метрики
# ---------------------------------------------------------------------------


def parse_label_string(value: Any) -> set[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return set()
    return {part.strip() for part in text.replace(",", ";").split(";") if part.strip()}


def labels_to_matrix(values: Iterable[Any]) -> np.ndarray:
    rows = []
    for value in values:
        present = parse_label_string(value)
        rows.append([1 if label in present else 0 for label in LABELS])
    return np.asarray(rows, dtype=bool)


def compute_macro_micro(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (macro_f1, micro_f1) по батчу матриц (B, n, 14)."""
    # einsum по bool накапливает в bool (насыщение True), поэтому приводим к int.
    t = y_true.astype(np.int64)
    p = y_pred.astype(np.int64)
    tp = np.einsum("bnk,bnk->bk", t, p).astype(np.float64)
    fp = np.einsum("bnk,bnk->bk", 1 - t, p).astype(np.float64)
    fn = np.einsum("bnk,bnk->bk", t, 1 - p).astype(np.float64)
    denom = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    macro = f1.mean(axis=1)
    tp_sum = tp.sum(axis=1)
    fp_sum = fp.sum(axis=1)
    fn_sum = fn.sum(axis=1)
    micro_denom = 2.0 * tp_sum + fp_sum + fn_sum
    micro = np.divide(2.0 * tp_sum, micro_denom, out=np.zeros_like(tp_sum), where=micro_denom > 0)
    return macro, micro


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    index_matrix: np.ndarray,
) -> dict[str, float]:
    t = y_true[index_matrix]
    p = y_pred[index_matrix]
    macro, micro = compute_macro_micro(t, p)
    alpha = (100.0 - CI_LEVEL) / 2.0
    point_macro, point_micro = compute_macro_micro(y_true[None], y_pred[None])
    return {
        "macro_f1": float(point_macro[0]),
        "micro_f1": float(point_micro[0]),
        "macro_f1_lo": float(np.percentile(macro, alpha)),
        "macro_f1_hi": float(np.percentile(macro, 100.0 - alpha)),
        "micro_f1_lo": float(np.percentile(micro, alpha)),
        "micro_f1_hi": float(np.percentile(micro, 100.0 - alpha)),
        "macro_f1_boot_mean": float(macro.mean()),
        "micro_f1_boot_mean": float(micro.mean()),
    }


def discover_prediction_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for path in sorted(PREDICTIONS_DIR.glob("*/predictions.csv")):
        stem = path.parent.name
        runs.append(
            {
                "run_id": stem,
                "model": LOCAL_DISPLAY.get(stem, stem),
                "source": "local",
                "path": path,
            }
        )
    for path in sorted(COLAB_RUNS_DIR.glob("*/predictions.csv")):
        stem = path.parent.name
        label = stem
        result_path = path.parent / "result.json"
        if result_path.exists():
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                label = str(payload.get("model") or stem)
            except json.JSONDecodeError:
                pass
        runs.append(
            {
                "run_id": stem,
                "model": f"Colab T4: {label}",
                "source": "colab",
                "path": path,
            }
        )
    return runs


def build_ci_table(df_test: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    row_order = df_test["row_idx"].to_numpy()
    y_true = df_test[LABELS].to_numpy(dtype=int).astype(bool)

    rng = np.random.default_rng(RANDOM_SEED)
    index_matrix = rng.integers(0, len(row_order), size=(N_RESAMPLES, len(row_order)))

    rows: list[dict[str, Any]] = []
    used: list[dict[str, Any]] = []
    for run in discover_prediction_runs():
        pred = pd.read_csv(run["path"])
        if "true_labels" not in pred.columns or "pred_labels" not in pred.columns:
            print(f"[skip] {run['run_id']}: нет true_labels/pred_labels")
            continue
        if "row_idx" not in pred.columns:
            print(f"[skip] {run['run_id']}: нет row_idx")
            continue
        pred = pred.set_index("row_idx").reindex(row_order)
        if pred["true_labels"].isna().all():
            print(f"[skip] {run['run_id']}: row_idx не совпал с gold_test")
            continue

        y_pred = labels_to_matrix(pred["pred_labels"].tolist())
        y_true_run = labels_to_matrix(pred["true_labels"].tolist())
        if not np.array_equal(y_true_run, y_true):
            # Доверяем сохранённым true_labels: так CI считается ровно по тем
            # меткам, на которых модель оценивалась.
            print(f"[warn] {run['run_id']}: true_labels отличаются от gold_test CSV")
        stats = bootstrap_ci(y_true_run, y_pred, index_matrix)
        rows.append(
            {
                "run_id": run["run_id"],
                "model": run["model"],
                "source": run["source"],
                "n": int(len(y_true_run)),
                **stats,
            }
        )
        used.append(
            {
                "run_id": run["run_id"],
                "model": run["model"],
                "path": str(run["path"].relative_to(RESEARCH_DIR)),
            }
        )

    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    meta = {
        "random_seed": RANDOM_SEED,
        "n_resamples": N_RESAMPLES,
        "ci_level": CI_LEVEL,
        "n_rows": int(len(row_order)),
        "bootstrap": "paired percentile bootstrap по строкам gold_test",
        "models": used,
    }
    return table, meta


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------


def latency_stats(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def measure_onnx_latency(test: pd.DataFrame) -> dict[str, Any] | None:
    if not ONNX_DIR.joinpath("model.onnx").exists():
        print("[latency] ONNX-модель не найдена")
        return None

    import onnxruntime as ort
    from transformers import AutoTokenizer

    thresholds_payload = json.loads(ONNX_DIR.joinpath("thresholds.json").read_text(encoding="utf-8"))
    meta_path = ONNX_DIR / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    input_mode = thresholds_payload.get("input_mode", meta.get("input_mode", "Text+Meta"))
    max_length = int(thresholds_payload.get("max_length", meta.get("max_length", 96)))
    include_meta = str(input_mode) == "Text+Meta"

    tokenizer = AutoTokenizer.from_pretrained(ONNX_DIR)
    session = ort.InferenceSession(
        str(ONNX_DIR / "model.onnx"),
        providers=["CPUExecutionProvider"],
        sess_options=_ort_session_options(),
    )
    input_names = {inp.name for inp in session.get_inputs()}
    texts = eu.build_texts(test, desc_mode="enriched", include_meta=include_meta)

    def predict_one(text: str) -> None:
        enc = tokenizer(
            [text],
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="np",
        )
        feeds = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        feeds = {key: value for key, value in feeds.items() if key in input_names}
        session.run(["logits"], feeds)

    for text in texts[:N_WARMUP]:
        predict_one(text)

    samples: list[float] = []
    for text in texts[:N_LATENCY_ITEMS]:
        start = time.perf_counter()
        predict_one(text)
        samples.append((time.perf_counter() - start) * 1000.0)

    stats = latency_stats(samples)
    stats.update(
        {
            "model": meta.get("model_label", "ONNX"),
            "runtime": f"onnxruntime {ort.__version__} / CPUExecutionProvider",
            "batch_size": 1,
            "warmup": N_WARMUP,
            "includes_tokenization": True,
            "threads": N_THREADS,
            "onnx_size_mb": float(ONNX_DIR.joinpath("model.onnx").stat().st_size / 1e6),
        }
    )
    return stats


def _ort_session_options() -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = N_THREADS
    options.inter_op_num_threads = N_THREADS
    return options


def measure_tfidf_latency(test: pd.DataFrame) -> dict[str, Any] | None:
    if not TFIDF_PATH.exists():
        print("[latency] TF-IDF артефакт не найден")
        return None

    import joblib

    pipeline = joblib.load(TFIDF_PATH)
    frames = [test.iloc[[i]] for i in range(len(test))]

    def predict_one(frame: pd.DataFrame) -> None:
        pipeline.predict_proba(frame)

    for frame in frames[:N_WARMUP]:
        predict_one(frame)

    samples: list[float] = []
    for frame in frames[:N_LATENCY_ITEMS]:
        start = time.perf_counter()
        predict_one(frame)
        samples.append((time.perf_counter() - start) * 1000.0)

    stats = latency_stats(samples)
    stats.update(
        {
            "model": "TF-IDF + LogReg | Enriched (Text-only)",
            "runtime": "scikit-learn Pipeline (predict_proba)",
            "batch_size": 1,
            "warmup": N_WARMUP,
            "includes_tokenization": True,
            "threads": N_THREADS,
            "artifact_mb": float(TFIDF_PATH.stat().st_size / 1e6),
        }
    )
    return stats


def measure_bge_mlp_latency(test: pd.DataFrame) -> dict[str, Any] | None:
    """Latency Frozen bge-small + MLP (Text+Meta), включая encode + head."""
    if not EMBEDDINGS_HEAD_PATH.exists():
        print("[latency] embeddings_head.joblib не найден")
        return None

    import joblib

    model = joblib.load(EMBEDDINGS_HEAD_PATH)
    frames = [test.iloc[[i]] for i in range(len(test))]

    def predict_one(frame: pd.DataFrame) -> None:
        model.predict_proba(frame)

    # Первый вызов включает ленивую загрузку sentence-transformers encoder.
    encoder_start = time.perf_counter()
    predict_one(frames[0])
    encoder_load_s = time.perf_counter() - encoder_start
    for frame in frames[1:N_WARMUP]:
        predict_one(frame)

    samples: list[float] = []
    for frame in frames[:N_LATENCY_ITEMS]:
        start = time.perf_counter()
        predict_one(frame)
        samples.append((time.perf_counter() - start) * 1000.0)

    stats = latency_stats(samples)
    stats.update(
        {
            "model": "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)",
            "runtime": "sentence-transformers encode + sklearn MLP predict_proba",
            "batch_size": 1,
            "warmup": N_WARMUP,
            "includes_tokenization": True,
            "threads": N_THREADS,
            "artifact_mb": float(EMBEDDINGS_HEAD_PATH.stat().st_size / 1e6),
            "encoder_cold_start_s": float(encoder_load_s),
        }
    )
    return stats


# ---------------------------------------------------------------------------
# Вывод
# ---------------------------------------------------------------------------


def fmt_ci(row: pd.Series, metric: str) -> str:
    return (
        f"{row[f'{metric}_f1']:.4f} "
        f"[{row[f'{metric}_f1_lo']:.4f}; {row[f'{metric}_f1_hi']:.4f}]"
    )


def build_markdown(table: pd.DataFrame, latency: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# Bootstrap 95% CI и latency (gold_test)",
        "",
        f"- `RANDOM_SEED = {meta['random_seed']}`, `n_resamples = {meta['n_resamples']}`, "
        f"уровень доверия {meta['ci_level']:.0f}%.",
        f"- Выборка: `gold_test` (N={meta['n_rows']}); ресемплинг парный по строкам.",
        "- CI: percentile bootstrap; точка — значение на полной выборке.",
        "",
        "## Macro-F1 / Micro-F1, 95% CI",
        "",
        "| Модель | N | Macro-F1 [95% CI] | Micro-F1 [95% CI] |",
        "|---|---:|---|---|",
    ]
    for _, row in table.iterrows():
        model_name = str(row["model"]).replace("|", "\\|")
        lines.append(
            f"| {model_name} | {int(row['n'])} | {fmt_ci(row, 'macro')} | {fmt_ci(row, 'micro')} |"
        )

    lines += [
        "",
        "## Latency, batch=1 (CPU)",
        "",
        "| Модель | N прогонов | warmup | p50, мс | p95, мс | p99, мс | mean, мс |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in latency:
        model_name = str(item["model"]).replace("|", "\\|")
        lines.append(
            f"| {model_name} | {item['n']} | {item['warmup']} | "
            f"{item['p50_ms']:.3f} | {item['p95_ms']:.3f} | {item['p99_ms']:.3f} | "
            f"{item['mean_ms']:.3f} |"
        )

    lines += [
        "",
        "> Latency включает построение текста, токенизацию и прямой проход модели "
        "(для ONNX — `CPUExecutionProvider`; для TF-IDF — `predict_proba` пайплайна).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = eu.load_dataset()
    test = df[df["split"] == eu.SPLIT_TEST].copy()
    if len(test) != 300:
        print(f"[warn] gold_test: ожидалось 300 строк, найдено {len(test)}")

    table, meta = build_ci_table(test)
    if table.empty:
        raise SystemExit("Не найдено ни одного сохранённого predictions.csv")

    print("[latency] ONNX ...")
    onnx_latency = measure_onnx_latency(test)
    print("[latency] TF-IDF ...")
    tfidf_latency = measure_tfidf_latency(test)
    print("[latency] bge-small + MLP ...")
    bge_latency = measure_bge_mlp_latency(test)
    latency_items = [
        item for item in (tfidf_latency, bge_latency, onnx_latency) if item is not None
    ]

    csv_path = TABLES_DIR / "stage_04_ci_latency.csv"
    md_path = TABLES_DIR / "stage_04_ci_latency.md"
    json_path = TABLES_DIR / "stage_04_ci_latency.json"

    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    md_path.write_text(build_markdown(table, latency_items, meta), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {"meta": meta, "ci": table.to_dict(orient="records"), "latency": latency_items},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[ok] {csv_path}")
    print(f"[ok] {md_path}")
    print(f"[ok] {json_path}")


if __name__ == "__main__":
    main()
