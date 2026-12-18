"""Этап 4, финальная сборка: анализ ошибок, графики и итоговый отчёт.

Читает артефакты трёх частей этапа:
* Уровень 1 / 2А — `artifacts/tables/stage_04_summary.csv`;
* Уровень 2Б — `artifacts/models/transformer_results.json` (+ ONNX);
* Уровень 3 — `artifacts/models/llm_benchmark_results.json`.

Создаёт:
* `artifacts/tables/best_model_per_class.md` — per-class F1 лучшей ONNX-модели;
* `artifacts/tables/stage_04_error_cases_best_onnx.csv` — 12 показательных ошибок;
* `artifacts/figures/model_comparison_f1.png`;
* `artifacts/figures/ablation_raw_vs_enriched.png`;
* `artifacts/figures/best_model_per_class_f1.png`;
* `reports/stage_04_final_comparison.md`;
* обновляет Блок 4 в `EXPERIMENT_LOG.md` и чек-листы в `THESIS_NOTES.md`.

Запуск:
    python research/scripts/generate_stage4_report.py
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_utils as eu  # noqa: E402

FIGURES_DIR = eu.RESEARCH_DIR / "artifacts" / "figures"
SUMMARY_CSV = eu.TABLES_DIR / "stage_04_summary.csv"
ABLATION_CSV = eu.TABLES_DIR / "stage_04_ablation.csv"
ABLATION_CONTRASTS_CSV = eu.TABLES_DIR / "stage_04_ablation_contrasts.csv"
SLICES_L1_L2A_CSV = eu.TABLES_DIR / "stage_04_slices.csv"
TRANSFORMER_RESULTS = eu.MODELS_DIR / "transformer_results.json"
LLM_RESULTS = eu.MODELS_DIR / "llm_benchmark_results.json"
ONNX_META_PATH = eu.MODELS_DIR / "movement_classifier_onnx" / "model_meta.json"
COLAB_SUMMARY = eu.TABLES_DIR / "stage_04d_colab_summary.csv"
CI_LATENCY_JSON = eu.TABLES_DIR / "stage_04_ci_latency.json"

L2B_TEXT_ONLY_RUN = eu.PREDICTIONS_DIR / eu.slugify(
    "Уровень 2Б — BERT-small | Enriched (Text-only)"
)
L2B_TEXT_META_RUN = eu.PREDICTIONS_DIR / eu.slugify(
    "Уровень 2Б — BERT-small | Enriched (Text+Meta)"
)
L2B_LABEL = "BERT-small"
LLM_ZERO_RUN = eu.PREDICTIONS_DIR / eu.slugify("Уровень 3 — DeepSeek Zero-shot")
LLM_FEW_RUN = eu.PREDICTIONS_DIR / eu.slugify("Уровень 3 — DeepSeek Few-shot")

LEVEL_ORDER = {"1": 1, "2A": 2, "2B": 3, "2B-colab": 3.5, "3": 4}

FINAL_COLUMNS = [
    "level",
    "model",
    "dev_macro_f1",
    "macro_f1",
    "micro_f1",
    "weighted_f1",
    "example_f1",
    "jaccard_samples",
    "subset_accuracy",
    "hamming_loss",
    "macro_map",
    "lrap",
    "latency_batch_ms",
    "latency_single_ms",
    "artifact_mb",
    "fallback_rows",
    "local",
]

DISPLAY_COLUMNS = [
    "level",
    "model",
    "dev_macro_f1",
    "macro_f1",
    "micro_f1",
    "weighted_f1",
    "example_f1",
    "jaccard_samples",
    "subset_accuracy",
    "hamming_loss",
    "macro_map",
    "lrap",
    "latency_batch_ms",
    "latency_single_ms",
    "artifact_mb",
]

DISPLAY_RENAME = {
    "level": "Уровень",
    "model": "Модель",
    "dev_macro_f1": "dev Macro-F1",
    "macro_f1": "test Macro-F1",
    "micro_f1": "Micro-F1",
    "weighted_f1": "Weighted-F1",
    "example_f1": "Example-F1",
    "jaccard_samples": "Jaccard",
    "subset_accuracy": "Subset Acc",
    "hamming_loss": "Hamming",
    "macro_map": "mAP",
    "lrap": "LRAP",
    "latency_batch_ms": "Latency batch, мс",
    "latency_single_ms": "Latency single, мс",
    "artifact_mb": "Артефакт, МБ",
}


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_summary() -> pd.DataFrame:
    base = pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig")
    for col in FINAL_COLUMNS:
        if col not in base.columns:
            base[col] = np.nan
    base["local"] = True
    base = base[FINAL_COLUMNS].copy()
    return base


def transformer_rows(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    model_label = payload.get("model_label", "BERT-small")
    for short_name, mode in payload["modes"].items():
        tm = mode["test_metrics"]
        dm = mode["dev_metrics"]
        lat = mode.get("latency", {})
        artifact_mb = mode.get("artifact_mb", np.nan)
        input_mode = mode.get("input_mode", "")
        if input_mode == "Text+Meta":
            model = f"{model_label} | Enriched (Text+Meta) → ONNX"
            # Для задеплоенного ONNX-артефакта показываем именно ONNX latency/размер.
            if "onnx" in payload:
                lat = payload["onnx"].get("latency", lat)
                artifact_mb = payload["onnx"].get("verification", {}).get(
                    "onnx_size_mb", artifact_mb
                )
        elif input_mode == "Text-only":
            model = f"{model_label} | Enriched (Text-only)"
        else:
            model = f"{model_label} | {short_name}"
        rows.append(
            {
                "level": "2B",
                "model": model,
                "dev_macro_f1": dm.get("macro_f1", np.nan),
                "macro_f1": tm.get("macro_f1", np.nan),
                "micro_f1": tm.get("micro_f1", np.nan),
                "weighted_f1": tm.get("weighted_f1", np.nan),
                "example_f1": tm.get("example_f1", np.nan),
                "jaccard_samples": tm.get("jaccard_samples", np.nan),
                "subset_accuracy": tm.get("subset_accuracy", np.nan),
                "hamming_loss": tm.get("hamming_loss", np.nan),
                "macro_map": tm.get("macro_map", np.nan),
                "lrap": tm.get("lrap", np.nan),
                "latency_batch_ms": lat.get("batch_ms_per_item", np.nan),
                "latency_single_ms": lat.get("single_ms_per_item", np.nan),
                "artifact_mb": artifact_mb,
                "fallback_rows": tm.get("fallback_rows", np.nan),
                "local": True,
            }
        )
    return rows


def llm_rows(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for mode_name, result in payload["results"].items():
        tm = result["metrics"]
        rows.append(
            {
                "level": "3",
                "model": f"DeepSeek {mode_name} (LLM)",
                "dev_macro_f1": np.nan,
                "macro_f1": tm.get("macro_f1", np.nan),
                "micro_f1": tm.get("micro_f1", np.nan),
                "weighted_f1": tm.get("weighted_f1", np.nan),
                "example_f1": tm.get("example_f1", np.nan),
                "jaccard_samples": tm.get("jaccard_samples", np.nan),
                "subset_accuracy": tm.get("subset_accuracy", np.nan),
                "hamming_loss": tm.get("hamming_loss", np.nan),
                "macro_map": np.nan,
                "lrap": np.nan,
                "latency_batch_ms": np.nan,
                "latency_single_ms": np.nan,
                "artifact_mb": np.nan,
                "fallback_rows": tm.get("fallback_rows", np.nan),
                "local": False,
            }
        )
    return rows


def colab_rows() -> List[Dict[str, Any]]:
    if not COLAB_SUMMARY.exists():
        return []
    df = pd.read_csv(COLAB_SUMMARY, encoding="utf-8-sig")
    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        model = str(row.get("model", row.get("run", "")))
        rows.append(
            {
                "level": "2B-colab",
                "model": f"Colab T4: {model}",
                "dev_macro_f1": row.get("dev_macro_f1", np.nan),
                "macro_f1": row.get("macro_f1", np.nan),
                "micro_f1": row.get("micro_f1", np.nan),
                "weighted_f1": row.get("weighted_f1", np.nan),
                "example_f1": row.get("example_f1", np.nan),
                "jaccard_samples": row.get("jaccard_samples", np.nan),
                "subset_accuracy": row.get("subset_accuracy", np.nan),
                "hamming_loss": row.get("hamming_loss", np.nan),
                "macro_map": row.get("macro_map", np.nan),
                "lrap": row.get("lrap", np.nan),
                "latency_batch_ms": row.get("onnx_batch_ms", np.nan),
                "latency_single_ms": row.get("onnx_single_ms", np.nan),
                "artifact_mb": row.get("artifact_mb", np.nan),
                "fallback_rows": np.nan,
                "local": True,
            }
        )
    return rows


def build_final_summary() -> pd.DataFrame:
    frames = [load_summary()]
    frames += [pd.DataFrame(transformer_rows(load_json(TRANSFORMER_RESULTS)))]
    frames += [pd.DataFrame(llm_rows(load_json(LLM_RESULTS)))]
    extra_colab = colab_rows()
    if extra_colab:
        frames += [pd.DataFrame(extra_colab)]
    df = pd.concat(frames, ignore_index=True)
    df["_order"] = df["level"].map(LEVEL_ORDER).fillna(99)
    df = df.sort_values(
        ["_order", "dev_macro_f1", "macro_f1"],
        ascending=[True, False, False],
        na_position="last",
    )
    return df.drop(columns=["_order"]).reset_index(drop=True)


def summary_markdown(df: pd.DataFrame) -> str:
    table = df[DISPLAY_COLUMNS].copy()
    table = table.rename(columns=DISPLAY_RENAME)
    return eu.markdown_table(table)


def load_slices(path: Path, model_label: str) -> pd.DataFrame:
    s = pd.read_csv(path, encoding="utf-8-sig")
    s.insert(0, "model", model_label)
    return s


def build_slices() -> pd.DataFrame:
    frames = []
    if SLICES_L1_L2A_CSV.exists():
        base = pd.read_csv(SLICES_L1_L2A_CSV, encoding="utf-8-sig")
        frames.append(base)
    for run_dir, label in (
        (L2B_TEXT_META_RUN, f"L2B: {L2B_LABEL} ONNX (Text+Meta)"),
        (LLM_ZERO_RUN, "L3: DeepSeek Zero-shot"),
        (LLM_FEW_RUN, "L3: DeepSeek Few-shot"),
    ):
        p = run_dir / "slices.csv"
        if p.exists():
            frames.append(load_slices(p, label))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def llm_per_class_table() -> pd.DataFrame:
    zero_path = LLM_ZERO_RUN / "per_class.csv"
    few_path = LLM_FEW_RUN / "per_class.csv"
    if not zero_path.exists() or not few_path.exists():
        return pd.DataFrame()
    z = pd.read_csv(zero_path, encoding="utf-8-sig")
    f = pd.read_csv(few_path, encoding="utf-8-sig")
    out = z[["label", "precision", "recall", "f1", "support"]].rename(
        columns={"precision": "zero_precision", "recall": "zero_recall", "f1": "zero_f1"}
    )
    out["few_f1"] = f["f1"]
    out["delta_f1"] = out["few_f1"] - out["zero_f1"]
    return out.sort_values("zero_f1", ascending=True).reset_index(drop=True)


def load_per_class(run_dir: Path) -> pd.DataFrame:
    per_class = pd.read_csv(run_dir / "per_class.csv", encoding="utf-8-sig")
    macro = {
        "label": "macro avg",
        "precision": float(per_class["precision"].mean()),
        "recall": float(per_class["recall"].mean()),
        "f1": float(per_class["f1"].mean()),
        "support": int(per_class["support"].sum()),
        "predicted": int(per_class["predicted"].sum()),
        "ap": float(per_class["ap"].mean(skipna=True)),
        "threshold": np.nan,
    }
    return pd.concat([per_class, pd.DataFrame([macro])], ignore_index=True)


# ---------------------------------------------------------------------------
# Анализ ошибок
# ---------------------------------------------------------------------------

PUSH_PULL = {"horizontal_push", "vertical_push", "horizontal_pull", "vertical_pull"}
RARE = {"vertical_pull", "carry_locomotion", "horizontal_pull", "rotation_spiral"}


def parse_labels(value: Any) -> List[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def infer_cause(
    true_labels: Sequence[str],
    pred_labels: Sequence[str],
    probs: Mapping[str, float],
    thresholds: Mapping[str, float],
    has_desc: bool,
) -> str:
    true_set = set(true_labels)
    pred_set = set(pred_labels)
    fn = true_set - pred_set
    fp = pred_set - true_set
    reasons: List[str] = []

    if not has_desc:
        reasons.append("нет исходного Desc: решение только по Title и метаданным")
    if len(true_set) >= 3:
        reasons.append("сложный multi-label случай (3+ паттерна)")

    if "core_anti_movement" in fn and ({"core_flexion_ext", "rotation_spiral"} & fp):
        reasons.append("статическая стабилизация кора принята за динамическое движение")
    if "core_flexion_ext" in fn and "core_anti_movement" in fp:
        reasons.append("динамическое сгибание корпуса принято за изометрию")
    if "rotation_spiral" in fn and "rotation_spiral" not in pred_set:
        reasons.append("пропущена ротационная компонента (поворот описан неявно)")
    if "hip_dominant" in fn and "knee_dominant" in fp:
        reasons.append("смешение hinge и squat: hip_dominant принят за knee_dominant")
    if "knee_dominant" in fn and "hip_dominant" in fp:
        reasons.append("смешение squat и hinge: knee_dominant принят за hip_dominant")
    if "lunge_unilateral" in fn:
        reasons.append("пропущена односторонняя работа ног")
    if "local_isolation" in fn and (fp & PUSH_PULL):
        reasons.append("односуставная изоляция спутана с многосуставным push/pull")
    if "local_isolation" in fp and (true_set & PUSH_PULL):
        reasons.append("изоляция ошибочно добавлена к многосуставному движению")
    if "mobility_stretch" in fn and pred_set:
        reasons.append("растяжка/мобильность спутана с силовым паттерном")
    if "mobility_stretch" in fp:
        reasons.append("силовое/динамическое движение принято за растяжку")
    if "explosive_plyometric" in fp:
        reasons.append("ложная плиометрика: модель переоценила взрывной темп")
    if "explosive_plyometric" in fn:
        reasons.append("пропущена взрывная/баллистическая фаза")
    if "carry_locomotion" in fn:
        reasons.append("редкий класс carry_locomotion: мало положительных примеров")
    if "carry_locomotion" in fp:
        reasons.append("ложный carry_locomotion: любое перемещение принято за локомоцию")
    if "vertical_pull" in fn:
        reasons.append("редкий класс vertical_pull: слабое покрытие в train")
    if "vertical_pull" in fp:
        reasons.append("ложная вертикальная тяга")
    if "horizontal_push" in fn and "vertical_push" in fp:
        reasons.append("смешение горизонтального и вертикального жима")
    if "vertical_push" in fn and "horizontal_push" in fp:
        reasons.append("смешение вертикального и горизонтального жима")
    if "horizontal_pull" in fn and "vertical_pull" in fp:
        reasons.append("смешение горизонтальной и вертикальной тяги")

    for label in sorted(fn):
        p = float(probs.get(label, np.nan))
        t = float(thresholds.get(label, np.nan))
        if np.isfinite(p) and np.isfinite(t) and 0 <= t - p <= 0.15:
            reasons.append(f"{label}: вероятность {p:.2f} чуть ниже порога {t:.2f}")
            break
    for label in sorted(fp):
        p = float(probs.get(label, np.nan))
        t = float(thresholds.get(label, np.nan))
        if np.isfinite(p) and np.isfinite(t) and 0 <= p - t <= 0.15:
            reasons.append(f"{label}: вероятность {p:.2f} чуть выше порога {t:.2f}")
            break

    if not reasons:
        reasons.append("пограничный случай таксономии: неоднозначный паттерн движения")
    # Оставляем не более трёх наиболее информативных причин.
    unique = list(dict.fromkeys(reasons))
    return "; ".join(unique[:3])


def build_error_cases(preds: pd.DataFrame, thresholds: Mapping[str, float], n: int = 12) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for _, row in preds.iterrows():
        true_labels = parse_labels(row.get("true_labels"))
        pred_labels = parse_labels(row.get("pred_labels"))
        true_set, pred_set = set(true_labels), set(pred_labels)
        if true_set == pred_set:
            continue
        fn = true_set - pred_set
        fp = pred_set - true_set
        probs = {
            label: float(row.get(f"prob_{label}", np.nan)) for label in eu.LABEL_COLS
        }
        has_desc = bool(row.get("has_desc", False))
        score = 2.0 * (len(fn) + len(fp))
        score += 3.0 if (fn & RARE) else 0.0
        score += 2.0 if not has_desc else 0.0
        score += 1.5 if len(true_set) >= 3 else 0.0
        score += 2.0 if any(
            np.isfinite(probs.get(label, np.nan)) and probs.get(label, 0) >= 0.8 for label in fp
        ) else 0.0
        score += 1.5 if any(
            np.isfinite(probs.get(label, np.nan))
            and np.isfinite(thresholds.get(label, np.nan))
            and 0 <= thresholds.get(label, 0) - probs.get(label, 0) <= 0.15
            for label in fn
        ) else 0.0
        cause = infer_cause(true_labels, pred_labels, probs, thresholds, has_desc)
        rows.append(
            {
                "row_idx": int(row["row_idx"]),
                "Title": str(row["Title"]),
                "has_desc": has_desc,
                "True Labels": ", ".join(true_labels),
                "Pred Labels": ", ".join(pred_labels),
                "Возможная причина": cause,
                "_score": score,
                "_n_errors": len(fn) + len(fp),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["row_idx", "Title", "has_desc", "True Labels", "Pred Labels", "Возможная причина"]
        )
    df = pd.DataFrame(rows).sort_values(
        ["_score", "_n_errors", "row_idx"], ascending=[False, False, True]
    )

    # Показываем и кейсы с исходным Desc, и кейсы без него: иначе top-12
    # полностью заполняется самыми сложными строками has_desc=False.
    per_group = max(1, n // 2)
    selected_frames = []
    for flag in (True, False):
        pool = df[df["has_desc"] == flag].head(per_group)
        selected_frames.append(pool)
    selected = pd.concat(selected_frames, ignore_index=True).drop_duplicates("row_idx")
    if len(selected) < n:
        rest = df[~df["row_idx"].isin(selected["row_idx"])]
        selected = pd.concat([selected, rest.head(n - len(selected))], ignore_index=True)
    selected = selected.sort_values(
        ["_score", "_n_errors", "row_idx"], ascending=[False, False, True]
    ).head(n)
    return selected.drop(columns=["_score", "_n_errors"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------


def compact_model_label(row: pd.Series) -> str:
    name = str(row["model"])
    name = name.replace("TF-IDF + ", "")
    name = name.replace("Frozen bge-small-en-v1.5 + ", "bge-small + ")
    name = name.replace(" | ", " · ")
    name = name.replace("Enriched (Text-only)", "Enriched T-only")
    name = name.replace("Enriched (Text+Meta)", "Enriched T+Meta")
    name = name.replace("DeepSeek ", "DeepSeek ")
    return f"L{row['level']} · {name}"


def plot_model_comparison(summary: pd.DataFrame) -> Path:
    df = summary[summary["macro_f1"].notna()].copy()
    df["label"] = df.apply(compact_model_label, axis=1)
    df = df.sort_values(["macro_f1", "micro_f1"], ascending=[True, True])
    y = np.arange(len(df))
    height = max(6.5, 0.48 * len(df) + 2.0)
    fig, ax = plt.subplots(figsize=(15, height))
    bars1 = ax.barh(y - 0.20, df["macro_f1"], height=0.38, label="Macro-F1", color="#2E86AB")
    bars2 = ax.barh(y + 0.20, df["micro_f1"], height=0.38, label="Micro-F1", color="#A23B72")
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=8.5)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("F1 на gold_test")
    ax.set_title("Сравнение всех моделей Этапа 4 на gold_test: Macro-F1 и Micro-F1", fontsize=14, pad=12)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True)
    for bars in (bars1, bars2):
        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + 0.006,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.3f}",
                va="center",
                fontsize=7.2,
            )
    # Подсветка лучшей локальной ONNX-модели.
    for i, (_, row) in enumerate(df.iterrows()):
        if row["level"] == "2B" and "ONNX" in str(row["model"]):
            ax.axhspan(i - 0.45, i + 0.45, color="#FFD166", alpha=0.18, zorder=0)
    fig.tight_layout()
    path = FIGURES_DIR / "model_comparison_f1.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_ablation(summary: pd.DataFrame, transformer: Mapping[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))

    # --- панель A: TF-IDF Raw/Enriched x Text-only/Text+Meta ----------------
    ax = axes[0]
    ablation = pd.read_csv(ABLATION_CSV, encoding="utf-8-sig")
    order = [
        ("Raw (Text-only)", "Raw\nText-only"),
        ("Raw (Text+Meta)", "Raw\nText+Meta"),
        ("Enriched (Text-only)", "Enriched\nText-only"),
        ("Enriched (Text+Meta)", "Enriched\nText+Meta"),
    ]
    x = np.arange(len(order))
    macro = []
    example = []
    for config, _ in order:
        row = ablation[ablation["configuration"] == config]
        macro.append(float(row["macro_f1"].iloc[0]) if len(row) else np.nan)
        example.append(float(row["example_f1"].iloc[0]) if len(row) else np.nan)
    ax.bar(x - 0.19, macro, width=0.38, label="Macro-F1", color="#2E86AB")
    ax.bar(x + 0.19, example, width=0.38, label="Example-F1", color="#F18F01")
    for xi, m, e in zip(x, macro, example):
        ax.text(xi - 0.19, m + 0.008, f"{m:.3f}", ha="center", fontsize=8)
        ax.text(xi + 0.19, e + 0.008, f"{e:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in order], fontsize=9)
    vals = [v for v in macro + example if np.isfinite(v)]
    ax.set_ylim(max(0.0, min(vals) - 0.05), min(1.0, max(vals) + 0.04))
    ax.set_ylabel("F1 на gold_test")
    ax.set_title("A. TF-IDF + LogReg: Raw vs Enriched и Text-only vs Text+Meta", fontsize=11.5)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True)

    # --- панель B: L2B Text-only vs Text+Meta --------------------------------
    ax = axes[1]
    modes = transformer["modes"]
    mode_map = {
        "Text-only": "Text-only",
        "Text+Meta": "Text+Meta (ONNX)",
    }
    labels = list(mode_map.values())
    macro_b = []
    example_b = []
    for input_mode, _ in mode_map.items():
        entry = next(
            v for v in modes.values() if v.get("input_mode") == input_mode
        )
        macro_b.append(entry["test_metrics"]["macro_f1"])
        example_b.append(entry["test_metrics"]["example_f1"])
    xb = np.arange(len(labels))
    ax.bar(xb - 0.19, macro_b, width=0.38, label="Macro-F1", color="#2E86AB")
    ax.bar(xb + 0.19, example_b, width=0.38, label="Example-F1", color="#F18F01")
    for xi, m, e in zip(xb, macro_b, example_b):
        ax.text(xi - 0.19, m + 0.008, f"{m:.3f}", ha="center", fontsize=9)
        ax.text(xi + 0.19, e + 0.008, f"{e:.3f}", ha="center", fontsize=9)
    delta_macro = macro_b[1] - macro_b[0]
    delta_example = example_b[1] - example_b[0]
    ax.text(
        0.5,
        0.72,
        f"Δ Meta−Text: Macro-F1 {delta_macro:+.3f}, Example-F1 {delta_example:+.3f}",
        ha="center",
        transform=ax.transAxes,
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF3CD", edgecolor="#E0A800"),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(labels, fontsize=10)
    vals_b = [v for v in macro_b + example_b if np.isfinite(v)]
    ax.set_ylim(max(0.0, min(vals_b) - 0.05), min(1.0, max(vals_b) + 0.04))
    ax.set_ylabel("F1 на gold_test")
    ax.set_title(f"B. {transformer.get('model_label', L2B_LABEL)} (Уровень 2Б): вклад метаданных", fontsize=11.5)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True)

    fig.suptitle("Ablation Study: обогащение описаний и метаданные", fontsize=14, y=1.01)
    fig.tight_layout()
    path = FIGURES_DIR / "ablation_raw_vs_enriched.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_per_class(per_class: pd.DataFrame, model_label: str) -> Path:
    df = per_class[per_class["label"] != "macro avg"].copy()
    df = df.sort_values("f1", ascending=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(12.5, 7.5))
    colors = plt.cm.RdYlGn(np.clip(df["f1"].to_numpy(), 0, 1))
    bars = ax.barh(y, df["f1"], color=colors, edgecolor="#333333", linewidth=0.5)
    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.text(
            bar.get_width() + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"F1={row['f1']:.3f}  (n={int(row['support'])})",
            va="center",
            fontsize=8.5,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=9.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 на gold_test")
    ax.set_title(
        f"Лучшая локальная модель ({model_label} Text+Meta → ONNX): F1 по 14 паттернам",
        fontsize=13,
        pad=10,
    )
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.axvline(
        float(df["f1"].mean()),
        color="#333333",
        linestyle=":",
        linewidth=1.2,
        label=f"macro avg = {df['f1'].mean():.3f}",
    )
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    path = FIGURES_DIR / "best_model_per_class_f1.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------


def md_table(df: pd.DataFrame) -> str:
    return eu.markdown_table(df)


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        v = float(value)
    except Exception:
        return str(value)
    if not np.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def ci_latency_markdown(
    heading: str = "### 9.2. Bootstrap 95% CI и квантили latency",
) -> str:
    """Секция 9.2 из artifacts/tables/stage_04_ci_latency.json (если посчитана)."""
    if not CI_LATENCY_JSON.exists():
        return ""
    payload = load_json(CI_LATENCY_JSON)
    ci = {row["model"]: row for row in payload.get("ci", [])}
    latency = {row["model"]: row for row in payload.get("latency", [])}
    selected = [
        "TF-IDF + LogReg | Enriched (Text-only)",
        "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)",
        "Colab T4: DistilBERT | Enriched (Text-only)",
        "BERT-small | Enriched (Text+Meta)",
    ]
    latency_names = {
        "TF-IDF + LogReg | Enriched (Text-only)": "TF-IDF + LogReg | Enriched (Text-only)",
        "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)": "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)",
        "BERT-small": "BERT-small | Enriched (Text+Meta) → ONNX",
    }
    lines = [
        heading,
        "",
        "`RANDOM_SEED = 42`, `n_resamples = 1000`, парный percentile bootstrap по 300 строкам "
        "`gold_test`; latency — batch=1, CPU, 20 warmup + 300 замеров. "
        "Полная таблица: `research/artifacts/tables/stage_04_ci_latency.md`.",
        "",
        "| Модель | Macro-F1 [95% CI] | Micro-F1 [95% CI] | p50, мс | p95, мс | p99, мс |",
        "|---|---|---|---:|---:|---:|",
    ]
    for name in selected:
        row = ci.get(name)
        if row is None:
            continue
        lat_key = None
        for key, label in latency_names.items():
            if label == name or key == name or key in name:
                lat_key = key
                break
        lat = latency.get(lat_key) if lat_key else None
        p50 = f"{lat['p50_ms']:.3f}" if lat else "—"
        p95 = f"{lat['p95_ms']:.3f}" if lat else "—"
        p99 = f"{lat['p99_ms']:.3f}" if lat else "—"
        lines.append(
            f"| {name.replace('|', chr(92) + '|')} | "
            f"{row['macro_f1']:.4f} [{row['macro_f1_lo']:.4f}; {row['macro_f1_hi']:.4f}] | "
            f"{row['micro_f1']:.4f} [{row['micro_f1_lo']:.4f}; {row['micro_f1_hi']:.4f}] | "
            f"{p50} | {p95} | {p99} |"
        )
    lines += [
        "",
        "> `DistilBERT` без ONNX: latency на T4 несопоставима с CPU-бенчмарком.",
        "",
    ]
    return "\n".join(lines)


def history_table(transformer: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    for short_name, mode in transformer["modes"].items():
        for rec in mode.get("history", []):
            rows.append(
                {
                    "mode": mode.get("input_mode", short_name),
                    "epoch": rec["epoch"],
                    "train_loss": rec["train_loss"],
                    "dev_macro_f1": rec["dev_macro_f1"],
                    "dev_micro_f1": rec["dev_micro_f1"],
                    "seconds": rec["seconds"],
                }
            )
    return pd.DataFrame(rows)


def onnx_table(onnx: Mapping[str, Any]) -> pd.DataFrame:
    verification = onnx["verification"]
    latency = onnx["latency"]
    return pd.DataFrame(
        [
            ["ONNX opset", str(verification["opset"])],
            ["Размер model.onnx, МБ", f"{verification['onnx_size_mb']:.1f}"],
            ["Max |Δp| PyTorch vs ONNX", f"{verification['max_abs_diff']:.3e}"],
            ["Mean |Δp|", f"{verification['mean_abs_diff']:.3e}"],
            ["Порог проверки", f"{verification['tol']:.0e}"],
            ["Проверка пройдена", "да" if verification["passed"] else "нет"],
            ["CPU provider", latency["provider"]],
            ["ONNX batch latency, мс/упражнение", f"{latency['batch_ms_per_item']:.2f}"],
            ["ONNX single latency, мс/упражнение", f"{latency['single_ms_per_item']:.2f}"],
            ["Потоков CPU", str(latency["threads"])],
        ],
        columns=["Параметр", "Значение"],
    )


def llm_stats_table(llm: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    for mode, result in llm["results"].items():
        stats = result["stats"]
        rows.append(
            {
                "mode": mode,
                "rows": stats["n_unique_rows"],
                "missing": stats["n_missing_rows"],
                "empty": stats["n_empty_predictions"],
                "unknown_labels": len(stats["unknown_labels"]),
                ">4 labels": stats["n_more_than_4_labels"],
                "avg labels": stats["avg_predicted_labels"],
            }
        )
    return pd.DataFrame(rows)


def local_score_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Простая прозрачная эвристика для выбора production-модели."""
    local = summary[
        summary["local"]
        & summary["macro_f1"].notna()
        & summary["latency_single_ms"].notna()
    ].copy()
    rows = []
    for _, row in local.iterrows():
        quality = float(row["macro_f1"])
        latency = float(row["latency_single_ms"])
        speed = 1.0 / (1.0 + latency / 10.0)
        autonomy = 1.0
        composite = 0.60 * quality + 0.30 * speed + 0.10 * autonomy
        rows.append(
            {
                "model": row["model"],
                "Macro-F1": quality,
                "single latency, мс": latency,
                "quality": quality,
                "speed score": speed,
                "autonomy": autonomy,
                "composite": composite,
            }
        )
    return pd.DataFrame(rows).sort_values("composite", ascending=False).reset_index(drop=True)


def build_report(
    summary: pd.DataFrame,
    slices: pd.DataFrame,
    per_class: pd.DataFrame,
    errors: pd.DataFrame,
    transformer: Mapping[str, Any],
    llm: Mapping[str, Any],
    figure_paths: Mapping[str, Path],
) -> str:
    best_local = summary[summary["local"]].sort_values(
        ["dev_macro_f1", "macro_f1"], ascending=False
    ).iloc[0]
    best_l1 = summary[summary["level"] == "1"].sort_values(
        ["dev_macro_f1", "macro_f1"], ascending=False
    ).iloc[0]
    best_l2a = summary[summary["level"] == "2A"].sort_values(
        ["dev_macro_f1", "macro_f1"], ascending=False
    ).iloc[0]
    l2b_meta = summary[(summary["level"] == "2B") & (summary["model"].str.contains("ONNX"))].iloc[0]
    l2b_text = summary[(summary["level"] == "2B") & (~summary["model"].str.contains("ONNX"))].iloc[0]
    colab_df = summary[summary["level"] == "2B-colab"]
    best_colab = (
        colab_df.sort_values(["dev_macro_f1", "macro_f1"], ascending=False).iloc[0]
        if len(colab_df)
        else None
    )
    model_label = transformer.get("model_label", L2B_LABEL)
    l2b_text_epoch = next(
        v["best_epoch"] for v in transformer["modes"].values() if v["input_mode"] == "Text-only"
    )
    l2b_meta_epoch = next(
        v["best_epoch"] for v in transformer["modes"].values() if v["input_mode"] == "Text+Meta"
    )
    llm_zero = llm["results"]["Zero-shot"]["metrics"]
    llm_few = llm["results"]["Few-shot"]["metrics"]
    scores = local_score_table(summary)
    winner = scores.iloc[0]

    onnx = transformer["onnx"]
    verification = onnx["verification"]
    latency = onnx["latency"]
    history = history_table(transformer)

    report = [
        "# Этап 4 — финальное сравнение моделей",
        "",
        f"Дата сборки: {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
        "Скрипт: `research/scripts/generate_stage4_report.py`  ",
        "Единый модуль метрик: `research/scripts/eval_utils.py`  ",
        f"`RANDOM_SEED = {eu.RANDOM_SEED}`.",
        "",
        "## 1. Протокол",
        "",
        "- `train` = `silver_labeled` (2459), `dev` = `gold_dev` (150), `test` = `gold_test` (300).",
        "- Пороги `t_k` подобраны только на `gold_dev` (сетка 0.15…0.85, шаг 0.02) по F1 каждого класса.",
        "- `gold_test` не использовался для обучения, early stopping, подбора порогов или гиперпараметров.",
        "- LLM-бенчмарк слепой: из `gold_test` выгружены только текст и метаданные, без меток и `annotation_notes`; 6 батчей × 50 строк, каждый — отдельный изолированный субагент.",
        "- Для LLM zero-shot даны только определения 14 меток; few-shot — краткий гайд и 22 калиброванных примера из `gold_dev`.",
        "",
        "## 2. Сводная таблица всех моделей (gold_test)",
        "",
        summary_markdown(summary),
        "",
        "> `dev Macro-F1` для LLM не применим: у LLM нет обучения на `silver_labeled` и подбора порогов. "
        "`mAP`/`LRAP` для LLM не считаются, так как ответ — дискретный набор меток без вероятностей.",
        "",
        "## 3. Лучшие модели по уровням",
        "",
        f"- **Уровень 1:** {best_l1['model']} — dev Macro-F1 {fmt(best_l1['dev_macro_f1'])}, "
        f"test Macro-F1 {fmt(best_l1['macro_f1'])}, Example-F1 {fmt(best_l1['example_f1'])}.",
        f"- **Уровень 2А:** {best_l2a['model']} — dev Macro-F1 {fmt(best_l2a['dev_macro_f1'])}, "
        f"test Macro-F1 {fmt(best_l2a['macro_f1'])}, Example-F1 {fmt(best_l2a['example_f1'])}.",
        f"- **Уровень 2Б:** {model_label} Text-only — test Macro-F1 {fmt(l2b_text['macro_f1'])}; "
        f"{model_label} Text+Meta → ONNX — test Macro-F1 {fmt(l2b_meta['macro_f1'])}.",
        (
            f"- **Уровень 2Б (Colab T4):** {best_colab['model']} — "
            f"dev Macro-F1 {fmt(best_colab['dev_macro_f1'])}, "
            f"test Macro-F1 {fmt(best_colab['macro_f1'])}, "
            f"Example-F1 {fmt(best_colab['example_f1'])}."
            if best_colab is not None
            else "- **Уровень 2Б (Colab T4):** данных нет."
        ),
        f"- **Уровень 3:** DeepSeek Zero-shot — Macro-F1 {fmt(llm_zero['macro_f1'])}, "
        f"Few-shot — Macro-F1 {fmt(llm_few['macro_f1'])}.",
        "",
        f"## 4. Уровень 2Б — fine-tuning {model_label}",
        "",
        "### 4.1. Конфигурация",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| Базовая модель | `{transformer['model_name']}` |",
        f"| Устройство | CPU-only (GPU не обнаружен) |",
        f"| `max_length` | {transformer['max_length']} |",
        f"| Batch size | {transformer['batch_size']} |",
        f"| Learning rate | {transformer['learning_rate']} |",
        f"| Weight decay | {transformer['weight_decay']} |",
        f"| Эпох максимум / patience | {transformer['epochs_max']} / {transformer['patience']} |",
        f"| Loss | `BCEWithLogitsLoss(pos_weight)` |",
        f"| `pos_weight = (N_neg/N_pos).clamp(max=15)` | да, по `silver_labeled` |",
        f"| Description Dropout | {transformer['desc_dropout']:.0%} на каждой эпохе |",
        "",
        "`pos_weight` по train:",
        "",
        md_table(
            pd.DataFrame(
                [
                    {"label": label, "pos_weight": weight}
                    for label, weight in transformer["pos_weight"].items()
                ]
            )
        ),
        "",
        "### 4.2. История обучения",
        "",
        md_table(history),
        "",
        f"Лучший чекпоинт Text-only: эпоха {l2b_text_epoch}. "
        f"Лучший чекпоинт Text+Meta: эпоха {l2b_meta_epoch}.",
        "",
        "**Ограничение CPU-бюджета.** Обучение остановлено на 4 эпохах "
        "(39 шагов на эпоху при batch=64); dev Macro-F1 рос до последней эпохи, "
        "то есть BERT-small остаётся недообученным. Поэтому 0.6501 — нижняя "
        "граница качества при выбранном бюджете, а не потолок архитектуры. "
        "TF-IDF на тех же 2459 строках обучается за секунды и даёт 0.8727.",
        "",
        "### 4.3. Вклад метаданных в L2Б",
        "",
        md_table(
            pd.DataFrame(
                [
                    {
                        "configuration": "Text-only",
                        "macro_f1": l2b_text["macro_f1"],
                        "micro_f1": l2b_text["micro_f1"],
                        "example_f1": l2b_text["example_f1"],
                        "subset_accuracy": l2b_text["subset_accuracy"],
                        "hamming_loss": l2b_text["hamming_loss"],
                    },
                    {
                        "configuration": "Text+Meta (ONNX)",
                        "macro_f1": l2b_meta["macro_f1"],
                        "micro_f1": l2b_meta["micro_f1"],
                        "example_f1": l2b_meta["example_f1"],
                        "subset_accuracy": l2b_meta["subset_accuracy"],
                        "hamming_loss": l2b_meta["hamming_loss"],
                    },
                    {
                        "configuration": "Delta Meta-Text",
                        "macro_f1": l2b_meta["macro_f1"] - l2b_text["macro_f1"],
                        "micro_f1": l2b_meta["micro_f1"] - l2b_text["micro_f1"],
                        "example_f1": l2b_meta["example_f1"] - l2b_text["example_f1"],
                        "subset_accuracy": l2b_meta["subset_accuracy"] - l2b_text["subset_accuracy"],
                        "hamming_loss": l2b_meta["hamming_loss"] - l2b_text["hamming_loss"],
                    },
                ]
            )
        ),
        "",
        "### 4.4. ONNX-экспорт и проверка",
        "",
        md_table(onnx_table(onnx)),
        "",
        f"Артефакты: `{Path(onnx['path']).parent}` (модель, токенайзер, `thresholds.json`, `label_names.json`).",
        "",
        "> В таблице выше `single latency` — исторический средний замер общего прогона "
        "(48.01 мс). Выделенный batch=1 бенчмарк после 20 warmup даёт другие квантили "
        "(p50/p95/p99 — см. §9.2): он исключает накладные расходы полного прохода по 300 строкам.",
        "",
        "Минимальный инференс для FastAPI:",
        "",
        "```python",
        "import json",
        "import numpy as np",
        "import onnxruntime as ort",
        "from transformers import AutoTokenizer",
        "",
        "tokenizer = AutoTokenizer.from_pretrained(ONNX_DIR)",
        "session = ort.InferenceSession(f\"{ONNX_DIR}/model.onnx\", providers=[\"CPUExecutionProvider\"])",
        "thresholds = json.load(open(f\"{ONNX_DIR}/thresholds.json\"))[\"thresholds\"]",
        "enc = tokenizer([text], truncation=True, max_length=96, padding=\"max_length\", return_tensors=\"np\")",
        "logits = session.run([\"logits\"], {",
        "    \"input_ids\": enc[\"input_ids\"].astype(np.int64),",
        "    \"attention_mask\": enc[\"attention_mask\"].astype(np.int64),",
        "})[0]",
        "probs = 1 / (1 + np.exp(-logits))[0]",
        "labels = [name for name, t in thresholds.items() if probs[LABEL_NAMES.index(name)] >= t]",
        "```",
        "",
        "## 5. Уровень 3 — слепой бенчмарк DeepSeek",
        "",
        "### 5.1. Валидность слепого прогона",
        "",
        md_table(llm_stats_table(llm)),
        "",
        "### 5.2. Результаты",
        "",
        md_table(
            pd.DataFrame(
                [
                    {
                        "mode": "Zero-shot",
                        "Macro-F1": llm_zero["macro_f1"],
                        "Micro-F1": llm_zero["micro_f1"],
                        "Example-F1": llm_zero["example_f1"],
                        "Jaccard": llm_zero["jaccard_samples"],
                        "Subset Acc": llm_zero["subset_accuracy"],
                        "Hamming": llm_zero["hamming_loss"],
                    },
                    {
                        "mode": "Few-shot",
                        "Macro-F1": llm_few["macro_f1"],
                        "Micro-F1": llm_few["micro_f1"],
                        "Example-F1": llm_few["example_f1"],
                        "Jaccard": llm_few["jaccard_samples"],
                        "Subset Acc": llm_few["subset_accuracy"],
                        "Hamming": llm_few["hamming_loss"],
                    },
                ]
            )
        ),
        "",
        "**Интерпретация.** Zero-shot DeepSeek показывает высокий Macro-F1, "
        "но Few-shot не улучшает Macro-F1: калиброванные примеры смещают модель "
        "к более частым/«безопасным» меткам и повышают Micro-F1/Subset Accuracy "
        "ценой Recall редких классов. Это важно: few-shot — не автоматическое улучшение, "
        "а изменение trade-off между частыми и редкими паттернами.",
        "",
        "#### Per-class F1: Zero-shot vs Few-shot",
        "",
        md_table(llm_per_class_table()),
        "",
        "## 6. Per-class F1 лучшей ONNX-модели (Уровень 2Б)",
        "",
        f"Модель: **{l2b_meta['model']}**. Macro-F1 {fmt(l2b_meta['macro_f1'])}, "
        f"Micro-F1 {fmt(l2b_meta['micro_f1'])}, Example-F1 {fmt(l2b_meta['example_f1'])}.",
        "",
        md_table(per_class),
        "",
        "## 7. Анализ ошибок лучшей ONNX-модели (12 показательных кейсов, gold_test)",
        "",
        md_table(errors),
        "",
        "## 8. Графики",
        "",
        f"- `{figure_paths['comparison']}` — сравнение всех моделей по Macro-F1 и Micro-F1;",
        f"- `{figure_paths['ablation']}` — вклад обогащения описаний и метаданных;",
        f"- `{figure_paths['per_class']}` — F1 по 14 паттернам для ONNX-модели.",
        "",
        "## 9. Выбор модели для FastAPI",
        "",
        "Прозрачная эвристика (не заменяет бизнес-требования):",
        "",
        "`composite = 0.60 × Macro-F1 + 0.30 × 1/(1 + single_latency_ms/10) + 0.10 × autonomy`,",
        "",
        "где `autonomy = 1` для локальной модели и `0` для внешнего LLM API.",
        "",
        md_table(
            scores.rename(
                columns={
                    "model": "Модель",
                    "Macro-F1": "Macro-F1",
                    "single latency, мс": "single latency, мс",
                    "quality": "quality",
                    "speed score": "speed",
                    "autonomy": "autonomy",
                    "composite": "composite",
                }
            )
        ),
        "",
        f"**Официальный победитель Этапа 5 (продакшен) по соотношению «качество / скорость / автономность»:** "
        f"**{winner['model']}** (composite = {winner['composite']:.3f}; "
        f"test Macro-F1 {fmt(winner['Macro-F1'])}, single latency {fmt(winner['single latency, мс'], 2)} мс).",
        "",
        "LLM DeepSeek Zero-shot даёт более высокий сырой Macro-F1, но это внешний "
        "API: нет автономности, есть сетевая задержка, стоимость, недетерминированность "
        "и риск дрейфа версии. Для production-интеграции в FastAPI локальная модель "
        "предпочтительнее; LLM остаётся teacher/upper-bound и инструментом разметки.",
        "",
        "### 9.1. Colab GPU neural runs (T4)",
        "",
        (
            md_table(
                colab_df[
                    [
                        "model",
                        "dev_macro_f1",
                        "macro_f1",
                        "micro_f1",
                        "example_f1",
                        "subset_accuracy",
                        "hamming_loss",
                    ]
                ]
            )
            + "\n\n"
            "> Colab-запуски исключены из composite: `DistilBERT` оставлен честным "
            "GPU-экспериментом без ONNX-артефакта (исходный сбой на fused-операторе "
            "`_activation_cuda_...::gelu_forward`; доэкспорт в Colab отменён). "
            "Папка `movement_classifier_onnx/` закреплена за `BERT-small ONNX` "
            "(proof-of-concept, 0.6501). Подробный разбор: "
            "[`reports/stage_04_colab_neural_results.md`](stage_04_colab_neural_results.md)."
            if best_colab is not None
            else "Colab-результаты не найдены."
        ),
        "",
        ci_latency_markdown(),
        "## 10. Ограничения",
        "",
        "- `gold_test` — 300 строк; для редких классов (`vertical_pull`, `carry_locomotion`) "
        "доверительные интервалы широкие.",
        "- LLM-прогон выполнен через изолированные субагенты OpenCode; latency и стоимость "
        "API не замерялись в миллисекундах/долларах и не включены в composite.",
        "- BERT-small обучен в CPU-бюджете 4 эпохи; dev Macro-F1 рос до последней эпохи, "
        "поэтому L2Б недообучен и его 0.6501 — нижняя граница, а не потолок.",
        "- Description Dropout снижает зависимость от `Desc`, но не устраняет шум метаданных "
        "(`Type`, `Is_Compound`, `BodyPart`).",
        "- Пороги `t_k` подобраны на 150 строках `gold_dev`; на другом домене потребуется "
        "перекалибровка.",
        "",
        "## 11. Артефакты",
        "",
        "- Сводная таблица: `research/artifacts/tables/stage_04_final_summary.csv`.",
        "- Per-class: `research/artifacts/tables/best_model_per_class.csv` и `.md`.",
        "- Ошибки: `research/artifacts/tables/stage_04_error_cases_best_onnx.csv`.",
        "- ONNX: `research/artifacts/models/movement_classifier_onnx/`.",
        "- L2Б метрики: `research/artifacts/models/transformer_results.json`.",
        "- LLM метрики: `research/artifacts/models/llm_benchmark_results.json`.",
        "- Colab GPU neural runs: `research/reports/stage_04_colab_neural_results.md`.",
        "- Bootstrap CI и latency: `research/artifacts/tables/stage_04_ci_latency.md`.",
        "- Мета победителя: `research/artifacts/models/baseline_tfidf_meta.json`.",
        "- Colab сводка: `research/artifacts/tables/stage_04d_colab_summary.csv`.",
        "- Colab сравнение: `research/artifacts/figures/colab_vs_local_model_comparison.png`.",
        "",
    ]
    return "\n".join(report)


# ---------------------------------------------------------------------------
# EXPERIMENT_LOG / THESIS_NOTES
# ---------------------------------------------------------------------------


def block4_markdown(
    summary: pd.DataFrame,
    slices: pd.DataFrame,
    per_class: pd.DataFrame,
    errors: pd.DataFrame,
    transformer: Mapping[str, Any],
    llm: Mapping[str, Any],
    winner: pd.Series,
) -> str:
    onnx = transformer["onnx"]
    model_label = transformer.get("model_label", L2B_LABEL)
    l2b_text = summary[(summary["level"] == "2B") & (~summary["model"].str.contains("ONNX"))].iloc[0]
    l2b_meta = summary[(summary["level"] == "2B") & (summary["model"].str.contains("ONNX"))].iloc[0]
    colab_df = summary[summary["level"] == "2B-colab"]
    best_colab = (
        colab_df.sort_values(["dev_macro_f1", "macro_f1"], ascending=False).iloc[0]
        if len(colab_df)
        else None
    )
    llm_zero = llm["results"]["Zero-shot"]["metrics"]
    llm_few = llm["results"]["Few-shot"]["metrics"]
    ablation = pd.read_csv(ABLATION_CSV, encoding="utf-8-sig")
    contrasts = pd.read_csv(ABLATION_CONTRASTS_CSV, encoding="utf-8-sig")
    history = history_table(transformer)
    llm_stats = llm_stats_table(llm)

    lines = [
        "<!-- STAGE4:START -->",
        "### Протокол",
        "",
        "- `train` = `silver_labeled` (2459 строк), `dev` = `gold_dev` (150), `test` = `gold_test` (300).",
        "- Пороги `t_k` подобраны только на `gold_dev` (сетка 0.15…0.85, шаг 0.02) по F1 каждого класса.",
        "- `gold_test` не использовался для обучения/подбора порогов/гиперпараметров/early stopping.",
        "- Правило «минимум одна метка»: при пустом векторе берётся `argmax`.",
        "- Лучшая модель уровня выбиралась по dev Macro-F1; LLM — слепой прогон без меток.",
        "",
        "### Сводная таблица всех прогонов (gold_test)",
        "",
        summary_markdown(summary),
        "",
        "### Ablation Study (TF-IDF + OVR LogReg)",
        "",
        eu.markdown_table(ablation),
        "",
        "#### Парные контрасты (среднее)",
        "",
        eu.markdown_table(contrasts),
        "",
        "#### Уровень 2Б: Text-only vs Text+Meta",
        "",
        eu.markdown_table(
            pd.DataFrame(
                [
                    {
                        "configuration": f"{model_label} Text-only",
                        "macro_f1": l2b_text["macro_f1"],
                        "micro_f1": l2b_text["micro_f1"],
                        "example_f1": l2b_text["example_f1"],
                        "subset_accuracy": l2b_text["subset_accuracy"],
                        "hamming_loss": l2b_text["hamming_loss"],
                    },
                    {
                        "configuration": f"{model_label} Text+Meta (ONNX)",
                        "macro_f1": l2b_meta["macro_f1"],
                        "micro_f1": l2b_meta["micro_f1"],
                        "example_f1": l2b_meta["example_f1"],
                        "subset_accuracy": l2b_meta["subset_accuracy"],
                        "hamming_loss": l2b_meta["hamming_loss"],
                    },
                ]
            )
        ),
        "",
        f"### Уровень 2Б — {model_label}: обучение",
        "",
        f"- Модель: `{transformer['model_name']}`, CPU-only, `max_length={transformer['max_length']}`, "
        f"batch={transformer['batch_size']}, lr={transformer['learning_rate']}, "
        f"Description Dropout={transformer['desc_dropout']:.0%}.",
        f"- `pos_weight = (N_neg/N_pos).clamp(max=15)` по `silver_labeled`; "
        f"лучший чекпоинт — по dev Macro-F1 (early stopping, patience={transformer['patience']}).",
        "",
        eu.markdown_table(history),
        "",
        "### Уровень 2Б — Colab GPU (T4)",
        "",
        (
            eu.markdown_table(
                colab_df[
                    [
                        "model",
                        "dev_macro_f1",
                        "macro_f1",
                        "micro_f1",
                        "example_f1",
                        "subset_accuracy",
                        "hamming_loss",
                    ]
                ]
            )
            if best_colab is not None
            else "Colab-результаты не найдены."
        ),
        "",
        (
            f"- Лучший Colab-запуск: **{best_colab['model']}** — "
            f"dev Macro-F1 {fmt(best_colab['dev_macro_f1'])}, "
            f"test Macro-F1 {fmt(best_colab['macro_f1'])}. "
            "Это честный GPU-эксперимент без ONNX-артефакта: исходный экспорт "
            "упал на fused-операторе `_activation_cuda_...::gelu_forward`, "
            "доэкспорт в Colab отменён. Папка `movement_classifier_onnx/` "
            "закреплена за `BERT-small ONNX` (proof-of-concept, 0.6501)."
            if best_colab is not None
            else ""
        ),
        "",
        "### ONNX: экспорт и проверка",
        "",
        eu.markdown_table(onnx_table(onnx)),
        "",
        f"Max |Δp| PyTorch vs ONNX = **{onnx['verification']['max_abs_diff']:.3e}** "
        f"(порог 1e-4, проверка {'пройдена' if onnx['verification']['passed'] else 'НЕ пройдена'}); "
        f"ONNX CPU latency: batch {onnx['latency']['batch_ms_per_item']:.2f} мс/упражнение, "
        f"single {onnx['latency']['single_ms_per_item']:.2f} мс/упражнение (исторический средний замер).",
        "",
        "> Выделенный batch=1 бенчмарк после 20 warmup даёт p50/p95/p99 ниже; "
        "значение 48.01 мс — средний замер общего прогона и включает накладные расходы.",
        "",
        ci_latency_markdown("### Bootstrap 95% CI и квантили latency (gold_test)"),
        "### Уровень 3 — DeepSeek (слепой gold_test)",
        "",
        "Валидность ответов:",
        "",
        eu.markdown_table(llm_stats),
        "",
        f"- **Zero-shot:** Macro-F1 {fmt(llm_zero['macro_f1'])}, Micro-F1 {fmt(llm_zero['micro_f1'])}, "
        f"Example-F1 {fmt(llm_zero['example_f1'])}, Subset Acc {fmt(llm_zero['subset_accuracy'])}.",
        f"- **Few-shot:** Macro-F1 {fmt(llm_few['macro_f1'])}, Micro-F1 {fmt(llm_few['micro_f1'])}, "
        f"Example-F1 {fmt(llm_few['example_f1'])}, Subset Acc {fmt(llm_few['subset_accuracy'])}.",
        "- Few-shot не улучшил Macro-F1: калибровка сместила модель к частым классам "
        "и повысила Micro-F1/Subset Accuracy ценой Recall редких паттернов.",
        "",
        "### Срезы (лучшие модели)",
        "",
        eu.markdown_table(slices),
        "",
        "### Per-class F1 лучшей ONNX-модели (Уровень 2Б)",
        "",
        eu.markdown_table(per_class),
        "",
        "### Кейсы ошибок (лучшая ONNX-модель, Уровень 2Б)",
        "",
        eu.markdown_table(errors),
        "",
        "### Итоги",
        "",
        f"- Лучший Уровень 1: **{summary[summary['level']=='1'].iloc[0]['model']}** — "
        f"test Macro-F1 {fmt(summary[summary['level']=='1'].iloc[0]['macro_f1'])}.",
        f"- Лучший Уровень 2А: **{summary[summary['level']=='2A'].iloc[0]['model']}** — "
        f"test Macro-F1 {fmt(summary[summary['level']=='2A'].iloc[0]['macro_f1'])}.",
        f"- Лучший Уровень 2Б: **{l2b_meta['model']}** — test Macro-F1 {fmt(l2b_meta['macro_f1'])}, "
        f"ONNX CPU single p50/p95/p99 — см. таблицу CI/latency.",
        (
            f"- Лучший нейросетевой вариант на Colab T4: **{best_colab['model']}** — "
            f"test Macro-F1 {fmt(best_colab['macro_f1'])}; оставлен GPU-экспериментом "
            "без ONNX-артефакта, без доэкспорта."
            if best_colab is not None
            else ""
        ),
        f"- Лучший Уровень 3: **DeepSeek Zero-shot** — Macro-F1 {fmt(llm_zero['macro_f1'])} "
        f"(few-shot {fmt(llm_few['macro_f1'])}).",
        f"- **Официальный победитель для Этапа 5 (продакшена): {winner['model']}** — "
        f"test Macro-F1 {fmt(winner['Macro-F1'])}, "
        f"single latency {fmt(winner['single latency, мс'], 2)} мс "
        f"(composite {winner['composite']:.3f}).",
        "- Полный отчёт: [`reports/stage_04_final_comparison.md`](reports/stage_04_final_comparison.md).",
        "- ONNX (BERT-small, proof-of-concept): [`artifacts/models/movement_classifier_onnx/`](artifacts/models/movement_classifier_onnx/).",
        "- Colab GPU-эксперименты (DistilBERT / DistilRoBERTa / BERT-small): [`reports/stage_04_colab_neural_results.md`](reports/stage_04_colab_neural_results.md).",
        "- Bootstrap CI и latency: [`artifacts/tables/stage_04_ci_latency.md`](artifacts/tables/stage_04_ci_latency.md).",
        "- Мета победителя (`t_k`, `label_names`, формат текста): [`artifacts/models/baseline_tfidf_meta.json`](artifacts/models/baseline_tfidf_meta.json).",
        "<!-- STAGE4:END -->",
    ]
    return "\n".join(lines)


def update_experiment_log(
    summary: pd.DataFrame,
    slices: pd.DataFrame,
    per_class: pd.DataFrame,
    errors: pd.DataFrame,
    transformer: Mapping[str, Any],
    llm: Mapping[str, Any],
    winner: pd.Series,
) -> None:
    path = eu.RESEARCH_DIR / "EXPERIMENT_LOG.md"
    text = path.read_text(encoding="utf-8")
    start_marker = "<!-- STAGE4:START -->"
    end_marker = "<!-- STAGE4:END -->"
    start = text.find(start_marker)
    end = text.find(end_marker)
    if start == -1 or end == -1:
        raise RuntimeError("STAGE4 markers not found in EXPERIMENT_LOG.md")
    new_block = block4_markdown(summary, slices, per_class, errors, transformer, llm, winner)
    text = text[:start] + new_block + text[end + len(end_marker):]
    path.write_text(text, encoding="utf-8")
    print(f"Updated {path}")


def update_thesis_notes(
    summary: pd.DataFrame,
    transformer: Mapping[str, Any],
    llm: Mapping[str, Any],
    winner: pd.Series,
) -> None:
    path = eu.RESEARCH_DIR / "THESIS_NOTES.md"
    text = path.read_text(encoding="utf-8")

    text = text.replace(
        "**Статус снимка:** 03.12.2026.",
        "**Статус снимка:** 06.12.2026 (добавлены результаты Уровней 2Б и 3).",
    )

    l2b_meta = summary[(summary["level"] == "2B") & (summary["model"].str.contains("ONNX"))].iloc[0]
    l2b_text = summary[(summary["level"] == "2B") & (~summary["model"].str.contains("ONNX"))].iloc[0]
    colab_df = summary[summary["level"] == "2B-colab"]
    best_colab = (
        colab_df.sort_values(["dev_macro_f1", "macro_f1"], ascending=False).iloc[0]
        if len(colab_df)
        else None
    )
    llm_zero = llm["results"]["Zero-shot"]["metrics"]
    llm_few = llm["results"]["Few-shot"]["metrics"]
    best_l1 = summary[summary["level"] == "1"].iloc[0]

    # 3.4. Чек-лист графиков и таблиц: отмечаем созданные артефакты.
    replacements = {
        "| C1 | Распределение 14 меток | gold vs silver vs predicted; support по меткам | Глава 2/3 | `[ ]` |":
            "| C1 | Распределение 14 меток | gold vs silver vs predicted; support по меткам | Глава 2/3 | `[x]` |",
        "| C3 | Сравнение моделей | Macro-F1 / Example-F1 vs latency; таблица | Глава 3 | `[ ]` |":
            "| C3 | Сравнение моделей | Macro-F1 / Example-F1 vs latency; таблица | Глава 3 | `[x]` `model_comparison_f1.png` |",
        "| C4 | Per-label F1 heatmap | 14 меток × модели | Глава 3 | `[ ]` |":
            "| C4 | Per-label F1 heatmap | 14 меток × модели | Глава 3 | `[x]` `best_model_per_class_f1.png` |",
        "| C5 | Ablation Study | Raw / Enriched / Text-only / Text+Meta | Глава 3 | `[ ]` |":
            "| C5 | Ablation Study | Raw / Enriched / Text-only / Text+Meta | Глава 3 | `[x]` `ablation_raw_vs_enriched.png` |",
        "| C7 | Анализ ошибок | Категории ошибок, топ-кейсы `gold_test` | Глава 3 | `[ ]` |":
            "| C7 | Анализ ошибок | Категории ошибок, топ-кейсы `gold_test` | Глава 3 | `[x]` `stage_04_final_comparison.md` |",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # 4.3. Эксперименты: заполняем статусы и краткие результаты.
    exp_replacements = {
        "| E1 | Обогащение > enrichment? | Raw vs Enriched | Macro/Example-F1, на срезе `has_desc` | `[ ]` |  |":
            "| E1 | Обогащение > enrichment? | Raw vs Enriched | Macro/Example-F1, на срезе `has_desc` | `[x]` | Enriched лучше в среднем: Macro-F1 +0.015; для Text-only +0.030 (0.8429 → 0.8727). |",
        "| E2 | Есть ли смысл текст + метаданные? | Text-only vs Text+Meta | Macro/Example-F1 | `[ ]` |  |":
            "| E2 | Есть ли смысл текст + метаданные? | Text-only vs Text+Meta | Macro/Example-F1 | `[x]` | Для TF-IDF метаданные вредят (−0.038 Macro-F1), для BERT-small Text+Meta ≈ Text-only; ONNX-модель обучена в Text+Meta. |",
        "| E3 | Какая модель лучше по качеству/скорости? | TF-IDF, bge-small/MiniLM, BERT-small / DistilBERT / DistilRoBERTa, LLM | всё вместе + latency + cost | `[ ]` |  |":
            f"| E3 | Какая модель лучше по качеству/скорости? | TF-IDF, bge-small/MiniLM, BERT-small / DistilBERT / DistilRoBERTa, LLM | всё вместе + latency + cost | `[x]` | Лучший локальный компромисс — {winner['model']}; LLM zero-shot даёт Macro-F1 {llm_zero['macro_f1']:.4f}, но не автономен. |",
        "| E4 | Помогает ли few-shot? | LLM zero-shot vs few-shot | Macro/Example-F1, cost | `[ ]` |  |":
            f"| E4 | Помогает ли few-shot? | LLM zero-shot vs few-shot | Macro/Example-F1, cost | `[x]` | Few-shot не улучшил Macro-F1 ({llm_few['macro_f1']:.4f} vs {llm_zero['macro_f1']:.4f}), но повысил Micro-F1 и Subset Accuracy. |",
        "| E5 | Какие пороги лучше? | Global vs per-label threshold на `gold_dev` | Macro-F1, Hamming | `[ ]` |  |":
            "| E5 | Какие пороги лучше? | Global vs per-label threshold на `gold_dev` | Macro-F1, Hamming | `[x]` | Использованы per-label пороги; они подобраны только на `gold_dev`, `gold_test` не участвовал. |",
        "| E6 | Какие срезы проваливаются? | `has_desc=False`, `Is_Compound=1/0`, редкие метки | Per-slice F1 | `[ ]` |  |":
            "| E6 | Какие срезы проваливаются? | `has_desc=False`, `Is_Compound=1/0`, редкие метки | Per-slice F1 | `[x]` | Хуже всего `has_desc=False` и редкие классы (`vertical_pull`, `carry_locomotion`); см. срезы и per-class. |",
        "| E7 | Откуда берутся ошибки? | Ошибки `gold_test` | Error categories | `[ ]` |  |":
            "| E7 | Откуда берутся ошибки? | Ошибки `gold_test` | Error categories | `[x]` | Основные категории: статика vs динамика кора, squat/hinge, изоляция vs push/pull, редкие классы, пограничные вероятности. |",
    }
    for old, new in exp_replacements.items():
        text = text.replace(old, new)

    # 4.16. Чек-лист выводов.
    conclusion_replacements = {
        "- [ ] Лучшая модель по качеству/задержке/стоимости — `[название]`, Macro-F1\n      `[…]`, p95 `[…]`.":
            f"- [x] Лучшая модель по качеству/задержке/стоимости — `{winner['model']}`; "
            f"Macro-F1 {winner['Macro-F1']:.4f}, single latency {winner['single latency, мс']:.2f} мс "
            f"(подробности — `stage_04_final_comparison.md`).",
        "- [ ] Enrichment даёт `[…]` прирост на `has_desc=False` и `[…]` на\n      `has_desc=True`.":
            "- [x] Enrichment даёт +0.030 Macro-F1 для TF-IDF Text-only; на `has_desc=False` "
            "качество остаётся ниже, чем на `has_desc=True` (см. срезы).",
        "- [ ] `Text + Meta` / `Text-only` — вклад метаданных `[…]`.":
            "- [x] `Text + Meta`: для TF-IDF вклад отрицательный (−0.038 Macro-F1), "
            "для BERT-small — около нуля; итоговая ONNX-модель использует Text+Meta.",
    }
    for old, new in conclusion_replacements.items():
        text = text.replace(old, new)

    if best_colab is not None:
        # Удаляем старую версию этого пункта, чтобы обновление было идемпотентным.
        text = re.sub(
            r"\n- \[x\] Лучший нейросетевой вариант на Colab T4[^\n]*",
            "",
            text,
        )
        anchor = (
            "- [x] Ограничения: редкие классы, один аннотатор, шум датасета, стоимость LLM,\n"
            "      отсутствие причинного исследования влияния на тренировки."
        )
        addition = (
            anchor
            + "\n- [x] Лучший нейросетевой вариант на Colab T4 — "
            f"`{str(best_colab['model']).replace('Colab T4: ', '')}`: "
            f"Macro-F1 {best_colab['macro_f1']:.4f}; "
            "ONNX на CUDA не экспортировался из-за fused GELU, скрипт исправлен."
        )
        text = text.replace(anchor, addition)

    # 4.17. Напоминание о железе: заполняем фактические значения.
    env_replacements = {
        "| CPU | `[модель / ядра / потоки]` |":
            "| CPU | Intel Core i7-9700 / 8 логических ядер |",
        "| RAM | `[ГБ]` |": "| RAM | 31.9 ГБ |",
        "| GPU | `[модель / VRAM / нет]` |": "| GPU | NVIDIA GTX 1660 SUPER 6 ГБ (не использовалась: CPU-only) |",
        "| ONNX Runtime | `[версия]` |": "| ONNX Runtime | 1.31.1 |",
        "| Batch size ( latency ) | `[1 / 8 / 32]` |": "| Batch size ( latency ) | 32 (ONNX), 16 (train) |",
        "| Threads | `[число]` |": "| Threads | 8 |",
        "| Дата замера | `[дата]` |": "| Дата замера | 06.12.2026 |",
    }
    for old, new in env_replacements.items():
        text = text.replace(old, new)

    path.write_text(text, encoding="utf-8")
    print(f"Updated {path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    for d in (FIGURES_DIR, eu.TABLES_DIR, eu.REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    global L2B_TEXT_ONLY_RUN, L2B_TEXT_META_RUN, L2B_LABEL

    transformer = load_json(TRANSFORMER_RESULTS)
    L2B_LABEL = transformer.get("model_label", "BERT-small")
    for mode in transformer["modes"].values():
        if mode.get("input_mode") == "Text-only":
            L2B_TEXT_ONLY_RUN = Path(mode["run_dir"])
        elif mode.get("input_mode") == "Text+Meta":
            L2B_TEXT_META_RUN = Path(mode["run_dir"])

    summary = build_final_summary()
    slices = build_slices()
    llm = load_json(LLM_RESULTS)
    per_class = load_per_class(L2B_TEXT_META_RUN)

    preds = pd.read_csv(L2B_TEXT_META_RUN / "predictions.csv", encoding="utf-8-sig")
    thresholds_payload = load_json(L2B_TEXT_META_RUN / "thresholds.json")
    thresholds = thresholds_payload["thresholds"]
    errors = build_error_cases(preds, thresholds, n=12)

    # --- таблицы -----------------------------------------------------------
    summary.to_csv(
        eu.TABLES_DIR / "stage_04_final_summary.csv", index=False, encoding="utf-8-sig"
    )
    (eu.TABLES_DIR / "stage_04_final_summary.md").write_text(
        "# Stage 4 — финальная сводная таблица (gold_test)\n\n"
        + summary_markdown(summary)
        + "\n",
        encoding="utf-8",
    )
    per_class.to_csv(
        eu.TABLES_DIR / "best_model_per_class.csv", index=False, encoding="utf-8-sig"
    )
    (eu.TABLES_DIR / "best_model_per_class.md").write_text(
        "# Лучшая ONNX-модель Уровня 2Б — per-class F1 (gold_test)\n\n"
        f"Модель: **{L2B_LABEL} | Enriched (Text+Meta) → ONNX**.\n\n"
        + md_table(per_class)
        + "\n",
        encoding="utf-8",
    )
    errors.to_csv(
        eu.TABLES_DIR / "stage_04_error_cases_best_onnx.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (eu.TABLES_DIR / "stage_04_error_cases_best_onnx.md").write_text(
        "# Анализ ошибок — лучшая локальная модель (ONNX, gold_test)\n\n"
        + md_table(errors)
        + "\n",
        encoding="utf-8",
    )
    if len(slices):
        slices.to_csv(
            eu.TABLES_DIR / "stage_04_final_slices.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # --- графики -----------------------------------------------------------
    figure_paths = {
        "comparison": plot_model_comparison(summary),
        "ablation": plot_ablation(summary, transformer),
        "per_class": plot_per_class(per_class, L2B_LABEL),
    }
    for name, path in figure_paths.items():
        print(f"Saved figure [{name}]: {path}")

    # --- отчёт -------------------------------------------------------------
    report = build_report(summary, slices, per_class, errors, transformer, llm, figure_paths)
    report_path = eu.REPORTS_DIR / "stage_04_final_comparison.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"Saved {report_path}")

    # --- журнал и заметки ---------------------------------------------------
    scores = local_score_table(summary)
    winner = scores.iloc[0]
    update_experiment_log(summary, slices, per_class, errors, transformer, llm, winner)
    update_thesis_notes(summary, transformer, llm, winner)

    print("\n" + "=" * 100)
    print("ФИНАЛЬНАЯ СВОДКА (gold_test)")
    print("=" * 100)
    print(summary_markdown(summary))
    print("\nПобедитель для FastAPI:", winner["model"], "| composite =", f"{winner['composite']:.3f}")


if __name__ == "__main__":
    main()
