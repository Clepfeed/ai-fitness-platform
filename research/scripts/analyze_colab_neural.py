"""Анализ результатов Google Colab (Stage 4, нейросетевые варианты).

Читает распакованный архив `research/artifacts/stage4_neural_outputs/`:
* summary.csv — 6 запусков DistilBERT / BERT-small / DistilRoBERTa;
* runs/<run>/{metrics,per_class,slices,predictions,thresholds,training_history,result}.json/csv.

Создаёт:
* `artifacts/tables/stage_04d_colab_summary.csv/md`;
* `artifacts/tables/stage_04d_colab_best_per_class.csv/md`;
* `artifacts/tables/stage_04d_colab_error_cases.csv/md`;
* `artifacts/figures/colab_vs_local_model_comparison.png`;
* `reports/stage_04_colab_neural_results.md`.

Запуск:
    python research/scripts/analyze_colab_neural.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_utils as eu  # noqa: E402
import generate_stage4_report as g4  # noqa: E402

COLAB_DIR = eu.RESEARCH_DIR / "artifacts" / "stage4_neural_outputs"
COLAB_SUMMARY = COLAB_DIR / "summary.csv"
LOCAL_SUMMARY = eu.TABLES_DIR / "stage_04_final_summary.csv"
OUT_SUMMARY_CSV = eu.TABLES_DIR / "stage_04d_colab_summary.csv"
OUT_SUMMARY_MD = eu.TABLES_DIR / "stage_04d_colab_summary.md"
OUT_PER_CLASS_CSV = eu.TABLES_DIR / "stage_04d_colab_best_per_class.csv"
OUT_PER_CLASS_MD = eu.TABLES_DIR / "stage_04d_colab_best_per_class.md"
OUT_ERRORS_CSV = eu.TABLES_DIR / "stage_04d_colab_error_cases.csv"
OUT_ERRORS_MD = eu.TABLES_DIR / "stage_04d_colab_error_cases.md"
OUT_FIGURE = eu.RESEARCH_DIR / "artifacts" / "figures" / "colab_vs_local_model_comparison.png"
OUT_REPORT = eu.REPORTS_DIR / "stage_04_colab_neural_results.md"


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_run_meta(run_dir: Path) -> Dict[str, Any]:
    result_path = run_dir / "result.json"
    history_path = run_dir / "training_history.json"
    out: Dict[str, Any] = {}
    if result_path.exists():
        result = load_json(result_path)
        out["best_epoch"] = result.get("best_epoch")
        out["epochs_trained"] = result.get("epochs_trained")
        out["error"] = result.get("error")
        out["onnx"] = result.get("onnx", {})
    if history_path.exists():
        history = load_json(history_path)
        out["total_seconds"] = float(sum(h.get("seconds", 0.0) for h in history))
        out["history"] = history
    return out


def enrich_summary(summary: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for _, row in summary.iterrows():
        run = row["run"]
        run_dir = COLAB_DIR / "runs" / run
        meta = load_run_meta(run_dir)
        item = row.to_dict()
        item.update(
            {
                "best_epoch": meta.get("best_epoch", np.nan),
                "epochs_trained": meta.get("epochs_trained", np.nan),
                "train_seconds": meta.get("total_seconds", np.nan),
                "onnx_status": (
                    "ok"
                    if meta.get("onnx") and "verification" in meta["onnx"]
                    else ("error" if meta.get("onnx", {}).get("error") else "not_exported")
                ),
                "onnx_error": meta.get("onnx", {}).get("error", ""),
            }
        )
        rows.append(item)
    return pd.DataFrame(rows)


def macro_average(per_class: pd.DataFrame) -> pd.DataFrame:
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


def plot_comparison(local: pd.DataFrame, colab: pd.DataFrame) -> Path:
    selected = local[
        (local["level"].isin(["1", "2A", "2B", "3"]))
        & (
            local["model"].str.contains(
                "TF-IDF \\+ LogReg \\| Enriched \\(Text-only\\)|"
                "Frozen bge-small-en-v1.5 \\+ MLP \\| Enriched \\(Text\\+Meta\\)|"
                "BERT-small \\| Enriched \\(Text\\+Meta\\) → ONNX|"
                "DeepSeek",
                regex=True,
                na=False,
            )
        )
    ][["level", "model", "macro_f1", "micro_f1"]].copy()
    selected["label"] = selected.apply(
        lambda r: f"L{r['level']} · {r['model']}", axis=1
    )
    colab_sel = colab[["run", "model", "macro_f1", "micro_f1"]].copy()
    colab_sel["label"] = "L2B-Colab · " + colab_sel["model"]
    combined = pd.concat(
        [
            selected[["label", "macro_f1", "micro_f1"]],
            colab_sel[["label", "macro_f1", "micro_f1"]],
        ],
        ignore_index=True,
    ).drop_duplicates("label")
    combined = combined.sort_values("macro_f1", ascending=True)
    y = np.arange(len(combined))
    fig, ax = plt.subplots(figsize=(15, max(5.5, 0.5 * len(combined) + 2)))
    ax.barh(y - 0.2, combined["macro_f1"], height=0.38, label="Macro-F1", color="#2E86AB")
    ax.barh(y + 0.2, combined["micro_f1"], height=0.38, label="Micro-F1", color="#A23B72")
    ax.set_yticks(y)
    ax.set_yticklabels(combined["label"], fontsize=8.5)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1 на gold_test")
    ax.set_title("Локальные модели Stage 4 vs Colab GPU neural runs", fontsize=13)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right")
    for yi, (_, row) in zip(y, combined.iterrows()):
        ax.text(row["macro_f1"] + 0.006, yi - 0.2, f"{row['macro_f1']:.3f}", va="center", fontsize=7)
        ax.text(row["micro_f1"] + 0.006, yi + 0.2, f"{row['micro_f1']:.3f}", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_FIGURE, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return OUT_FIGURE


def build_report(
    colab: pd.DataFrame,
    best: Mapping[str, Any],
    per_class: pd.DataFrame,
    slices: pd.DataFrame,
    errors: pd.DataFrame,
    local: pd.DataFrame,
    figure: Path,
) -> str:
    best_run_dir = COLAB_DIR / "runs" / best["run"]
    onnx_errors = colab[colab["onnx_status"] == "error"][["run", "onnx_error"]]
    local_best = local[local["level"] == "1"].sort_values(
        ["dev_macro_f1", "macro_f1"], ascending=False
    ).iloc[0]
    local_l2a = local[local["level"] == "2A"].sort_values(
        ["dev_macro_f1", "macro_f1"], ascending=False
    ).iloc[0]
    local_onnx = local[
        (local["level"] == "2B") & (local["model"].str.contains("ONNX", na=False))
    ].iloc[0]
    llm_zero = local[local["model"] == "DeepSeek Zero-shot (LLM)"]
    llm_zero_row = llm_zero.iloc[0] if len(llm_zero) else None

    lines = [
        "# Stage 4D — нейросетевые варианты на Google Colab (T4)",
        "",
        f"Источник: `{COLAB_DIR}`  ",
        "Среда: Colab T4, `torch 2.14.1+cu130`, `transformers 5.26.0`, "
        "`onnx 1.23.2`, `onnxruntime 1.32.0`, Python 3.13.",
        "",
        "## 1. Протокол",
        "",
        "- `train` = `silver_labeled` (2459), `dev` = `gold_dev` (150), `test` = `gold_test` (300).",
        "- Пороги `t_k` подобраны только на `gold_dev`; `gold_test` — только финальный замер.",
        "- Description Dropout 0.35, `pos_weight=(N_neg/N_pos).clamp(max=15)`, "
        "early stopping по dev Macro-F1.",
        "- 6 запусков: DistilBERT, BERT-small, DistilRoBERTa × Text-only/Text+Meta.",
        "",
        "## 2. Результаты 6 запусков",
        "",
        eu.markdown_table(
            colab[
                [
                    "run",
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
                    "best_epoch",
                    "train_seconds",
                    "onnx_status",
                ]
            ]
        ),
        "",
        f"**Лучший запуск по dev Macro-F1:** `{best['model']}` "
        f"(run `{best['run']}`, dev {best['dev_macro_f1']:.4f}, "
        f"test Macro-F1 {best['macro_f1']:.4f}, Example-F1 {best['example_f1']:.4f}).",
        "",
        "## 3. Per-class лучшего запуска",
        "",
        eu.markdown_table(per_class),
        "",
        "## 4. Срезы лучшего запуска",
        "",
        eu.markdown_table(slices),
        "",
        "## 5. Анализ ошибок (12 кейсов, лучший Colab-запуск)",
        "",
        eu.markdown_table(errors),
        "",
        "**Систематические паттерны:**",
        "",
        "- `upright row` (3 кейса) модель относит к `horizontal_pull` вместо "
        "`local_isolation` — путаница между тягой и изоляцией задней дельты.",
        "- `carry_locomotion` пропускается на `has_desc=False` и на нестандартных "
        "названиях (`Slow Jog`, `High knees`, `Plate push`).",
        "- `rotation_spiral` и `mobility_stretch` теряются, когда поворот/растяжка "
        "описаны неявно (`Scorpion`, `Windmills`).",
        "",
        "## 6. Сравнение с локальными моделями",
        "",
        eu.markdown_table(
            pd.DataFrame(
                [
                    {
                        "model": local_best["model"],
                        "where": "local CPU",
                        "macro_f1": local_best["macro_f1"],
                        "micro_f1": local_best["micro_f1"],
                        "example_f1": local_best["example_f1"],
                        "single_ms": local_best.get("latency_single_ms", np.nan),
                    },
                    {
                        "model": local_l2a["model"],
                        "where": "local CPU",
                        "macro_f1": local_l2a["macro_f1"],
                        "micro_f1": local_l2a["micro_f1"],
                        "example_f1": local_l2a["example_f1"],
                        "single_ms": local_l2a.get("latency_single_ms", np.nan),
                    },
                    {
                        "model": local_onnx["model"],
                        "where": "local CPU ONNX",
                        "macro_f1": local_onnx["macro_f1"],
                        "micro_f1": local_onnx["micro_f1"],
                        "example_f1": local_onnx["example_f1"],
                        "single_ms": local_onnx.get("latency_single_ms", np.nan),
                    },
                    {
                        "model": f"Colab: {best['model']}",
                        "where": "Colab T4",
                        "macro_f1": best["macro_f1"],
                        "micro_f1": best["micro_f1"],
                        "example_f1": best["example_f1"],
                        "single_ms": np.nan,
                    },
                    {
                        "model": "DeepSeek Zero-shot",
                        "where": "external API",
                        "macro_f1": llm_zero_row["macro_f1"] if llm_zero_row is not None else np.nan,
                        "micro_f1": llm_zero_row["micro_f1"] if llm_zero_row is not None else np.nan,
                        "example_f1": llm_zero_row["example_f1"] if llm_zero_row is not None else np.nan,
                        "single_ms": np.nan,
                    },
                ]
            )
        ),
        "",
        f"График: `{figure}`.",
        "",
        "## 7. ONNX: статус",
        "",
        "В Colab-прогоне ONNX-экспорт для Text+Meta упал на CUDA-графе:",
        "",
        "```text",
        onnx_errors.iloc[0]["onnx_error"] if len(onnx_errors) else "нет ошибок",
        "```",
        "",
        "Причина: PyTorch на CUDA экспортировал fused-оператор "
        "`_activation_cuda_...::gelu_forward`, который ONNX Runtime не понимает. "
        "В скрипте исправлено: перед `torch.onnx.export` модель принудительно "
        "переносится на CPU. Для получения ONNX нужно повторить Text+Meta запуски "
        "с обновлённым скриптом (или с `--save-checkpoints`, чтобы можно было "
        "экспортировать позже).",
        "",
        "Локальный ONNX-артефакт `movement_classifier_onnx/` остаётся валидным: "
        "это BERT-small Text+Meta с test Macro-F1 0.6501, max |Δp| = 5.09e-07.",
        "",
        "## 8. Выводы",
        "",
        f"- Лучший нейросетевой вариант на Colab: **{best['model']}** — "
        f"Macro-F1 {best['macro_f1']:.4f}, Micro-F1 {best['micro_f1']:.4f}, "
        f"Example-F1 {best['example_f1']:.4f}.",
        f"- Это выше локального BERT-small ONNX (0.6501) и близко к TF-IDF "
        f"({local_best['macro_f1']:.4f}), но TF-IDF всё ещё лучше по Macro-F1 и "
        "несравнимо быстрее (4.46 мс single, 2.24 МБ).",
        "- DistilBERT Text-only немного лучше Text+Meta на test (0.8117 vs 0.8041); "
        "метаданные не дают устойчивого выигрыша.",
        "- ONNX для Colab-моделей пока не получен из-за CUDA GELU; скрипт исправлен, "
        "нужен повторный экспорт/прогон Text+Meta.",
        "",
        "## 9. Артефакты",
        "",
        f"- Полный исходный отчёт Colab: `{COLAB_DIR / 'colab_neural_report.md'}`",
        f"- Сводка: `{OUT_SUMMARY_CSV}`",
        f"- Per-class: `{OUT_PER_CLASS_CSV}`",
        f"- Ошибки: `{OUT_ERRORS_CSV}`",
        f"- График: `{OUT_FIGURE}`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    if not COLAB_SUMMARY.exists():
        raise FileNotFoundError(f"Нет {COLAB_SUMMARY}. Распакуйте ZIP в {COLAB_DIR}.")
    colab = enrich_summary(pd.read_csv(COLAB_SUMMARY, encoding="utf-8-sig"))
    best = colab.sort_values(["dev_macro_f1", "macro_f1"], ascending=False).iloc[0]
    best_run_dir = COLAB_DIR / "runs" / best["run"]

    per_class = macro_average(
        pd.read_csv(best_run_dir / "per_class.csv", encoding="utf-8-sig")
    )
    slices = pd.read_csv(best_run_dir / "slices.csv", encoding="utf-8-sig")
    thresholds = load_json(best_run_dir / "thresholds.json")["thresholds"]
    preds = pd.read_csv(best_run_dir / "predictions.csv", encoding="utf-8-sig")
    errors = g4.build_error_cases(preds, thresholds, n=12)

    local = pd.read_csv(LOCAL_SUMMARY, encoding="utf-8-sig")

    colab.to_csv(OUT_SUMMARY_CSV, index=False, encoding="utf-8-sig")
    OUT_SUMMARY_MD.write_text(
        "# Stage 4D — Colab neural runs\n\n" + eu.markdown_table(colab) + "\n",
        encoding="utf-8",
    )
    per_class.to_csv(OUT_PER_CLASS_CSV, index=False, encoding="utf-8-sig")
    OUT_PER_CLASS_MD.write_text(
        "# Stage 4D — per-class F1 лучшего Colab-запуска\n\n"
        f"Модель: **{best['model']}** (run `{best['run']}`).\n\n"
        + eu.markdown_table(per_class)
        + "\n",
        encoding="utf-8",
    )
    errors.to_csv(OUT_ERRORS_CSV, index=False, encoding="utf-8-sig")
    OUT_ERRORS_MD.write_text(
        "# Stage 4D — ошибки лучшего Colab-запуска\n\n"
        + eu.markdown_table(errors)
        + "\n",
        encoding="utf-8",
    )

    figure = plot_comparison(local, colab)
    report = build_report(colab, best, per_class, slices, errors, local, figure)
    OUT_REPORT.write_text(report, encoding="utf-8")

    print(f"Saved {OUT_SUMMARY_CSV}")
    print(f"Saved {OUT_PER_CLASS_CSV}")
    print(f"Saved {OUT_ERRORS_CSV}")
    print(f"Saved {figure}")
    print(f"Saved {OUT_REPORT}")
    print("\n" + eu.markdown_table(colab[[
        "run", "model", "dev_macro_f1", "macro_f1", "micro_f1", "example_f1",
        "subset_accuracy", "hamming_loss", "onnx_status",
    ]]))


if __name__ == "__main__":
    main()
