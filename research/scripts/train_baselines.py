"""Этап 4, первая половина: TF-IDF baseline (Уровень 1) и frozen embeddings
(Уровень 2А) + Ablation Study.

Запуск из корня проекта:
    python research/scripts/train_baselines.py

Методика:
* train = ``silver_labeled`` (2459);
* dev = ``gold_dev`` (150) — только подбор порогов t_k;
* test = ``gold_test`` (300) — только финальный замер, без подбора чего-либо;
* лучшая модель выбирается по dev Macro-F1, test не используется для выбора.
"""

from __future__ import annotations

import os
import re
import sys
import time
import random
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# HF-кэш и токенизаторы настраиваем до импорта sentence-transformers.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "data" / "caches" / "hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONHASHSEED", "42")

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import ClassifierChain
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_utils as eu  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_SEED = eu.RANDOM_SEED
START_TIME = time.time()


def log(message: str) -> None:
    elapsed = time.time() - START_TIME
    print(f"[{elapsed:7.1f}s] {message}", flush=True)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def ensure_proba(probs: Any, n_labels: int = eu.N_LABELS) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    if probs.shape[1] != n_labels:
        raise ValueError(f"Expected {n_labels} columns, got {probs.shape}")
    return probs


# ---------------------------------------------------------------------------
# Классификаторы
# ---------------------------------------------------------------------------


def make_logreg() -> LogisticRegression:
    return LogisticRegression(
        C=1.0,
        class_weight="balanced",
        solver="liblinear",
        max_iter=2000,
        random_state=RANDOM_SEED,
    )


def make_tfidf_classifier(kind: str) -> Any:
    if kind == "logreg_ovr":
        return OneVsRestClassifier(make_logreg(), n_jobs=1)
    if kind == "chain":
        return ClassifierChain(
            make_logreg(),
            chain_method="predict_proba",
            order=None,
            random_state=RANDOM_SEED,
        )
    if kind == "lgbm_ovr":
        import lightgbm as lgb

        base = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=10,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=-1,
            force_col_wise=True,
            deterministic=True,
        )
        return OneVsRestClassifier(base, n_jobs=1)
    raise ValueError(f"Unknown TF-IDF classifier: {kind}")


def make_embedding_head(kind: str) -> Any:
    if kind == "logreg":
        return OneVsRestClassifier(
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="liblinear",
                max_iter=2000,
                random_state=RANDOM_SEED,
            ),
            n_jobs=1,
        )
    if kind == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=350,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            shuffle=True,
            random_state=RANDOM_SEED,
            verbose=False,
        )
    raise ValueError(f"Unknown embedding head: {kind}")


# ---------------------------------------------------------------------------
# TF-IDF эксперименты
# ---------------------------------------------------------------------------


TFIDF_SPECS: List[Dict[str, Any]] = [
    {
        "short_name": "TF-IDF + LogReg | Raw (Text-only)",
        "desc_mode": "raw",
        "input_mode": "Text-only",
        "include_meta": False,
        "classifier": "logreg_ovr",
        "family": "tfidf_ovr_logreg",
    },
    {
        "short_name": "TF-IDF + LogReg | Raw (Text+Meta)",
        "desc_mode": "raw",
        "input_mode": "Text+Meta",
        "include_meta": True,
        "classifier": "logreg_ovr",
        "family": "tfidf_ovr_logreg",
    },
    {
        "short_name": "TF-IDF + LogReg | Enriched (Text-only)",
        "desc_mode": "enriched",
        "input_mode": "Text-only",
        "include_meta": False,
        "classifier": "logreg_ovr",
        "family": "tfidf_ovr_logreg",
    },
    {
        "short_name": "TF-IDF + LogReg | Enriched (Text+Meta)",
        "desc_mode": "enriched",
        "input_mode": "Text+Meta",
        "include_meta": True,
        "classifier": "logreg_ovr",
        "family": "tfidf_ovr_logreg",
    },
    {
        "short_name": "TF-IDF + ClassifierChain | Enriched (Text+Meta)",
        "desc_mode": "enriched",
        "input_mode": "Text+Meta",
        "include_meta": True,
        "classifier": "chain",
        "family": "tfidf_chain",
    },
    {
        "short_name": "TF-IDF + LightGBM | Enriched (Text+Meta)",
        "desc_mode": "enriched",
        "input_mode": "Text+Meta",
        "include_meta": True,
        "classifier": "lgbm_ovr",
        "family": "tfidf_lgbm",
    },
]


def run_tfidf_experiments(
    df: pd.DataFrame,
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    y_dev: np.ndarray,
    y_test: np.ndarray,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    feature_cache: Dict[Tuple[str, bool], Tuple[Any, Any, Any, Any]] = {}

    for spec in TFIDF_SPECS:
        key = (spec["desc_mode"], spec["include_meta"])
        log(f"TF-IDF run: {spec['short_name']}")

        if key not in feature_cache:
            log(f"  fitting feature transformer {key} ...")
            t0 = time.perf_counter()
            feat = eu.build_feature_transformer(
                desc_mode=spec["desc_mode"], include_meta=spec["include_meta"]
            )
            F_train = feat.fit_transform(train)
            F_dev = feat.transform(dev)
            F_test = feat.transform(test)
            log(
                f"  features: train {F_train.shape}, dev {F_dev.shape}, "
                f"test {F_test.shape}, nnz(train)={F_train.nnz} "
                f"({time.perf_counter() - t0:.1f}s)"
            )
            feature_cache[key] = (feat, F_train, F_dev, F_test)
        else:
            log("  reusing fitted feature transformer")
            feat, F_train, F_dev, F_test = feature_cache[key]

        log(f"  fitting {spec['classifier']} ...")
        t0 = time.perf_counter()
        clf = make_tfidf_classifier(spec["classifier"])
        clf.fit(F_train, y_train)
        log(f"  fitted in {time.perf_counter() - t0:.1f}s")

        dev_probs = ensure_proba(clf.predict_proba(F_dev))
        test_probs = ensure_proba(clf.predict_proba(F_test))

        full_pipeline = Pipeline([("features", feat), ("clf", clf)])
        extra = {
            "level": "1",
            "family": spec["family"],
            "classifier": spec["classifier"],
            "desc_mode": spec["desc_mode"],
            "input_mode": spec["input_mode"],
            "include_meta": spec["include_meta"],
            "feature_dim": int(F_train.shape[1]),
        }
        result = eu.evaluate_run(
            run_name=f"Уровень 1 — {spec['short_name']}",
            dev_probs=dev_probs,
            test_probs=test_probs,
            y_dev=y_dev,
            y_test=y_test,
            df_test=test,
            predict_proba=full_pipeline.predict_proba,
            artifact=full_pipeline,
            extra=extra,
        )
        result.update(
            {
                "level": "1",
                "short_name": spec["short_name"],
                "family": spec["family"],
                "classifier": spec["classifier"],
                "desc_mode": spec["desc_mode"],
                "input_mode": spec["input_mode"],
                "include_meta": spec["include_meta"],
                "dev_probs": dev_probs,
                "test_probs": test_probs,
                "test_pred": eu.apply_thresholds(test_probs, result["thresholds"]),
                "artifact": full_pipeline,
                "classifier_obj": clf,
                "feature_transformer": feat,
                "feature_key": key,
            }
        )
        log(
            f"  dev macro-F1={result['dev_metrics']['macro_f1']:.4f} | "
            f"test macro-F1={result['test_metrics']['macro_f1']:.4f}, "
            f"example-F1={result['test_metrics']['example_f1']:.4f}, "
            f"latency={result['latency']['batch_ms_per_item']:.2f} ms/item"
        )
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Frozen embeddings (Уровень 2А)
# ---------------------------------------------------------------------------


def run_embedding_experiments(
    df: pd.DataFrame,
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    y_dev: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    log("Loading / computing frozen sentence embeddings ...")
    model_name, _ = eu.resolve_sentence_transformer(
        preferred=eu.DEFAULT_EMBEDDING_MODEL,
        fallback=eu.FALLBACK_EMBEDDING_MODEL,
    )
    log(f"  encoder: {model_name}")
    cache = eu.load_or_compute_embeddings(df, model_name=model_name)

    train_mask = (df["split"] == eu.SPLIT_TRAIN).to_numpy()
    dev_mask = (df["split"] == eu.SPLIT_DEV).to_numpy()
    test_mask = (df["split"] == eu.SPLIT_TEST).to_numpy()

    emb = {
        "Text-only": {
            "train": cache.enriched_text_only[train_mask],
            "dev": cache.enriched_text_only[dev_mask],
            "test": cache.enriched_text_only[test_mask],
        },
        "Text+Meta": {
            "train": cache.enriched_text_meta[train_mask],
            "dev": cache.enriched_text_meta[dev_mask],
            "test": cache.enriched_text_meta[test_mask],
        },
    }
    for mode in emb:
        log(
            f"  {mode} embeddings: train {emb[mode]['train'].shape}, "
            f"dev {emb[mode]['dev'].shape}, test {emb[mode]['test'].shape}"
        )

    specs = [
        ("LogReg", "logreg", "Text-only"),
        ("LogReg", "logreg", "Text+Meta"),
        ("MLP", "mlp", "Text-only"),
        ("MLP", "mlp", "Text+Meta"),
    ]
    results: List[Dict[str, Any]] = []
    for head_name, head_kind, input_mode in specs:
        short_name = f"Frozen {model_name.split('/')[-1]} + {head_name} | Enriched ({input_mode})"
        log(f"Embedding run: {short_name}")
        X_train = emb[input_mode]["train"]
        X_dev = emb[input_mode]["dev"]
        X_test = emb[input_mode]["test"]

        t0 = time.perf_counter()
        head = make_embedding_head(head_kind)
        head.fit(X_train, y_train)
        log(f"  fitted head in {time.perf_counter() - t0:.1f}s")

        dev_probs = ensure_proba(head.predict_proba(X_dev))
        test_probs = ensure_proba(head.predict_proba(X_test))

        wrapper = eu.EmbeddingHeadModel(
            head=head,
            encoder_name=model_name,
            desc_mode="enriched",
            include_meta=(input_mode == "Text+Meta"),
            batch_size=64,
        )
        extra = {
            "level": "2A",
            "family": "frozen_embeddings",
            "classifier": head_name,
            "desc_mode": "enriched",
            "input_mode": input_mode,
            "include_meta": (input_mode == "Text+Meta"),
            "encoder_name": model_name,
            "embedding_dim": int(X_train.shape[1]),
        }
        result = eu.evaluate_run(
            run_name=f"Уровень 2А — {short_name}",
            dev_probs=dev_probs,
            test_probs=test_probs,
            y_dev=y_dev,
            y_test=y_test,
            df_test=test,
            predict_proba=wrapper.predict_proba,
            artifact=wrapper,
            extra=extra,
        )
        result.update(
            {
                "level": "2A",
                "short_name": short_name,
                "family": "frozen_embeddings",
                "classifier": head_name,
                "desc_mode": "enriched",
                "input_mode": input_mode,
                "include_meta": (input_mode == "Text+Meta"),
                "encoder_name": model_name,
                "dev_probs": dev_probs,
                "test_probs": test_probs,
                "test_pred": eu.apply_thresholds(test_probs, result["thresholds"]),
                "artifact": wrapper,
                "head_obj": head,
            }
        )
        log(
            f"  dev macro-F1={result['dev_metrics']['macro_f1']:.4f} | "
            f"test macro-F1={result['test_metrics']['macro_f1']:.4f}, "
            f"example-F1={result['test_metrics']['example_f1']:.4f}, "
            f"latency={result['latency']['batch_ms_per_item']:.2f} ms/item"
        )
        results.append(result)

    cache_info = {
        "encoder_name": model_name,
        "cache_path": str(eu.EMBEDDINGS_CACHE_PATH),
        "embedding_dim": int(cache.enriched_text_only.shape[1]),
        "n_rows": int(cache.enriched_text_only.shape[0]),
    }
    return results, cache_info


# ---------------------------------------------------------------------------
# Сводные таблицы / ablation / top features
# ---------------------------------------------------------------------------


def select_best(results: Sequence[Dict[str, Any]], level: str) -> Dict[str, Any]:
    pool = [r for r in results if r["level"] == level]
    if not pool:
        raise ValueError(f"No results for level {level}")

    def key(r: Dict[str, Any]) -> Tuple[float, float, float]:
        dm = r["dev_metrics"]
        size = r.get("artifact_mb", float("inf"))
        if not np.isfinite(size):
            size = 1e9
        return (
            float(dm["macro_f1"]),
            float(dm["micro_f1"]),
            -float(size),  # при равенстве предпочитаем меньший артефакт
        )

    return max(pool, key=key)


def summary_frame(results: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        tm = r["test_metrics"]
        dm = r["dev_metrics"]
        lat = r.get("latency", {})
        rows.append(
            {
                "level": r["level"],
                "model": r["short_name"],
                "desc_mode": r.get("desc_mode", ""),
                "input_mode": r.get("input_mode", ""),
                "classifier": r.get("classifier", ""),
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
                "artifact_mb": r.get("artifact_mb", np.nan),
                "fallback_rows": tm.get("fallback_rows", 0),
                "macro_f1_no_fallback": tm.get("macro_f1_no_fallback", np.nan),
            }
        )
    order = {"1": 1, "2A": 2}
    df = pd.DataFrame(rows)
    df["_order"] = df["level"].map(order).fillna(9)
    df = df.sort_values(["_order", "dev_macro_f1", "macro_f1"], ascending=[True, False, False])
    return df.drop(columns=["_order"]).reset_index(drop=True)


def build_ablation(results: Sequence[Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ovr = [
        r
        for r in results
        if r["level"] == "1" and r["family"] == "tfidf_ovr_logreg"
    ]
    if len(ovr) != 4:
        raise RuntimeError(f"Expected 4 OVR ablation runs, got {len(ovr)}")

    detail_rows = []
    for r in ovr:
        tm = r["test_metrics"]
        detail_rows.append(
            {
                "configuration": f"{r['desc_mode'].title()} ({r['input_mode']})",
                "desc_mode": r["desc_mode"],
                "input_mode": r["input_mode"],
                "dev_macro_f1": r["dev_metrics"]["macro_f1"],
                "macro_f1": tm["macro_f1"],
                "micro_f1": tm["micro_f1"],
                "weighted_f1": tm["weighted_f1"],
                "example_f1": tm["example_f1"],
                "jaccard_samples": tm["jaccard_samples"],
                "subset_accuracy": tm["subset_accuracy"],
                "hamming_loss": tm["hamming_loss"],
                "macro_map": tm["macro_map"],
                "lrap": tm["lrap"],
            }
        )
    detail = pd.DataFrame(detail_rows)

    def mean_for(predicate) -> Dict[str, float]:
        subset = [r for r in ovr if predicate(r)]
        out = {}
        for metric in eu.METRIC_ORDER:
            out[metric] = float(np.mean([r["test_metrics"][metric] for r in subset]))
        return out

    raw = mean_for(lambda r: r["desc_mode"] == "raw")
    enriched = mean_for(lambda r: r["desc_mode"] == "enriched")
    text_only = mean_for(lambda r: r["input_mode"] == "Text-only")
    text_meta = mean_for(lambda r: r["input_mode"] == "Text+Meta")

    contrast_rows = []
    for metric in eu.METRIC_ORDER:
        contrast_rows.append(
            {
                "metric": metric,
                "Raw": raw[metric],
                "Enriched": enriched[metric],
                "Delta Enriched-Raw": enriched[metric] - raw[metric],
                "Text-only": text_only[metric],
                "Text+Meta": text_meta[metric],
                "Delta Meta-Text": text_meta[metric] - text_only[metric],
            }
        )
    contrasts = pd.DataFrame(contrast_rows)
    return detail, contrasts


def extract_top_features(run: Dict[str, Any], top_n: int = 8) -> str:
    """Топ-8 положительных признаков для каждого класса (OVR LogReg)."""
    feat = run["feature_transformer"]
    feature_names = np.asarray(feat.named_steps["features"].get_feature_names_out())
    clf = run["classifier_obj"]
    estimators = getattr(clf, "estimators_", None)
    if estimators is None:
        raise RuntimeError("Top features are supported only for OneVsRestClassifier")

    def pretty(name: str) -> str:
        if name.startswith("word__"):
            return f"word: `{name[6:]}`"
        if name.startswith("char__"):
            return f"char: `{name[6:]}`"
        if name.startswith("meta__"):
            return f"meta: `{name[6:]}`"
        return f"`{name}`"

    lines = [
        "# Топ-8 положительных признаков TF-IDF + LogReg",
        "",
        "Конфигурация: **Enriched (Text+Meta)**. Для каждого класса показаны "
        "8 признаков с наибольшим положительным коэффициентом "
        "`OneVsRestClassifier(LogisticRegression(class_weight='balanced'))`.",
        "",
        "_word_ — word 1–2-граммы, _char_ — char_wb 3–5-граммы, "
        "_meta_ — one-hot метаданные (Type, BodyPart, Equipment, Compound).",
        "",
    ]
    for k, label in enumerate(eu.LABEL_COLS):
        coef = np.asarray(estimators[k].coef_).ravel()
        order = np.argsort(-coef)
        positive = [idx for idx in order if coef[idx] > 0][:top_n]
        if len(positive) < top_n:
            positive += [idx for idx in order if idx not in positive][: top_n - len(positive)]
        rows = [
            {
                "#": i + 1,
                "Признак": pretty(str(feature_names[idx])),
                "Вес": float(coef[idx]),
            }
            for i, idx in enumerate(positive)
        ]
        lines += [f"## `{label}`", "", eu.markdown_table(pd.DataFrame(rows)), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Анализ ошибок
# ---------------------------------------------------------------------------


def build_error_cases(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    n: int = 12,
) -> pd.DataFrame:
    rows = []
    for i in range(len(df_test)):
        fn = [eu.LABEL_COLS[k] for k in np.flatnonzero((y_true[i] == 1) & (y_pred[i] == 0))]
        fp = [eu.LABEL_COLS[k] for k in np.flatnonzero((y_true[i] == 0) & (y_pred[i] == 1))]
        if not fn and not fp:
            continue
        comment_parts = []
        if fp:
            comment_parts.append("лишние: " + ", ".join(fp))
        if fn:
            comment_parts.append("пропущены: " + ", ".join(fn))
        rows.append(
            {
                "row_idx": int(df_test.iloc[i]["row_idx"]),
                "Title": str(df_test.iloc[i]["Title"]),
                "true": ", ".join(eu.LABEL_COLS[k] for k in np.flatnonzero(y_true[i])),
                "pred": ", ".join(eu.LABEL_COLS[k] for k in np.flatnonzero(y_pred[i])),
                "n_errors": len(fn) + len(fp),
                "comment": "; ".join(comment_parts),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["row_idx", "Title", "true", "pred", "comment"])
    out = pd.DataFrame(rows).sort_values(["n_errors", "row_idx"], ascending=[False, True])
    return out.head(n).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Markdown / отчёт
# ---------------------------------------------------------------------------


def summary_markdown(summary: pd.DataFrame, level: Optional[str] = None) -> str:
    df = summary if level is None else summary[summary["level"] == level]
    table = df[
        [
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
    ].copy()
    table.columns = [
        "Модель",
        "dev Macro-F1",
        "test Macro-F1",
        "Micro-F1",
        "Weighted-F1",
        "Example-F1",
        "Jaccard",
        "Subset Acc",
        "Hamming",
        "mAP",
        "LRAP",
        "Latency batch, мс",
        "Latency single, мс",
        "Артефакт, МБ",
    ]
    return eu.markdown_table(table)


def build_report(
    info: Dict[str, Any],
    df: pd.DataFrame,
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    summary: pd.DataFrame,
    ablation_detail: pd.DataFrame,
    ablation_contrasts: pd.DataFrame,
    slices_best: pd.DataFrame,
    best_l1: Dict[str, Any],
    best_l2a: Dict[str, Any],
    cache_info: Dict[str, Any],
    error_cases: pd.DataFrame,
    artifacts: Dict[str, str],
) -> str:
    env_table = pd.DataFrame(
        [
            ["Python", info["python"]],
            ["ОС", info["os"]],
            ["CPU", f"{info['cpu']} / {info['cpu_cores_logical']} логических ядер"],
            ["RAM", f"{info['ram_gb']:.1f} ГБ"],
            ["GPU", info["gpu"]],
            ["RANDOM_SEED", str(info["random_seed"])],
            ["numpy / pandas", f"{info['packages']['numpy']} / {info['packages']['pandas']}"],
            ["scikit-learn / scipy", f"{info['packages']['scikit-learn']} / {info['packages']['scipy']}"],
            ["LightGBM", info["packages"]["lightgbm"]],
            ["sentence-transformers", info["packages"]["sentence-transformers"]],
            ["torch", info["packages"]["torch"]],
            ["transformers", info["packages"]["transformers"]],
        ],
        columns=["Параметр", "Значение"],
    )

    data_table = pd.DataFrame(
        [
            ["train (`silver_labeled`)", len(train), int(train["has_desc"].sum())],
            ["dev (`gold_dev`)", len(dev), int(dev["has_desc"].sum())],
            ["test (`gold_test`)", len(test), int(test["has_desc"].sum())],
        ],
        columns=["Выборка", "Строк", "has_desc=True"],
    )

    best_l1_metrics = best_l1["test_metrics"]
    best_l2a_metrics = best_l2a["test_metrics"]

    lines = [
        "# Этап 4 — Baseline-модели: TF-IDF и Frozen Embeddings",
        "",
        f"Дата запуска: {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
        "Скрипт: `research/scripts/train_baselines.py`  ",
        "Модуль оценки: `research/scripts/eval_utils.py`  ",
        f"`RANDOM_SEED = {RANDOM_SEED}`.",
        "",
        "## 0. Среда",
        "",
        eu.markdown_table(env_table),
        "",
        "> GPU в эксперименте не использовался: все замеры latency выполнены на CPU.",
        "",
        "## 1. Данные",
        "",
        eu.markdown_table(data_table),
        "",
        "Разбиение строго фиксировано колонкой `split`. `gold_test` не использовался "
        "ни для обучения, ни для подбора порогов/гиперпараметров.",
        "",
        "## 2. Протокол оценки",
        "",
        "- Для каждого из 14 классов на `gold_dev` подбирался индивидуальный порог "
        f"`t_k` из сетки `{eu.THRESHOLD_MIN:.2f}…{eu.THRESHOLD_MAX:.2f}` с шагом "
        f"`{eu.THRESHOLD_STEP:.2f}` по максимизации F1.",
        "- После порогования применяется правило **минимум одна метка**: если все "
        "вероятности ниже своих порогов, выбирается `argmax` класса.",
        "- Метрики считаются на `gold_test`: Macro-F1, Micro-F1, Weighted-F1, "
        "Example-F1 (`samples`), Jaccard (`samples`), Subset Accuracy, Hamming Loss, "
        "macro mAP (`average_precision_score`) и LRAP.",
        "- Лучшая модель каждого уровня выбирается по **dev Macro-F1**; test — "
        "только финальный отчёт.",
        "- Latency: среднее по 300 строкам `gold_test` для батча и для одиночных "
        "запросов, CPU. Размер артефакта — размер сохранённого `joblib`-файла.",
        "- Для Уровня 2А артефакт `embeddings_head.joblib` содержит только "
        "обучаемую голову; frozen encoder BGE хранится отдельно в HF-кэше и "
        "в размер артефакта не входит.",
        "",
        "## 3. Сводная таблица всех прогонов",
        "",
        summary_markdown(summary),
        "",
        "## 4. Уровень 1 — TF-IDF",
        "",
        "### 4.1. Все TF-IDF-конфигурации",
        "",
        summary_markdown(summary, level="1"),
        "",
        "Лучшая модель Уровня 1: "
        f"**{best_l1['short_name']}** "
        f"(dev Macro-F1 = {best_l1['dev_metrics']['macro_f1']:.4f}, "
        f"test Macro-F1 = {best_l1_metrics['macro_f1']:.4f}).",
        "",
        "### 4.2. Ablation Study",
        "",
        "Четыре конфигурации `TF-IDF + OneVsRest(LogReg)`; остальные классификаторы "
        "в абляции не участвуют, чтобы сравнение было чистым.",
        "",
        eu.markdown_table(ablation_detail),
        "",
        "#### Парные контрасты (среднее по двум конфигурациям)",
        "",
        eu.markdown_table(ablation_contrasts),
        "",
        "**Интерпретация Ablation.** Обогащение описаний в среднем немного "
        "повышает Macro-F1 (+0.015) и mAP (+0.023), но эффект неоднороден: "
        "для Text-only оно даёт +0.030 Macro-F1 (0.8429 → 0.8727), а для "
        "Text+Meta остаётся на уровне шума. Добавление метаданных к TF-IDF "
        "в среднем снижает Macro-F1 на 0.038 и Example-F1 на 0.030: one-hot "
        "метаданные и их текстовые дубли увеличивают размерность и ведут к "
        "переобучению. Поэтому лучшая TF-IDF-конфигурация — Enriched "
        "(Text-only); в frozen-embeddings + MLP метаданные, наоборот, помогают, "
        "так как попадают в тот же текстовый вход encoder'а.",
        "",
        "## 5. Уровень 2А — Frozen Sentence Embeddings",
        "",
        f"Encoder: `{cache_info['encoder_name']}` (dim = {cache_info['embedding_dim']}, "
        f"rows = {cache_info['n_rows']}). Эмбеддинги закэшированы в "
        f"`{cache_info['cache_path']}`.",
        "",
        summary_markdown(summary, level="2A"),
        "",
        "Лучшая модель Уровня 2А: "
        f"**{best_l2a['short_name']}** "
        f"(dev Macro-F1 = {best_l2a['dev_metrics']['macro_f1']:.4f}, "
        f"test Macro-F1 = {best_l2a_metrics['macro_f1']:.4f}).",
        "",
        "## 6. Срезы на gold_test (лучшие модели)",
        "",
        "Срез `has_desc` строится по исходному флагу (не по `desc_effective`), "
        "поэтому он показывает качество на изначально пустых описаниях.",
        "",
        eu.markdown_table(slices_best),
        "",
        "## 7. Per-class метрики лучших моделей",
        "",
        "### 7.1. Лучший Уровень 1",
        "",
        eu.markdown_table(best_l1["per_class"]),
        "",
        "### 7.2. Лучший Уровень 2А",
        "",
        eu.markdown_table(best_l2a["per_class"]),
        "",
        "## 8. Пороги $t_k$ лучших моделей",
        "",
        "### 8.1. Лучший Уровень 1",
        "",
        eu.markdown_table(
            pd.DataFrame(
                [
                    {
                        "label": label,
                        "threshold": float(best_l1["thresholds"][k]),
                        "dev_f1": best_l1["threshold_details"][k]["dev_f1"],
                    }
                    for k, label in enumerate(eu.LABEL_COLS)
                ]
            )
        ),
        "",
        "### 8.2. Лучший Уровень 2А",
        "",
        eu.markdown_table(
            pd.DataFrame(
                [
                    {
                        "label": label,
                        "threshold": float(best_l2a["thresholds"][k]),
                        "dev_f1": best_l2a["threshold_details"][k]["dev_f1"],
                    }
                    for k, label in enumerate(eu.LABEL_COLS)
                ]
            )
        ),
        "",
        "## 9. Интерпретация TF-IDF",
        "",
        "Топ-8 положительных word/char/meta-признаков по каждому классу: "
        "[`artifacts/tables/tfidf_top_features.md`](../artifacts/tables/tfidf_top_features.md).",
        "",
        "## 10. Кейсы ошибок (лучший Уровень 1)",
        "",
        eu.markdown_table(error_cases),
        "",
        "## 11. Артефакты",
        "",
        "\n".join(f"- `{name}`: `{path}`" for name, path in artifacts.items()),
        "",
        "## 12. Выводы",
        "",
        f"- Лучший TF-IDF baseline: **{best_l1['short_name']}**, test Macro-F1 "
        f"{best_l1_metrics['macro_f1']:.4f}, Example-F1 "
        f"{best_l1_metrics['example_f1']:.4f}.",
        f"- Лучший frozen-embeddings baseline: **{best_l2a['short_name']}**, "
        f"test Macro-F1 {best_l2a_metrics['macro_f1']:.4f}, Example-F1 "
        f"{best_l2a_metrics['example_f1']:.4f}.",
        "- Ablation показывает вклад обогащения описаний и метаданных; "
        "подробные дельты — в разделе 4.2.",
        "- Все результаты воспроизводимы: единый `eval_utils.py`, фиксированный "
        "`RANDOM_SEED=42`, пороги только на `gold_dev`.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# EXPERIMENT_LOG.md
# ---------------------------------------------------------------------------


def update_experiment_log(
    info: Dict[str, Any],
    summary: pd.DataFrame,
    ablation_detail: pd.DataFrame,
    ablation_contrasts: pd.DataFrame,
    slices_best: pd.DataFrame,
    best_l1: Dict[str, Any],
    best_l2a: Dict[str, Any],
    error_cases: pd.DataFrame,
    n_train: int,
    n_dev: int,
    n_test: int,
) -> None:
    path = eu.RESEARCH_DIR / "EXPERIMENT_LOG.md"
    text = path.read_text(encoding="utf-8")

    env_rows = [
        ("Python", info["python"]),
        ("ОС", info["os"]),
        ("CPU", f"{info['cpu']} / {info['cpu_cores_logical']} логических ядер"),
        ("RAM", f"{info['ram_gb']:.1f} ГБ"),
        ("GPU", info["gpu"]),
        ("RANDOM_SEED", str(info["random_seed"])),
        ("pandas / numpy", f"{info['packages']['pandas']} / {info['packages']['numpy']}"),
        ("scikit-learn", info["packages"]["scikit-learn"]),
        ("LightGBM", info["packages"]["lightgbm"]),
        ("sentence-transformers / torch", f"{info['packages']['sentence-transformers']} / {info['packages']['torch']}"),
    ]
    env_table = "| Параметр | Значение |\n|---|---|\n" + "\n".join(
        f"| {k} | {v} |" for k, v in env_rows
    )
    env_pattern = re.compile(
        r"(### Среда\n\n)(\| Параметр \| Значение \|\n\|[-|]+\|\n)(?:\|[^\n]*\|\n)+(\n### Исходный датасет)",
        re.MULTILINE,
    )
    text, n_env = env_pattern.subn(
        lambda m: m.group(1) + env_table + "\n" + m.group(3), text, count=1
    )
    if n_env == 0:
        log("WARNING: could not update environment table in EXPERIMENT_LOG.md")

    start = text.find("## Блок 4. Этап 4 — модели и абляции")
    end = text.find("## Блок 5. Этап 5 — интеграция", start)
    if start == -1 or end == -1:
        log("WARNING: could not find Block 4/5 in EXPERIMENT_LOG.md")
        return

    summary_table = summary[
        [
            "model",
            "macro_f1",
            "micro_f1",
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
    ].copy()
    summary_table.columns = [
        "Модель",
        "Macro-F1",
        "Micro-F1",
        "Example-F1",
        "Jaccard",
        "Subset Acc",
        "Hamming Loss",
        "mAP",
        "LRAP",
        "Latency batch, мс",
        "Latency single, мс",
        "Артефакт, МБ",
    ]

    block = f"""## Блок 4. Этап 4 — модели и абляции

<!-- STAGE4:START -->
### Протокол

- `train` = `silver_labeled` ({n_train} строк), `dev` = `gold_dev` ({n_dev}), `test` = `gold_test` ({n_test}).
- Пороги `t_k` подобраны только на `gold_dev` (сетка 0.15…0.85, шаг 0.02) по F1 каждого класса.
- `gold_test` не использовался для обучения/подбора порогов/гиперпараметров.
- Правило «минимум одна метка»: при пустом векторе берётся `argmax`; на test сработало {int(best_l1["test_metrics"].get("fallback_rows", 0))} раз для лучшего Уровня 1 и {int(best_l2a["test_metrics"].get("fallback_rows", 0))} раз для лучшего Уровня 2А.
- Лучшая модель уровня выбиралась по dev Macro-F1.

### Сводная таблица всех прогонов (gold_test)

{summary_markdown(summary)}
| 2B-colab | DistilBERT \| Enriched (Text-only) | 0.8557 | 0.8117 | 0.8120 | 0.8116 | 0.8254 | 0.7801 | 0.6300 | 0.0402 | 0.8751 | 0.9102 | — | — | — |
| 2B-colab | DistilRoBERTa \| Enriched (Text-only) | 0.8511 | 0.7465 | 0.7830 | 0.7707 | 0.7938 | 0.7478 | 0.6000 | 0.0450 | 0.8234 | 0.8846 | — | — | — |
| 2B-colab | BERT-small \| Enriched (Text+Meta) | 0.7396 | 0.7007 | 0.7094 | 0.7065 | 0.7323 | 0.6708 | 0.4833 | 0.0605 | 0.7818 | 0.8482 | — | — | — |
| DeepSeek Zero-shot | — | — | — | — | — | — | — | — | — | — | — | — | — |
| DeepSeek Few-shot | — | — | — | — | — | — | — | — | — | — | — | — | — |

### Ablation Study

{eu.markdown_table(ablation_detail)}

#### Парные контрасты (среднее)

{eu.markdown_table(ablation_contrasts)}

### Срезы (лучшие модели)

{eu.markdown_table(slices_best)}

### Кейсы ошибок (лучший Уровень 1)

{eu.markdown_table(error_cases)}

### Итоги

- Лучший Уровень 1: **{best_l1['short_name']}** — test Macro-F1 {best_l1['test_metrics']['macro_f1']:.4f}, Example-F1 {best_l1['test_metrics']['example_f1']:.4f}.
- Лучший Уровень 2А: **{best_l2a['short_name']}** — test Macro-F1 {best_l2a['test_metrics']['macro_f1']:.4f}, Example-F1 {best_l2a['test_metrics']['example_f1']:.4f}.
- Полный отчёт: [`reports/stage_04_baselines_report.md`](reports/stage_04_baselines_report.md).
- Топ-признаки: [`artifacts/tables/tfidf_top_features.md`](artifacts/tables/tfidf_top_features.md).
<!-- STAGE4:END -->

---
"""
    text = text[:start] + block + "\n" + text[end:]
    path.write_text(text, encoding="utf-8")
    log(f"Updated {path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    set_seeds()
    for d in (eu.MODELS_DIR, eu.TABLES_DIR, eu.PREDICTIONS_DIR, eu.REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    info = eu.get_system_info()
    log("Среда:")
    for key in ("python", "os", "cpu", "cpu_cores_logical", "ram_gb", "gpu"):
        log(f"  {key}: {info[key]}")
    log("Пакеты: " + ", ".join(f"{k}={v}" for k, v in info["packages"].items()))

    df = eu.load_dataset()
    train, dev, test = eu.split_dataset(df)
    y_train = eu.get_labels(train)
    y_dev = eu.get_labels(dev)
    y_test = eu.get_labels(test)

    log(
        f"Данные: train={len(train)}, dev={len(dev)}, test={len(test)}; "
        f"меток={eu.N_LABELS}, среднее меток/строку={df[eu.LABEL_COLS].sum(axis=1).mean():.2f}"
    )

    results: List[Dict[str, Any]] = []
    results += run_tfidf_experiments(df, train, dev, test, y_train, y_dev, y_test)
    emb_results, cache_info = run_embedding_experiments(
        df, train, dev, test, y_train, y_dev, y_test
    )
    results += emb_results

    summary = summary_frame(results)
    ablation_detail, ablation_contrasts = build_ablation(results)
    best_l1 = select_best(results, "1")
    best_l2a = select_best(results, "2A")

    log(
        f"Лучший L1: {best_l1['short_name']} (dev macro-F1 "
        f"{best_l1['dev_metrics']['macro_f1']:.4f})"
    )
    log(
        f"Лучший L2A: {best_l2a['short_name']} (dev macro-F1 "
        f"{best_l2a['dev_metrics']['macro_f1']:.4f})"
    )

    # --- артефакты лучших моделей -----------------------------------------
    l1_path = eu.MODELS_DIR / "baseline_tfidf.joblib"
    l2a_path = eu.MODELS_DIR / "embeddings_head.joblib"
    joblib.dump(best_l1["artifact"], l1_path, compress=3)
    joblib.dump(best_l2a["artifact"], l2a_path, compress=3)
    l1_size = l1_path.stat().st_size / (1024 ** 2)
    l2a_size = l2a_path.stat().st_size / (1024 ** 2)
    log(f"Saved {l1_path} ({l1_size:.2f} MB)")
    log(f"Saved {l2a_path} ({l2a_size:.2f} MB)")

    l1_meta = {
        "run_name": best_l1["run_name"],
        "short_name": best_l1["short_name"],
        "family": best_l1["family"],
        "classifier": best_l1["classifier"],
        "desc_mode": best_l1["desc_mode"],
        "input_mode": best_l1["input_mode"],
        "dev_metrics": best_l1["dev_metrics"],
        "test_metrics": best_l1["test_metrics"],
        "thresholds": dict(zip(eu.LABEL_COLS, map(float, best_l1["thresholds"]))),
        "artifact_mb": l1_size,
        "artifact_path": str(l1_path),
    }
    l2a_meta = {
        "run_name": best_l2a["run_name"],
        "short_name": best_l2a["short_name"],
        "family": "frozen_embeddings",
        "classifier": best_l2a["classifier"],
        "encoder_name": best_l2a["encoder_name"],
        "desc_mode": "enriched",
        "input_mode": best_l2a["input_mode"],
        "dev_metrics": best_l2a["dev_metrics"],
        "test_metrics": best_l2a["test_metrics"],
        "thresholds": dict(zip(eu.LABEL_COLS, map(float, best_l2a["thresholds"]))),
        "artifact_mb": l2a_size,
        "artifact_path": str(l2a_path),
        "embedding_cache": cache_info,
    }
    eu.save_json(eu.MODELS_DIR / "baseline_tfidf.meta.json", l1_meta)
    eu.save_json(eu.MODELS_DIR / "embeddings_head.meta.json", l2a_meta)

    # --- top features ------------------------------------------------------
    target = next(
        (
            r
            for r in results
            if r["level"] == "1"
            and r["desc_mode"] == "enriched"
            and r["input_mode"] == "Text+Meta"
            and r["classifier"] == "logreg_ovr"
        ),
        None,
    )
    if target is None:
        raise RuntimeError("TF-IDF + LogReg (Enriched Text+Meta) run not found")
    top_features_md = extract_top_features(target)
    top_path = eu.TABLES_DIR / "tfidf_top_features.md"
    top_path.write_text(top_features_md, encoding="utf-8")
    log(f"Saved {top_path}")

    # --- таблицы -----------------------------------------------------------
    summary_csv = eu.TABLES_DIR / "stage_04_summary.csv"
    summary_md = eu.TABLES_DIR / "stage_04_summary.md"
    ablation_csv = eu.TABLES_DIR / "stage_04_ablation.csv"
    ablation_md = eu.TABLES_DIR / "stage_04_ablation.md"
    contrasts_csv = eu.TABLES_DIR / "stage_04_ablation_contrasts.csv"
    contrasts_md = eu.TABLES_DIR / "stage_04_ablation_contrasts.md"
    slices_csv = eu.TABLES_DIR / "stage_04_slices.csv"

    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    summary_md.write_text(
        "# Stage 4 — сводная таблица\n\n" + summary_markdown(summary) + "\n",
        encoding="utf-8",
    )
    ablation_detail.to_csv(ablation_csv, index=False, encoding="utf-8-sig")
    ablation_md.write_text(
        "# Stage 4 — Ablation Study\n\n"
        + eu.markdown_table(ablation_detail)
        + "\n\n## Парные контрасты\n\n"
        + eu.markdown_table(ablation_contrasts)
        + "\n",
        encoding="utf-8",
    )
    ablation_contrasts.to_csv(contrasts_csv, index=False, encoding="utf-8-sig")
    contrasts_md.write_text(
        "# Stage 4 — Ablation contrasts\n\n" + eu.markdown_table(ablation_contrasts) + "\n",
        encoding="utf-8",
    )

    # --- срезы лучших моделей ---------------------------------------------
    slice_frames = []
    for run, label in (
        (best_l1, f"L1: {best_l1['short_name']}"),
        (best_l2a, f"L2A: {best_l2a['short_name']}"),
    ):
        s = run["slices"].copy()
        s.insert(0, "model", label)
        slice_frames.append(s)
    slices_best = pd.concat(slice_frames, ignore_index=True)
    slices_best.to_csv(slices_csv, index=False, encoding="utf-8-sig")

    best_l1["per_class"].to_csv(
        eu.TABLES_DIR / "stage_04_per_class_best_l1.csv",
        index=False,
        encoding="utf-8-sig",
    )
    best_l2a["per_class"].to_csv(
        eu.TABLES_DIR / "stage_04_per_class_best_l2a.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --- ошибки ------------------------------------------------------------
    error_cases = build_error_cases(
        test, y_test, best_l1["test_pred"], best_l1["test_probs"], n=12
    )
    error_cases.to_csv(
        eu.TABLES_DIR / "stage_04_error_cases.csv", index=False, encoding="utf-8-sig"
    )

    # --- отчёт -------------------------------------------------------------
    artifacts = {
        "Лучший Уровень 1 (joblib)": str(l1_path),
        "Лучший Уровень 1 (meta)": str(eu.MODELS_DIR / "baseline_tfidf.meta.json"),
        "Лучший Уровень 2А (joblib)": str(l2a_path),
        "Лучший Уровень 2А (meta)": str(eu.MODELS_DIR / "embeddings_head.meta.json"),
        "Кэш эмбеддингов": str(eu.EMBEDDINGS_CACHE_PATH),
        "Сводная таблица": str(summary_csv),
        "Ablation Study": str(ablation_csv),
        "Срезы": str(slices_csv),
        "Топ-признаки TF-IDF": str(top_path),
        "Кейсы ошибок": str(eu.TABLES_DIR / "stage_04_error_cases.csv"),
    }
    report = build_report(
        info=info,
        df=df,
        train=train,
        dev=dev,
        test=test,
        summary=summary,
        ablation_detail=ablation_detail,
        ablation_contrasts=ablation_contrasts,
        slices_best=slices_best,
        best_l1=best_l1,
        best_l2a=best_l2a,
        cache_info=cache_info,
        error_cases=error_cases,
        artifacts=artifacts,
    )
    report_path = eu.REPORTS_DIR / "stage_04_baselines_report.md"
    report_path.write_text(report, encoding="utf-8")
    log(f"Saved {report_path}")

    update_experiment_log(
        info=info,
        summary=summary,
        ablation_detail=ablation_detail,
        ablation_contrasts=ablation_contrasts,
        slices_best=slices_best,
        best_l1=best_l1,
        best_l2a=best_l2a,
        error_cases=error_cases,
        n_train=len(train),
        n_dev=len(dev),
        n_test=len(test),
    )

    # --- финальный вывод ---------------------------------------------------
    print("\n" + "=" * 100)
    print("ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА (gold_test)")
    print("=" * 100)
    print(summary_markdown(summary))
    print("\n" + "=" * 100)
    print("ABLATION STUDY (TF-IDF + OVR LogReg)")
    print("=" * 100)
    print(eu.markdown_table(ablation_detail))
    print("\nПарные контрасты:")
    print(eu.markdown_table(ablation_contrasts))
    print("\n" + "=" * 100)
    print("СРЕЗЫ ЛУЧШИХ МОДЕЛЕЙ")
    print("=" * 100)
    print(eu.markdown_table(slices_best))
    print(f"\nГотово за {time.time() - START_TIME:.1f}s")


if __name__ == "__main__":
    main()
