"""Единый модуль оценки multi-label моделей Этапа 4.

Модуль намеренно не зависит от конкретной модели: все модели (TF-IDF,
frozen embeddings, будущие DeBERTa/DeepSeek) обязаны считать метрики,
пороги и срезы через этот файл, чтобы результаты были сопоставимы.

Ключевые методические правила:
* пороги ``t_k`` подбираются ТОЛЬКО на ``gold_dev`` по F1 для каждого класса;
* ``gold_test`` используется только для финального замера;
* после порогования применяется правило «минимум одна метка» (argmax fallback);
* все метрики и срезы считаются на ``gold_test``.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    jaccard_score,
    label_ranking_average_precision_score,
    precision_recall_fscore_support,
)
from sklearn.base import BaseEstimator

# ---------------------------------------------------------------------------
# Пути и константы
# ---------------------------------------------------------------------------

RANDOM_SEED = 42

SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = SCRIPT_DIR.parent
PROJECT_DIR = RESEARCH_DIR.parent

DATASET_PATH = RESEARCH_DIR / "data" / "processed" / "all_exercises_labeled.csv"
CACHE_DIR = RESEARCH_DIR / "data" / "caches"
MODELS_DIR = RESEARCH_DIR / "artifacts" / "models"
TABLES_DIR = RESEARCH_DIR / "artifacts" / "tables"
PREDICTIONS_DIR = RESEARCH_DIR / "artifacts" / "predictions"
REPORTS_DIR = RESEARCH_DIR / "reports"
EMBEDDINGS_CACHE_PATH = CACHE_DIR / "embeddings_cache.npz"
HF_CACHE_DIR = CACHE_DIR / "hf_cache"

LABEL_COLS: List[str] = [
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
N_LABELS = len(LABEL_COLS)

SPLIT_TRAIN = "silver_labeled"
SPLIT_DEV = "gold_dev"
SPLIT_TEST = "gold_test"

THRESHOLD_MIN = 0.15
THRESHOLD_MAX = 0.85
THRESHOLD_STEP = 0.02
THRESHOLD_GRID = np.round(
    np.arange(THRESHOLD_MIN, THRESHOLD_MAX + 1e-9, THRESHOLD_STEP), 2
)
MIN_ONE_LABEL = True

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
FALLBACK_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DESC_MODES = ("raw", "enriched")

# ---------------------------------------------------------------------------
# Данные и входные тексты
# ---------------------------------------------------------------------------


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).strip()


def load_dataset(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Загружает и валидирует единый размеченный датасет."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    required = {
        "split",
        "row_idx",
        "Title",
        "Desc",
        "desc_effective",
        "has_desc",
        "Type",
        "BodyPart",
        "Equipment",
        "Is_Compound",
        *LABEL_COLS,
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    unexpected = set(df["split"].unique()) - {SPLIT_TRAIN, SPLIT_DEV, SPLIT_TEST}
    if unexpected:
        raise ValueError(f"Unexpected split values: {sorted(unexpected)}")
    return df


def split_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Возвращает train/dev/test строго по колонке ``split``."""
    train = df[df["split"] == SPLIT_TRAIN].copy()
    dev = df[df["split"] == SPLIT_DEV].copy()
    test = df[df["split"] == SPLIT_TEST].copy()
    if len(train) == 0 or len(dev) == 0 or len(test) == 0:
        raise ValueError("One of the splits is empty")
    return train, dev, test


def get_labels(df: pd.DataFrame) -> np.ndarray:
    """Матрица меток (n_samples, 14) типа int8."""
    return df[LABEL_COLS].to_numpy(dtype=np.int8)


def build_texts(
    df: pd.DataFrame,
    desc_mode: str = "enriched",
    include_meta: bool = False,
) -> List[str]:
    """Формирует входные строки для Text-only / Text+Meta.

    Parameters
    ----------
    desc_mode:
        ``raw`` — используется исходный ``Desc``;
        ``enriched`` — используется ``desc_effective`` (оригинал + обогащение).
    include_meta:
        Если True — формат
        ``Title: ... | Type: ... | BodyPart: ... | Equipment: ... | Compound: Yes/No | Description: ...``;
        иначе — ``Title + ". " + text`` (или только ``Title``, если текста нет).
    """
    if desc_mode not in DESC_MODES:
        raise ValueError(f"desc_mode must be one of {DESC_MODES}, got {desc_mode!r}")

    desc_col = "Desc" if desc_mode == "raw" else "desc_effective"
    texts: List[str] = []
    for _, row in df.iterrows():
        title = _clean(row.get("Title"))
        text = _clean(row.get(desc_col))
        if include_meta:
            compound = "Yes" if int(row.get("Is_Compound", 0)) == 1 else "No"
            texts.append(
                f"Title: {title} | Type: {_clean(row.get('Type'))} | "
                f"BodyPart: {_clean(row.get('BodyPart'))} | "
                f"Equipment: {_clean(row.get('Equipment'))} | "
                f"Compound: {compound} | Description: {text}"
            )
        else:
            texts.append(f"{title}. {text}" if text else title)
    return texts


def text_frame(
    df: pd.DataFrame,
    desc_mode: str = "enriched",
    include_meta: bool = False,
) -> pd.DataFrame:
    """DataFrame для ``ColumnTransformer``: колонка ``text`` + метаданные."""
    out = pd.DataFrame(index=df.index)
    out["text"] = build_texts(df, desc_mode=desc_mode, include_meta=include_meta)
    if include_meta:
        out["Type"] = df["Type"].fillna("unknown").astype(str)
        out["BodyPart"] = df["BodyPart"].fillna("unknown").astype(str)
        out["Equipment"] = df["Equipment"].fillna("unknown").astype(str)
        out["Compound"] = np.where(
            df["Is_Compound"].fillna(0).astype(int).to_numpy() == 1, "Yes", "No"
        )
    return out


META_COLUMNS = ["Type", "BodyPart", "Equipment", "Compound"]


def build_feature_transformer(desc_mode: str = "enriched", include_meta: bool = False):
    """TF-IDF word + char_wb (+ OneHotEncoder метаданных) как sklearn-трансформер.

    Возвращает ``Pipeline``, который принимает исходный DataFrame упражнений
    (колонки ``Title``, ``Desc``/``desc_effective``, ``Type``, ...) и выдаёт
    разреженную матрицу признаков.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

    prepare = FunctionTransformer(
        text_frame,
        kw_args={"desc_mode": desc_mode, "include_meta": include_meta},
        validate=False,
    )

    transformers = [
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=10_000,
                sublinear_tf=True,
                strip_accents="unicode",
                lowercase=True,
                dtype=np.float32,
            ),
            "text",
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=15_000,
                sublinear_tf=True,
                lowercase=True,
                dtype=np.float32,
            ),
            "text",
        ),
    ]
    if include_meta:
        transformers.append(
            (
                "meta",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                META_COLUMNS,
            )
        )

    features = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )
    return Pipeline([("prepare", prepare), ("features", features)])


# ---------------------------------------------------------------------------
# Порогование и предсказания
# ---------------------------------------------------------------------------


def tune_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    grid: Sequence[float] = THRESHOLD_GRID,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Подбирает индивидуальный порог для каждого класса на gold_dev.

    Для каждого класса выбирается порог, максимизирующий F1. При равенстве
    F1 берётся медиана всех оптимальных порогов — это устойчивее, чем
    произвольный первый/последний порог сетки.
    """
    y_true = np.asarray(y_true, dtype=np.int8)
    probs = np.asarray(probs, dtype=np.float64)
    if y_true.shape != probs.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape}, probs {probs.shape}")

    thresholds = np.zeros(N_LABELS, dtype=np.float64)
    details: List[Dict[str, Any]] = []
    for k, label in enumerate(LABEL_COLS):
        scores = np.array(
            [
                f1_score(y_true[:, k], (probs[:, k] >= t).astype(np.int8), zero_division=0)
                for t in grid
            ],
            dtype=np.float64,
        )
        best = float(np.max(scores))
        best_thresholds = np.asarray(grid, dtype=np.float64)[np.isclose(scores, best)]
        threshold = float(np.median(best_thresholds))
        thresholds[k] = threshold
        details.append(
            {
                "label": label,
                "threshold": threshold,
                "dev_f1": best,
                "positive_support": int(y_true[:, k].sum()),
                "n_optimal_thresholds": int(len(best_thresholds)),
            }
        )
    return thresholds, details


def apply_thresholds(
    probs: np.ndarray,
    thresholds: np.ndarray,
    min_one_label: bool = MIN_ONE_LABEL,
) -> np.ndarray:
    """Порогует вероятности и при необходимости гарантирует минимум 1 метку."""
    probs = np.asarray(probs, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    pred = (probs >= thresholds).astype(np.int8)
    if min_one_label:
        empty = pred.sum(axis=1) == 0
        if np.any(empty):
            pred[empty, np.argmax(probs[empty], axis=1)] = 1
    return pred


def count_fallback_rows(probs: np.ndarray, thresholds: np.ndarray) -> int:
    """Сколько строк получили бы пустой вектор без правила «минимум 1 метка»."""
    return int(((np.asarray(probs) >= np.asarray(thresholds)).sum(axis=1) == 0).sum())


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Считает полный набор метрик для multi-label задачи."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = np.asarray(y_pred, dtype=np.int8)

    metrics: Dict[str, float] = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "example_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "jaccard_samples": float(
            jaccard_score(y_true, y_pred, average="samples", zero_division=0)
        ),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
    }

    if probs is not None:
        probs = np.asarray(probs, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metrics["macro_map"] = float(
                average_precision_score(y_true, probs, average="macro")
            )
            metrics["lrap"] = float(
                label_ranking_average_precision_score(y_true, probs)
            )
    else:
        metrics["macro_map"] = float("nan")
        metrics["lrap"] = float("nan")

    return metrics


def per_class_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray] = None,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Precision/Recall/F1/support/AP по каждому из 14 классов."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = np.asarray(y_pred, dtype=np.int8)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=list(range(N_LABELS))
    )

    rows = []
    for k, label in enumerate(LABEL_COLS):
        ap = float("nan")
        if probs is not None and support[k] > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ap = float(average_precision_score(y_true[:, k], probs[:, k]))
        rows.append(
            {
                "label": label,
                "precision": float(precision[k]),
                "recall": float(recall[k]),
                "f1": float(f1[k]),
                "support": int(support[k]),
                "predicted": int(y_pred[:, k].sum()),
                "ap": ap,
                "threshold": float(thresholds[k]) if thresholds is not None else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def slice_masks(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Маски срезов на gold_test (по исходному флагу has_desc)."""
    has_desc = df["has_desc"].astype(bool).to_numpy()
    compound = df["Is_Compound"].astype(int).to_numpy()
    return {
        "has_desc=True": has_desc,
        "has_desc=False": ~has_desc,
        "Is_Compound=1": compound == 1,
        "Is_Compound=0": compound == 0,
    }


def slice_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Метрики по срезам has_desc / Is_Compound."""
    rows = []
    for name, mask in slice_masks(df).items():
        n = int(mask.sum())
        if n == 0:
            continue
        m = compute_metrics(y_true[mask], y_pred[mask], None if probs is None else probs[mask])
        m.update({"slice": name, "n": n})
        rows.append(m)
    ordered = ["slice", "n", *METRIC_ORDER]
    return pd.DataFrame(rows)[ordered]


METRIC_ORDER = [
    "macro_f1",
    "micro_f1",
    "weighted_f1",
    "example_f1",
    "jaccard_samples",
    "subset_accuracy",
    "hamming_loss",
    "macro_map",
    "lrap",
]


# ---------------------------------------------------------------------------
# Latency и размер артефакта
# ---------------------------------------------------------------------------


def measure_latency(
    predict_proba: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    n_single: Optional[int] = None,
    warmup: int = 3,
) -> Dict[str, float]:
    """Замер latency на CPU: батч и по одной строке.

    Returns
    -------
    dict with ``batch_ms_per_item``, ``single_ms_per_item``, ``batch_total_ms``,
    ``single_total_ms``, ``n_items``.
    """
    n = len(X)
    if n == 0:
        return {
            "batch_ms_per_item": float("nan"),
            "single_ms_per_item": float("nan"),
            "batch_total_ms": float("nan"),
            "single_total_ms": float("nan"),
            "n_items": 0,
        }

    for i in range(min(warmup, n)):
        predict_proba(X.iloc[[i]])

    t0 = time.perf_counter()
    predict_proba(X)
    batch_total = (time.perf_counter() - t0) * 1000.0

    single_n = n if n_single is None else min(n_single, n)
    t0 = time.perf_counter()
    for i in range(single_n):
        predict_proba(X.iloc[[i]])
    single_total = (time.perf_counter() - t0) * 1000.0

    return {
        "batch_ms_per_item": batch_total / n,
        "single_ms_per_item": single_total / single_n,
        "batch_total_ms": batch_total,
        "single_total_ms": single_total,
        "n_items": n,
    }


def artifact_size_mb(obj: Any, path: Optional[Path] = None, compress: int = 3) -> float:
    """Размер сохранённого joblib-артефакта в МБ."""
    cleanup = False
    if path is None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".joblib", dir=str(MODELS_DIR))
        os.close(fd)
        path = Path(tmp)
        cleanup = True
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=compress)
    size = path.stat().st_size / (1024.0 * 1024.0)
    if cleanup:
        path.unlink(missing_ok=True)
    return float(size)


# ---------------------------------------------------------------------------
# Сохранение предсказаний и отчётов
# ---------------------------------------------------------------------------


def slugify(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value.strip())
    return re.sub(r"_+", "_", value).strip("_").lower()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=_json_default)


def load_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def markdown_table(df: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    """Markdown-таблица без зависимости от tabulate (стабильный формат)."""
    def fmt(value: Any) -> str:
        if isinstance(value, float):
            if np.isnan(value):
                return "—"
            return float_format.format(value)
        if isinstance(value, (np.floating,)):
            return float_format.format(float(value))
        if isinstance(value, (np.integer,)):
            return str(int(value))
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def _metrics_markdown(metrics: Mapping[str, Any], title: str = "Метрики") -> str:
    rows = [
        {"metric": key, "value": metrics.get(key, float("nan"))}
        for key in METRIC_ORDER + ["fallback_rows", "n"]
        if key in metrics
    ]
    return f"### {title}\n\n{markdown_table(pd.DataFrame(rows))}\n"


def save_prediction_artifacts(
    run_name: str,
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    metrics: Mapping[str, Any],
    per_class: pd.DataFrame,
    slices: pd.DataFrame,
    extra: Optional[Mapping[str, Any]] = None,
    out_dir: Path = PREDICTIONS_DIR,
) -> Path:
    """Сохраняет probs/preds/true/пороги/метрики/per-class/отчёт одного прогона."""
    run_dir = Path(out_dir) / slugify(run_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    y_pred = apply_thresholds(probs, thresholds)
    np.save(run_dir / "test_probs.npy", np.asarray(probs, dtype=np.float32))
    np.save(run_dir / "test_pred.npy", y_pred)
    np.save(run_dir / "test_true.npy", np.asarray(y_true, dtype=np.int8))
    np.save(run_dir / "thresholds.npy", np.asarray(thresholds, dtype=np.float32))

    threshold_payload = {
        "run_name": run_name,
        "thresholds": dict(zip(LABEL_COLS, map(float, thresholds))),
        "grid": {
            "min": THRESHOLD_MIN,
            "max": THRESHOLD_MAX,
            "step": THRESHOLD_STEP,
        },
        "min_one_label": MIN_ONE_LABEL,
    }
    save_json(run_dir / "thresholds.json", threshold_payload)
    save_json(run_dir / "metrics.json", dict(metrics))
    per_class.to_csv(run_dir / "per_class.csv", index=False, encoding="utf-8-sig")
    slices.to_csv(run_dir / "slices.csv", index=False, encoding="utf-8-sig")

    pred_rows = pd.DataFrame(
        {
            "row_idx": df_test["row_idx"].to_numpy(),
            "Title": df_test["Title"].to_numpy(),
            "has_desc": df_test["has_desc"].to_numpy(),
            "Is_Compound": df_test["Is_Compound"].to_numpy(),
            "true_labels": [";".join(LABEL_COLS[k] for k in np.flatnonzero(y_true[i])) for i in range(len(y_true))],
            "pred_labels": [";".join(LABEL_COLS[k] for k in np.flatnonzero(y_pred[i])) for i in range(len(y_pred))],
        }
    )
    for k, label in enumerate(LABEL_COLS):
        pred_rows[f"prob_{label}"] = np.asarray(probs[:, k], dtype=np.float32)
    pred_rows.to_csv(run_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    report = [
        f"# {run_name}",
        "",
        "> Отчёт сгенерирован `research/scripts/eval_utils.py`. "
        "Пороги подобраны на `gold_dev`, метрики — на `gold_test`.",
        "",
        _metrics_markdown(metrics, "Метрики (gold_test)"),
        "",
        "### Per-class (gold_test)",
        "",
        markdown_table(per_class),
        "",
        "### Срезы (gold_test)",
        "",
        markdown_table(slices),
        "",
    ]
    if extra:
        report += ["### Дополнительно", "", "```json", json.dumps(extra, ensure_ascii=False, indent=2, default=_json_default), "```", ""]
    (run_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------------------
# Обёртка embedding-модели (head + ленивый encoder)
# ---------------------------------------------------------------------------

_ENCODER_CACHE: Dict[str, Any] = {}


def get_sentence_transformer(model_name: str, device: str = "cpu") -> Any:
    """Ленивая загрузка SentenceTransformer с кэшем в памяти."""
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if model_name not in _ENCODER_CACHE:
        from sentence_transformers import SentenceTransformer

        _ENCODER_CACHE[model_name] = SentenceTransformer(model_name, device=device)
    return _ENCODER_CACHE[model_name]


def resolve_sentence_transformer(
    preferred: str = DEFAULT_EMBEDDING_MODEL,
    fallback: str = FALLBACK_EMBEDDING_MODEL,
    device: str = "cpu",
) -> Tuple[str, Any]:
    """Пробует preferred, при ошибке — fallback. Возвращает (name, model)."""
    errors = []
    for name in (preferred, fallback):
        try:
            model = get_sentence_transformer(name, device=device)
            return name, model
        except Exception as exc:  # pragma: no cover - зависит от сети/окружения
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Не удалось загрузить ни одну sentence-transformer модель:\n" + "\n".join(errors))


class EmbeddingHeadModel(BaseEstimator):
    """Fitted head поверх frozen embeddings + ленивый encoder.

    Артефакт содержит только head и имя encoder'а; сам encoder подгружается
    из HF-кэша при первом ``predict_proba``. Это позволяет хранить
    ``embeddings_head.joblib`` размером в единицы МБ.
    """

    def __init__(
        self,
        head: Any = None,
        encoder_name: str = DEFAULT_EMBEDDING_MODEL,
        desc_mode: str = "enriched",
        include_meta: bool = True,
        batch_size: int = 64,
    ):
        self.head = head
        self.encoder_name = encoder_name
        self.desc_mode = desc_mode
        self.include_meta = include_meta
        self.batch_size = batch_size

    def _embed(self, X: pd.DataFrame) -> np.ndarray:
        texts = build_texts(X, desc_mode=self.desc_mode, include_meta=self.include_meta)
        model = get_sentence_transformer(self.encoder_name)
        return np.asarray(
            model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.head is None:
            raise RuntimeError("EmbeddingHeadModel.head is not set")
        return np.asarray(self.head.predict_proba(self._embed(X)), dtype=np.float64)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(np.int8)


# ---------------------------------------------------------------------------
# Кэш embeddings
# ---------------------------------------------------------------------------

def _texts_hash(texts: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:20]


@dataclass
class EmbeddingCache:
    row_idx: np.ndarray
    model_name: str
    enriched_text_only: np.ndarray
    enriched_text_meta: np.ndarray
    hash_text_only: str
    hash_text_meta: str


def load_or_compute_embeddings(
    df: pd.DataFrame,
    model_name: str,
    cache_path: Path = EMBEDDINGS_CACHE_PATH,
    force: bool = False,
    batch_size: int = 64,
    verbose: bool = True,
) -> EmbeddingCache:
    """Считает/загружает embeddings для Enriched Text-only и Text+Meta.

    Кэш привязан к ``row_idx``, имени модели и хэшу текстов. Если что-то
    не совпало — embeddings пересчитываются.
    """
    cache_path = Path(cache_path)
    texts_to = build_texts(df, desc_mode="enriched", include_meta=False)
    texts_tm = build_texts(df, desc_mode="enriched", include_meta=True)
    hash_to = _texts_hash(texts_to)
    hash_tm = _texts_hash(texts_tm)
    row_idx = df["row_idx"].to_numpy(dtype=np.int64)

    if cache_path.exists() and not force:
        try:
            data = np.load(cache_path, allow_pickle=False)
            cached_model = str(data["model_name"].item())
            cached_row_idx = data["row_idx"].astype(np.int64)
            cached_hash_to = str(data["hash_text_only"].item())
            cached_hash_tm = str(data["hash_text_meta"].item())
            if (
                cached_model == model_name
                and np.array_equal(cached_row_idx, row_idx)
                and cached_hash_to == hash_to
                and cached_hash_tm == hash_tm
            ):
                if verbose:
                    print(f"[embeddings] cache hit: {cache_path}")
                return EmbeddingCache(
                    row_idx=cached_row_idx,
                    model_name=cached_model,
                    enriched_text_only=data["enriched_text_only"].astype(np.float32),
                    enriched_text_meta=data["enriched_text_meta"].astype(np.float32),
                    hash_text_only=cached_hash_to,
                    hash_text_meta=cached_hash_tm,
                )
            if verbose:
                print("[embeddings] cache exists but metadata mismatch — recomputing")
        except Exception as exc:
            if verbose:
                print(f"[embeddings] cache read failed ({exc}) — recomputing")

    if verbose:
        print(f"[embeddings] encoding {len(df)} rows x 2 modes with {model_name} ...")
    model = get_sentence_transformer(model_name)

    def encode(texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            model.encode(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=verbose,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )

    emb_to = encode(texts_to)
    emb_tm = encode(texts_tm)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        row_idx=row_idx,
        model_name=np.array(model_name),
        enriched_text_only=emb_to,
        enriched_text_meta=emb_tm,
        hash_text_only=np.array(hash_to),
        hash_text_meta=np.array(hash_tm),
    )
    if verbose:
        print(f"[embeddings] saved: {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)")
    return EmbeddingCache(
        row_idx=row_idx,
        model_name=model_name,
        enriched_text_only=emb_to,
        enriched_text_meta=emb_tm,
        hash_text_only=hash_to,
        hash_text_meta=hash_tm,
    )


# ---------------------------------------------------------------------------
# Системная информация
# ---------------------------------------------------------------------------


def _cpu_name() -> str:
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        winreg.CloseKey(key)
        return str(value).strip()
    except Exception:
        return platform.processor() or platform.machine() or "unknown"


def _ram_gb() -> float:
    try:
        import psutil

        return float(psutil.virtual_memory().total / (1024.0 ** 3))
    except Exception:
        pass
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return float(stat.ullTotalPhys / (1024.0 ** 3))
    except Exception:
        return float("nan")


def _gpu_name() -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip().replace("\n", "; ")
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "нет (CPU only)"


def get_system_info() -> Dict[str, Any]:
    """CPU/RAM/GPU/OS/версии пакетов — для Блока 0 EXPERIMENT_LOG."""
    import importlib.metadata as md

    packages = {}
    for name in [
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "lightgbm",
        "sentence-transformers",
        "torch",
        "transformers",
        "joblib",
    ]:
        try:
            packages[name] = md.version(name)
        except Exception:
            packages[name] = "—"

    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": _cpu_name(),
        "cpu_cores_logical": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "gpu": _gpu_name(),
        "packages": packages,
        "random_seed": RANDOM_SEED,
    }


# ---------------------------------------------------------------------------
# Полный цикл оценки одного прогона
# ---------------------------------------------------------------------------


def evaluate_run(
    run_name: str,
    dev_probs: np.ndarray,
    test_probs: np.ndarray,
    y_dev: np.ndarray,
    y_test: np.ndarray,
    df_test: pd.DataFrame,
    predict_proba: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
    artifact: Any = None,
    artifact_path: Optional[Path] = None,
    extra: Optional[Mapping[str, Any]] = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Подбирает пороги на dev, считает все метрики/срезы и сохраняет артефакты.

    ``test_probs`` never influences threshold selection.
    """
    thresholds, threshold_details = tune_thresholds(y_dev, dev_probs)

    dev_pred = apply_thresholds(dev_probs, thresholds)
    test_pred = apply_thresholds(test_probs, thresholds)

    dev_metrics = compute_metrics(y_dev, dev_pred, dev_probs)
    test_metrics = compute_metrics(y_test, test_pred, test_probs)

    # Эффект правила «минимум одна метка».
    test_pred_no_fb = apply_thresholds(test_probs, thresholds, min_one_label=False)
    metrics_no_fb = compute_metrics(y_test, test_pred_no_fb, test_probs)
    fallback_rows = count_fallback_rows(test_probs, thresholds)
    dev_fallback_rows = count_fallback_rows(dev_probs, thresholds)

    test_metrics.update(
        {
            "n": int(len(y_test)),
            "fallback_rows": fallback_rows,
            "dev_fallback_rows": dev_fallback_rows,
            "macro_f1_no_fallback": metrics_no_fb["macro_f1"],
            "example_f1_no_fallback": metrics_no_fb["example_f1"],
        }
    )
    dev_metrics.update(
        {
            "n": int(len(y_dev)),
            "fallback_rows": dev_fallback_rows,
        }
    )

    per_class = per_class_table(y_test, test_pred, test_probs, thresholds)
    slices = slice_metrics(df_test, y_test, test_pred, test_probs)

    latency = {}
    if predict_proba is not None:
        latency = measure_latency(predict_proba, df_test)

    size_mb = float("nan")
    if artifact is not None:
        size_mb = artifact_size_mb(artifact, artifact_path)

    result: Dict[str, Any] = {
        "run_name": run_name,
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
        "thresholds": thresholds,
        "threshold_details": threshold_details,
        "per_class": per_class,
        "slices": slices,
        "latency": latency,
        "artifact_mb": size_mb,
        "extra": dict(extra or {}),
    }

    if save_artifacts:
        payload = {
            "run_name": run_name,
            "dev_metrics": dev_metrics,
            "test_metrics": test_metrics,
            "latency": latency,
            "artifact_mb": size_mb,
            "thresholds": dict(zip(LABEL_COLS, map(float, thresholds))),
            "extra": dict(extra or {}),
        }
        save_prediction_artifacts(
            run_name=run_name,
            df_test=df_test,
            y_true=y_test,
            probs=test_probs,
            thresholds=thresholds,
            metrics={**test_metrics, "dev_macro_f1": dev_metrics["macro_f1"]},
            per_class=per_class,
            slices=slices,
            extra=payload,
        )

    return result


__all__ = [
    "RANDOM_SEED",
    "LABEL_COLS",
    "N_LABELS",
    "THRESHOLD_GRID",
    "MIN_ONE_LABEL",
    "DEFAULT_EMBEDDING_MODEL",
    "FALLBACK_EMBEDDING_MODEL",
    "DATASET_PATH",
    "load_dataset",
    "split_dataset",
    "get_labels",
    "build_texts",
    "text_frame",
    "build_feature_transformer",
    "tune_thresholds",
    "apply_thresholds",
    "count_fallback_rows",
    "compute_metrics",
    "per_class_table",
    "slice_metrics",
    "measure_latency",
    "artifact_size_mb",
    "save_prediction_artifacts",
    "save_json",
    "load_json",
    "markdown_table",
    "EmbeddingHeadModel",
    "load_or_compute_embeddings",
    "get_system_info",
    "evaluate_run",
]
