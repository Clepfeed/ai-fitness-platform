"""Инференс победившей модели Этапа 5: TF-IDF + OneVsRest(LogReg).

Модель обучена на ``desc_effective`` (Enriched Text-only), поэтому входной
текст формируется ровно так же, как в
``research/scripts/eval_utils.py::build_texts(df, desc_mode='enriched',
include_meta=False)``:

    "Title. desc_effective"   (если описание непустое)
    "Title"                   (если описание пустое)

Title и описание обрезаются по краям. Метаданные в текст не добавляются.
"""

from __future__ import annotations

import json
import logging
import sys
import types
import warnings
from collections import UserList
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from app.services.movement_patterns import MOVEMENT_PATTERN_CODES

logger = logging.getLogger(__name__)

SERVICE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SERVICE_DIR.parents[1]
ML_MODELS_DIR = BACKEND_DIR / "ml_models"

SOURCE_MODEL_PATH = ML_MODELS_DIR / "baseline_tfidf.joblib"
NATIVE_MODEL_PATH = ML_MODELS_DIR / "baseline_tfidf.native.joblib"
META_PATH = ML_MODELS_DIR / "baseline_tfidf_meta.json"

MODEL_VERSION = "tfidf_logreg_v1"


# ---------------------------------------------------------------------------
# Текстовая подготовка (точная копия логики обучения)
# ---------------------------------------------------------------------------
def _clean_text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def build_input_text(title, desc) -> str:
    """Один входной текст для Enriched Text-only."""
    title_text = _clean_text(title)
    desc_text = _clean_text(desc)
    return f"{title_text}. {desc_text}" if desc_text else title_text


def _text_frame(
    df: pd.DataFrame,
    desc_mode: str = "enriched",
    include_meta: bool = False,
) -> pd.DataFrame:
    """Совместимый с обучением ``text_frame`` для sklearn-пайплайна.

    Для backend-инференса используется ``desc_mode='enriched'``: колонка
    ``desc_effective`` — это уже обогащённое описание из БД (``exercises.desc``).
    """
    out = pd.DataFrame(index=df.index)
    desc_col = "Desc" if desc_mode == "raw" else "desc_effective"
    if desc_col not in df.columns and "Desc" in df.columns:
        desc_col = "Desc"

    texts: List[str] = []
    for _, row in df.iterrows():
        texts.append(build_input_text(row.get("Title"), row.get(desc_col)))
    out["text"] = texts

    if include_meta:
        out["Type"] = df["Type"].fillna("unknown").astype(str)
        out["BodyPart"] = df["BodyPart"].fillna("unknown").astype(str)
        out["Equipment"] = df["Equipment"].fillna("unknown").astype(str)
        out["Compound"] = np.where(
            df["Is_Compound"].fillna(0).astype(int).to_numpy() == 1, "Yes", "No"
        )
    return out


# ---------------------------------------------------------------------------
# Совместимость артефакта, обученного на scikit-learn 1.5.2
# ---------------------------------------------------------------------------
def _install_sklearn_compat_shims() -> None:
    """Добавляет удалённый в sklearn 1.9 вспомогательный класс.

    Артефакт обучен на scikit-learn 1.5.2. В 1.9 класс
    ``_RemainderColsList`` удалён, хотя pickle на него ссылается при загрузке
    ``ColumnTransformer``. Класс нужен только на время unpickle; на инференс
    он не влияет (проверено: вероятности совпадают до 0.0).
    """
    import sklearn.compose._column_transformer as column_transformer

    if hasattr(column_transformer, "_RemainderColsList"):
        return

    class _RemainderColsList(UserList):
        def __init__(
            self,
            columns=None,
            *,
            future_dtype=None,
            warning_was_emitted=False,
            warning_enabled=True,
        ):
            super().__init__(columns or [])
            self.future_dtype = future_dtype
            self.warning_was_emitted = warning_was_emitted
            self.warning_enabled = warning_enabled

    column_transformer._RemainderColsList = _RemainderColsList


def _register_eval_utils_shim() -> None:
    """Регистрирует ``eval_utils.text_frame`` для старого pickle."""
    module = sys.modules.get("eval_utils")
    if module is None:
        module = types.ModuleType("eval_utils")
        sys.modules["eval_utils"] = module
    module.text_frame = _text_frame


def _load_source_pipeline(path: Path):
    _install_sklearn_compat_shims()
    _register_eval_utils_shim()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Trying to unpickle estimator.*")
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
        pipeline = joblib.load(path)
    return pipeline


def _load_pipeline(model_path: Optional[Path] = None):
    candidates = [Path(model_path)] if model_path else [NATIVE_MODEL_PATH, SOURCE_MODEL_PATH]
    errors: List[str] = []
    for path in candidates:
        if not path.exists():
            errors.append(f"{path} not found")
            continue
        try:
            if path == NATIVE_MODEL_PATH:
                return joblib.load(path)
            pipeline = _load_source_pipeline(path)
            # Самовосстановление: сохраняем self-contained артефакт, чтобы
            # последующие старты не зависели от eval_utils/sklearn-shim.
            try:
                NATIVE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(pipeline, NATIVE_MODEL_PATH, compress=3)
                logger.info("Saved native movement classifier artifact: %s", NATIVE_MODEL_PATH)
            except OSError as exc:  # read-only filesystem и т.п.
                logger.warning("Could not save native model artifact: %s", exc)
            return pipeline
        except Exception as exc:  # noqa: BLE001 - пробуем следующий кандидат
            errors.append(f"{path}: {exc}")
            logger.warning("Failed to load movement classifier from %s: %s", path, exc)
    raise RuntimeError(
        "Не удалось загрузить модель MovementPatternClassifier. "
        + " | ".join(errors)
    )


class MovementPatternClassifier:
    """Чистый сервис инференса multi-label паттернов движения."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        meta_path: Optional[Path | str] = None,
        backend: str = "tfidf",
        model_version: str = MODEL_VERSION,
    ):
        if backend != "tfidf":
            raise ValueError(
                f"Unsupported backend {backend!r}. Сейчас доступен только 'tfidf'."
            )
        self.backend = backend
        self.model_version = model_version

        meta_file = Path(meta_path) if meta_path else META_PATH
        with open(meta_file, "r", encoding="utf-8") as fh:
            self.meta = json.load(fh)

        self.labels: List[str] = list(
            self.meta.get("label_names") or MOVEMENT_PATTERN_CODES
        )
        thresholds = self.meta.get("thresholds") or {}
        self.thresholds = np.asarray(
            [float(thresholds.get(label, 0.5)) for label in self.labels],
            dtype=np.float64,
        )
        self.min_one_label = bool(self.meta.get("min_one_label", True))

        self.model_path = Path(model_path) if model_path else NATIVE_MODEL_PATH
        self.pipeline = _load_pipeline(self.model_path)
        self.n_features = self._detect_feature_count()

    def _detect_feature_count(self) -> Optional[int]:
        try:
            feature_step = self.pipeline.named_steps["features"]
            vectorizers = feature_step.named_steps["features"].transformers_
            return int(sum(len(t[1].vocabulary_) for t in vectorizers))
        except Exception:  # noqa: BLE001
            return None

    # -- inference ---------------------------------------------------------
    def predict_proba(
        self,
        titles: Sequence[str],
        descs: Optional[Sequence[Optional[str]]] = None,
    ) -> np.ndarray:
        if descs is None:
            descs = [None] * len(titles)
        if len(titles) != len(descs):
            raise ValueError("titles and descs must have the same length")

        # Быстрый путь: сразу формируем колонку ``text`` и не прогоняем
        # FunctionTransformer/iterrows на каждом запросе. Формат текста —
        # точная копия build_texts(..., desc_mode='enriched', include_meta=False).
        texts = [
            build_input_text(title, desc)
            for title, desc in zip(titles, descs)
        ]
        feature_pipeline = self.pipeline.named_steps.get("features")
        column_transformer = (
            feature_pipeline.named_steps.get("features")
            if feature_pipeline is not None
            else None
        )
        classifier = self.pipeline.named_steps.get("clf")
        if (
            not self.meta.get("include_meta", False)
            and column_transformer is not None
            and classifier is not None
            and hasattr(classifier, "predict_proba")
        ):
            matrix = column_transformer.transform(pd.DataFrame({"text": texts}))
            probs = np.asarray(classifier.predict_proba(matrix), dtype=np.float64)
        else:
            frame = pd.DataFrame(
                {
                    "Title": list(titles),
                    "desc_effective": list(descs),
                }
            )
            probs = np.asarray(self.pipeline.predict_proba(frame), dtype=np.float64)

        if probs.ndim != 2 or probs.shape[1] != len(self.labels):
            raise RuntimeError(
                f"Unexpected model output shape {probs.shape}; "
                f"expected (n, {len(self.labels)})"
            )
        return probs

    def _probs_to_patterns(self, probs: np.ndarray) -> List[dict]:
        selected = np.flatnonzero(probs >= self.thresholds)
        fallback = False
        if selected.size == 0 and self.min_one_label:
            selected = np.asarray([int(np.argmax(probs))])
            fallback = True

        patterns = [
            {
                "pattern": self.labels[int(idx)],
                "confidence": float(probs[int(idx)]),
                "model_version": self.model_version,
                "is_fallback": fallback,
            }
            for idx in selected
        ]
        patterns.sort(key=lambda item: item["confidence"], reverse=True)
        return patterns

    def classify(self, title: str, desc: Optional[str] = None) -> List[dict]:
        """Возвращает паттерны выше порогов t_k (или argmax-fallback)."""
        probs = self.predict_proba([title], [desc])[0]
        return self._probs_to_patterns(probs)

    def classify_batch(
        self,
        items: Iterable[Tuple[str, Optional[str]]],
        chunk_size: int = 256,
    ) -> List[List[dict]]:
        """Батч-инференс с сохранением порядка входа."""
        items = list(items)
        results: List[List[dict]] = []
        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            titles = [item[0] for item in chunk]
            descs = [item[1] for item in chunk]
            probs = self.predict_proba(titles, descs)
            results.extend(self._probs_to_patterns(row) for row in probs)
        return results

    def warmup(self) -> None:
        self.classify(
            "Bodyweight Squat",
            "Stand with feet shoulder-width apart, bend the knees and hips "
            "to lower into a squat, then stand back up.",
        )


# ---------------------------------------------------------------------------
# Singleton для FastAPI lifespan
# ---------------------------------------------------------------------------
_classifier: Optional[MovementPatternClassifier] = None


def init_classifier(
    model_path: Optional[Path | str] = None,
    meta_path: Optional[Path | str] = None,
    backend: str = "tfidf",
) -> MovementPatternClassifier:
    global _classifier
    if _classifier is None:
        logger.info("Loading MovementPatternClassifier (backend=%s)...", backend)
        _classifier = MovementPatternClassifier(
            model_path=model_path, meta_path=meta_path, backend=backend
        )
        _classifier.warmup()
        logger.info(
            "MovementPatternClassifier ready: %s labels, %s features, thresholds loaded",
            len(_classifier.labels),
            _classifier.n_features,
        )
    return _classifier


def get_classifier() -> MovementPatternClassifier:
    """Ленивый доступ для скриптов/тестов; в проде инициализируется в lifespan."""
    return init_classifier()


def classifier_ready() -> bool:
    return _classifier is not None
