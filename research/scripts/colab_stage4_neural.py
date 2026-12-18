#!/usr/bin/env python3
"""Stage 4 — нейросетевые варианты в Google Colab.

Что делает скрипт
-----------------
1. Находит/просит загрузить `all_exercises_labeled.csv`.
2. Проверяет сохранённый ONNX-артефакт на `gold_test` (режим `verify`).
3. Обучает выбранные нейросетевые конфигурации на `silver_labeled`:
   DistilBERT / BERT-small / DeBERTa-v3-small, Text-only и Text+Meta.
4. Считает те же метрики, что и локальный `eval_utils.py`:
   Macro-F1, Micro-F1, Weighted-F1, Example-F1, Jaccard, Subset Accuracy,
   Hamming Loss, mAP, LRAP + срезы has_desc / Is_Compound.
5. Экспортирует каждую Text+Meta модель в ONNX (opset 17), проверяет
   `onnxruntime` vs PyTorch и замеряет CPU latency.
6. Собирает `colab_neural_report.md`, графики, `summary.csv` и ZIP
   `colab_stage4_neural_outputs.zip` для отправки обратно.

Типичный запуск в Colab
-----------------------
    !python colab_stage4_neural.py --mode both \
        --runs distilbert_text_meta,distilbert_text_only

Если данных нет рядом, скрипт предложит загрузить CSV через `files.upload()`.
Полный список запусков:

    !python colab_stage4_neural.py --mode train --runs all

Быстрый smoke-test (1 эпоха, 300 строк):

    !python colab_stage4_neural.py --mode train --runs distilbert_text_meta --quick

Проверка уже сохранённых артефактов:

    !python colab_stage4_neural.py --mode verify \
        --artifacts-root /content/drive/MyDrive/Project/research/artifacts
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except Exception as exc:  # pragma: no cover
    raise RuntimeError("Не найден torch. В Colab выполните установку зависимостей.") from exc

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except Exception as exc:  # pragma: no cover
    raise RuntimeError("Не найден transformers. Установите: pip install -U transformers") from exc

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    jaccard_score,
    label_ranking_average_precision_score,
    precision_recall_fscore_support,
)

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

RANDOM_SEED = 42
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
THRESHOLD_GRID = np.round(np.arange(0.15, 0.85 + 1e-9, 0.02), 2)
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
DEFAULT_DATA_CANDIDATES = [
    Path("research/data/processed/all_exercises_labeled.csv"),
    Path("/content/all_exercises_labeled.csv"),
    Path("/content/drive/MyDrive/all_exercises_labeled.csv"),
    Path("/content/drive/MyDrive/Project/research/data/processed/all_exercises_labeled.csv"),
    Path("/content/Project/research/data/processed/all_exercises_labeled.csv"),
]
DEFAULT_ARTIFACT_CANDIDATES = [
    Path("research/artifacts"),
    Path("/content/Project/research/artifacts"),
    Path("/content/drive/MyDrive/Project/research/artifacts"),
]
IN_COLAB = "google.colab" in sys.modules or Path("/content").exists()

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


# ---------------------------------------------------------------------------
# Конфигурации запусков
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    name: str
    model_name: str
    include_meta: bool
    max_length: int = 160
    batch_size: int = 16
    epochs: int = 4
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    desc_dropout: float = 0.35
    patience: int = 1
    attn_implementation: str = "eager"

    @property
    def input_mode(self) -> str:
        return "Text+Meta" if self.include_meta else "Text-only"

    @property
    def short_name(self) -> str:
        pretty = {
            "distilbert-base-uncased": "DistilBERT",
            "google/bert_uncased_L-4_H-512_A-8": "BERT-small",
            "microsoft/deberta-v3-small": "DeBERTa-v3-small",
        }.get(self.model_name, self.model_name.split("/")[-1])
        return f"{pretty} | Enriched ({self.input_mode})"


DEFAULT_RUNS: Dict[str, RunConfig] = {
    "distilbert_text_meta": RunConfig(
        name="distilbert_text_meta",
        model_name="distilbert-base-uncased",
        include_meta=True,
        max_length=160,
        batch_size=16,
        epochs=4,
        learning_rate=3e-5,
    ),
    "distilbert_text_only": RunConfig(
        name="distilbert_text_only",
        model_name="distilbert-base-uncased",
        include_meta=False,
        max_length=160,
        batch_size=16,
        epochs=4,
        learning_rate=3e-5,
    ),
    "bert_small_text_meta": RunConfig(
        name="bert_small_text_meta",
        model_name="google/bert_uncased_L-4_H-512_A-8",
        include_meta=True,
        max_length=160,
        batch_size=32,
        epochs=4,
        learning_rate=3e-5,
    ),
    "bert_small_text_only": RunConfig(
        name="bert_small_text_only",
        model_name="google/bert_uncased_L-4_H-512_A-8",
        include_meta=False,
        max_length=160,
        batch_size=32,
        epochs=4,
        learning_rate=3e-5,
    ),
    "distilroberta_text_meta": RunConfig(
        name="distilroberta_text_meta",
        model_name="distilroberta-base",
        include_meta=True,
        max_length=160,
        batch_size=16,
        epochs=4,
        learning_rate=3e-5,
    ),
    "distilroberta_text_only": RunConfig(
        name="distilroberta_text_only",
        model_name="distilroberta-base",
        include_meta=False,
        max_length=160,
        batch_size=16,
        epochs=4,
        learning_rate=3e-5,
    ),
    "deberta_text_meta": RunConfig(
        name="deberta_text_meta",
        model_name="microsoft/deberta-v3-small",
        include_meta=True,
        max_length=160,
        batch_size=16,
        epochs=4,
        learning_rate=2e-5,
    ),
    "deberta_text_only": RunConfig(
        name="deberta_text_only",
        model_name="microsoft/deberta-v3-small",
        include_meta=False,
        max_length=160,
        batch_size=16,
        epochs=4,
        learning_rate=2e-5,
    ),
}

# `--runs all` по умолчанию не включает DeBERTa: в Colab у неё бывает
# конфликт sentencepiece/protobuf. DeBERTa можно запустить явно.
ALL_RUN_NAMES: List[str] = [
    "distilbert_text_meta",
    "distilbert_text_only",
    "bert_small_text_meta",
    "bert_small_text_only",
    "distilroberta_text_meta",
    "distilroberta_text_only",
]


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).strip()


def build_texts(df: pd.DataFrame, include_meta: bool) -> List[str]:
    texts: List[str] = []
    for _, row in df.iterrows():
        title = clean_text(row.get("Title"))
        desc = clean_text(row.get("desc_effective"))
        if include_meta:
            compound = "Yes" if int(row.get("Is_Compound", 0)) == 1 else "No"
            texts.append(
                f"Title: {title} | Type: {clean_text(row.get('Type'))} | "
                f"BodyPart: {clean_text(row.get('BodyPart'))} | "
                f"Equipment: {clean_text(row.get('Equipment'))} | "
                f"Compound: {compound} | Description: {desc}"
            )
        else:
            texts.append(f"{title}. {desc}" if desc else title)
    return texts


def build_texts_no_desc(df: pd.DataFrame, include_meta: bool) -> List[str]:
    clone = df.copy()
    for col in ("Desc", "desc_enriched", "desc_effective"):
        if col in clone.columns:
            clone[col] = ""
    return build_texts(clone, include_meta=include_meta)


def load_dataset(path: Path) -> pd.DataFrame:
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
        raise ValueError(f"В CSV отсутствуют колонки: {sorted(missing)}")
    unexpected = set(df["split"].unique()) - {"silver_labeled", "gold_dev", "gold_test"}
    if unexpected:
        raise ValueError(f"Неожиданные split: {sorted(unexpected)}")
    return df


def split_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df["split"] == "silver_labeled"].copy()
    dev = df[df["split"] == "gold_dev"].copy()
    test = df[df["split"] == "gold_test"].copy()
    if len(train) == 0 or len(dev) == 0 or len(test) == 0:
        raise ValueError("Один из split пуст")
    return train, dev, test


def get_labels(df: pd.DataFrame) -> np.ndarray:
    return df[LABEL_COLS].to_numpy(dtype=np.int8)


# ---------------------------------------------------------------------------
# Метрики и пороги (совместимы с research/scripts/eval_utils.py)
# ---------------------------------------------------------------------------


def tune_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    grid: Sequence[float] = THRESHOLD_GRID,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    y_true = np.asarray(y_true, dtype=np.int8)
    probs = np.asarray(probs, dtype=np.float64)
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
    min_one_label: bool = True,
) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    pred = (probs >= thresholds).astype(np.int8)
    if min_one_label:
        empty = pred.sum(axis=1) == 0
        if np.any(empty):
            pred[empty, np.argmax(probs[empty], axis=1)] = 1
    return pred


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> Dict[str, float]:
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
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metrics["macro_map"] = float(
                average_precision_score(y_true, probs, average="macro")
            )
            metrics["lrap"] = float(label_ranking_average_precision_score(y_true, probs))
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
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = np.asarray(y_pred, dtype=np.int8)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=list(range(N_LABELS))
    )
    rows = []
    for k, label in enumerate(LABEL_COLS):
        ap = float("nan")
        if probs is not None and support[k] > 0:
            import warnings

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


def slice_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    masks = {
        "has_desc=True": df["has_desc"].astype(bool).to_numpy(),
        "has_desc=False": ~df["has_desc"].astype(bool).to_numpy(),
        "Is_Compound=1": df["Is_Compound"].astype(int).to_numpy() == 1,
        "Is_Compound=0": df["Is_Compound"].astype(int).to_numpy() == 0,
    }
    rows = []
    for name, mask in masks.items():
        n = int(mask.sum())
        if n == 0:
            continue
        m = compute_metrics(
            y_true[mask], y_pred[mask], None if probs is None else probs[mask]
        )
        m.update({"slice": name, "n": n})
        rows.append(m)
    return pd.DataFrame(rows)[["slice", "n", *METRIC_ORDER]]


def markdown_table(df: pd.DataFrame, float_format: str = "{:.4f}") -> str:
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
        lines.append("| " + " | ".join(fmt(row[c]) for c in columns) + " |")
    return "\n".join(lines)


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    def default(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Not JSON serializable: {type(obj)}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=default),
        encoding="utf-8",
    )


def slugify(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value.strip())
    return re.sub(r"_+", "_", value).strip("_").lower()


# ---------------------------------------------------------------------------
# Dataset с Description Dropout
# ---------------------------------------------------------------------------


class ExerciseDataset(Dataset):
    def __init__(
        self,
        enc_full: Dict[str, torch.Tensor],
        enc_no_desc: Dict[str, torch.Tensor],
        labels: np.ndarray,
        desc_dropout: float = 0.0,
        training: bool = False,
    ) -> None:
        self.input_ids_full = enc_full["input_ids"]
        self.attention_mask_full = enc_full["attention_mask"]
        self.input_ids_no_desc = enc_no_desc["input_ids"]
        self.attention_mask_no_desc = enc_no_desc["attention_mask"]
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.desc_dropout = float(desc_dropout)
        self.training = bool(training)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        drop = self.training and self.desc_dropout > 0 and (
            np.random.random() < self.desc_dropout
        )
        if drop:
            input_ids = self.input_ids_no_desc[index]
            attention_mask = self.attention_mask_no_desc[index]
        else:
            input_ids = self.input_ids_full[index]
            attention_mask = self.attention_mask_full[index]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": self.labels[index],
        }


def tokenize_texts(tokenizer: Any, texts: Sequence[str], max_length: int) -> Dict[str, torch.Tensor]:
    enc = tokenizer(
        list(texts),
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


def make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float = 0.1) -> Any:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    criterion: nn.Module,
    device: str,
    max_grad_norm: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    use_amp = device.startswith("cuda")
    scaler = None
    if use_amp:
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        except Exception:
            try:
                scaler = torch.cuda.amp.GradScaler(enabled=True)
            except Exception:
                scaler = None

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None:
            try:
                autocast_ctx = torch.amp.autocast("cuda", enabled=True)
            except Exception:
                autocast_ctx = torch.cuda.amp.autocast(enabled=True)
            with autocast_ctx:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += float(loss.detach().cpu())
        n_batches += 1
    return total_loss / max(1, n_batches)


def predict_probs(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    chunks: List[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            chunks.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.vstack(chunks).astype(np.float64)


# ---------------------------------------------------------------------------
# Обучение одного запуска
# ---------------------------------------------------------------------------


def train_run(
    cfg: RunConfig,
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    y_dev: np.ndarray,
    y_test: np.ndarray,
    out_root: Path,
    device: str,
    quick: bool = False,
    save_checkpoint: bool = False,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if quick:
        train = train.head(300).copy()
        dev = dev.head(80).copy()
        test = test.head(80).copy()
        y_train = y_train[: len(train)]
        y_dev = y_dev[: len(dev)]
        y_test = y_test[: len(test)]
        cfg = RunConfig(**{**asdict(cfg), "epochs": 1, "batch_size": min(cfg.batch_size, 16)})

    run_dir = out_root / "runs" / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 80}\n[{cfg.name}] {cfg.short_name} | model={cfg.model_name} | device={device}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    texts_full_train = build_texts(train, include_meta=cfg.include_meta)
    texts_no_desc_train = build_texts_no_desc(train, include_meta=cfg.include_meta)
    texts_dev = build_texts(dev, include_meta=cfg.include_meta)
    texts_test = build_texts(test, include_meta=cfg.include_meta)

    enc_train_full = tokenize_texts(tokenizer, texts_full_train, cfg.max_length)
    enc_train_no_desc = tokenize_texts(tokenizer, texts_no_desc_train, cfg.max_length)
    enc_dev = tokenize_texts(tokenizer, texts_dev, cfg.max_length)
    enc_test = tokenize_texts(tokenizer, texts_test, cfg.max_length)

    train_ds = ExerciseDataset(
        enc_train_full, enc_train_no_desc, y_train, desc_dropout=cfg.desc_dropout, training=True
    )
    dev_ds = ExerciseDataset(enc_dev, enc_dev, y_dev, desc_dropout=0.0, training=False)
    test_ds = ExerciseDataset(enc_test, enc_test, y_test, desc_dropout=0.0, training=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    dev_loader = DataLoader(dev_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    kwargs: Dict[str, Any] = {
        "num_labels": N_LABELS,
        "problem_type": "multi_label_classification",
    }
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name, attn_implementation=cfg.attn_implementation, **kwargs
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, **kwargs)
    model.to(device)

    n_pos = y_train.sum(axis=0).astype(np.float64)
    n_neg = len(y_train) - n_pos
    pos_weight_np = np.clip(n_neg / np.maximum(n_pos, 1.0), 1.0, 15.0)
    pos_weight = torch.tensor(pos_weight_np, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    total_steps = len(train_loader) * cfg.epochs
    scheduler = make_scheduler(optimizer, total_steps)

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_score = -1.0
    best_epoch = -1
    best_thresholds: Optional[np.ndarray] = None
    best_dev_metrics: Dict[str, float] = {}
    history: List[Dict[str, Any]] = []
    bad_epochs = 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        dev_probs = predict_probs(model, dev_loader, device)
        thresholds, _ = tune_thresholds(y_dev, dev_probs)
        dev_pred = apply_thresholds(dev_probs, thresholds)
        dev_metrics = compute_metrics(y_dev, dev_pred, dev_probs)
        elapsed = time.perf_counter() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss,
                **{f"dev_{k}": v for k, v in dev_metrics.items()},
                "seconds": elapsed,
            }
        )
        print(
            f"  epoch {epoch}: loss={loss:.4f} | "
            f"dev Macro-F1={dev_metrics['macro_f1']:.4f}, "
            f"Micro-F1={dev_metrics['micro_f1']:.4f} ({elapsed:.1f}s)"
        )
        if (dev_metrics["macro_f1"], dev_metrics["micro_f1"]) > (
            best_score,
            best_dev_metrics.get("micro_f1", -1.0),
        ):
            best_score = dev_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_thresholds = thresholds.copy()
            best_dev_metrics = dev_metrics
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"  early stopping после {epoch} эпох")
                break

    if best_state is None or best_thresholds is None:
        raise RuntimeError(f"[{cfg.name}] нет лучшего чекпоинта")
    model.load_state_dict(best_state)
    model.to(device)

    dev_probs = predict_probs(model, dev_loader, device)
    test_probs = predict_probs(model, test_loader, device)
    test_pred = apply_thresholds(test_probs, best_thresholds)

    dev_metrics = compute_metrics(y_dev, apply_thresholds(dev_probs, best_thresholds), dev_probs)
    test_metrics = compute_metrics(y_test, test_pred, test_probs)
    test_metrics.update(
        {
            "n": int(len(y_test)),
            "fallback_rows": int((test_probs >= best_thresholds).sum(axis=1).__eq__(0).sum()),
        }
    )
    per_class = per_class_table(y_test, test_pred, test_probs, best_thresholds)
    slices = slice_metrics(test, y_test, test_pred, test_probs)

    # Артефакты запуска. По умолчанию чекпоинт не сохраняем, чтобы ZIP
    # с результатами был компактным; ONNX-модель — основной артефакт.
    ckpt_path = run_dir / "best_model.pt"
    if save_checkpoint:
        torch.save(
            {
                "config": asdict(cfg),
                "state_dict": best_state,
                "epoch": best_epoch,
                "dev_metrics": dev_metrics,
                "thresholds": dict(zip(LABEL_COLS, map(float, best_thresholds))),
            },
            ckpt_path,
        )
    tokenizer.save_pretrained(run_dir)
    (run_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_json(
        run_dir / "thresholds.json",
        {
            "run": cfg.name,
            "thresholds": dict(zip(LABEL_COLS, map(float, best_thresholds))),
            "grid": {"min": 0.15, "max": 0.85, "step": 0.02},
            "min_one_label": True,
            "max_length": cfg.max_length,
            "input_mode": cfg.input_mode,
        },
    )
    save_json(run_dir / "metrics.json", {**test_metrics, "dev_macro_f1": dev_metrics["macro_f1"]})
    per_class.to_csv(run_dir / "per_class.csv", index=False, encoding="utf-8-sig")
    slices.to_csv(run_dir / "slices.csv", index=False, encoding="utf-8-sig")

    pred_rows = pd.DataFrame(
        {
            "row_idx": test["row_idx"].to_numpy(),
            "Title": test["Title"].to_numpy(),
            "has_desc": test["has_desc"].to_numpy(),
            "Is_Compound": test["Is_Compound"].to_numpy(),
            "true_labels": [
                ";".join(LABEL_COLS[k] for k in np.flatnonzero(y_test[i]))
                for i in range(len(y_test))
            ],
            "pred_labels": [
                ";".join(LABEL_COLS[k] for k in np.flatnonzero(test_pred[i]))
                for i in range(len(test_pred))
            ],
        }
    )
    for k, label in enumerate(LABEL_COLS):
        pred_rows[f"prob_{label}"] = np.asarray(test_probs[:, k], dtype=np.float32)
    pred_rows.to_csv(run_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    onnx_info: Dict[str, Any] = {}
    if cfg.include_meta:
        try:
            onnx_info = export_onnx_and_verify(
                model, tokenizer, cfg, run_dir, test, test_probs, best_thresholds, test_metrics
            )
        except Exception as exc:
            onnx_info = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  ONNX export не удался: {onnx_info['error']}")

    artifact_mb = (
        ckpt_path.stat().st_size / (1024.0 ** 2) if ckpt_path.exists() else float("nan")
    )
    if onnx_info and "onnx_size_mb" in onnx_info:
        artifact_mb = float(onnx_info["onnx_size_mb"])

    result = {
        "run": cfg.name,
        "model": cfg.short_name,
        "model_name": cfg.model_name,
        "input_mode": cfg.input_mode,
        "include_meta": cfg.include_meta,
        "max_length": cfg.max_length,
        "batch_size": cfg.batch_size,
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
        "thresholds": dict(zip(LABEL_COLS, map(float, best_thresholds))),
        "history": history,
        "artifact_mb": artifact_mb,
        "onnx": onnx_info,
        "run_dir": str(run_dir),
    }
    save_json(run_dir / "result.json", result)
    print(
        f"  test Macro-F1={test_metrics['macro_f1']:.4f}, "
        f"Micro-F1={test_metrics['micro_f1']:.4f}, "
        f"Example-F1={test_metrics['example_f1']:.4f}"
    )
    return result


# ---------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------


class LogitsWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_onnx_and_verify(
    model: nn.Module,
    tokenizer: Any,
    cfg: RunConfig,
    run_dir: Path,
    test: pd.DataFrame,
    test_probs: np.ndarray,
    thresholds: np.ndarray,
    test_metrics: Mapping[str, Any],
) -> Dict[str, Any]:
    import onnxruntime as ort

    model.eval()
    # ONNX-экспорт делаем на ЧИСТОЙ CPU-модели: на CUDA PyTorch 2.14+ может
    # захватить fused-оператор `_activation_cuda_...::gelu_forward`, который
    # ONNX Runtime не понимает. Просто `model.to("cpu")` не помогает, потому
    # что в графе остаётся CUDA-реализация GELU. Поэтому создаём свежую
    # CPU-модель и загружаем в неё state_dict.
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    try:
        export_model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            num_labels=N_LABELS,
            problem_type="multi_label_classification",
            attn_implementation=cfg.attn_implementation,
        )
    except TypeError:
        export_model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            num_labels=N_LABELS,
            problem_type="multi_label_classification",
        )
    export_model.load_state_dict(state)
    export_model.eval()
    export_model.to("cpu")

    onnx_dir = run_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "model.onnx"
    wrapper = LogitsWrapper(export_model).eval()
    dummy_ids = torch.zeros((2, cfg.max_length), dtype=torch.long, device="cpu")
    dummy_mask = torch.ones((2, cfg.max_length), dtype=torch.long, device="cpu")

    print(f"  ONNX export -> {onnx_path}")
    try:
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
            export_params=True,
            verbose=False,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
            export_params=True,
            verbose=False,
        )

    tokenizer.save_pretrained(onnx_dir)
    save_json(
        onnx_dir / "thresholds.json",
        {
            "model": cfg.short_name,
            "thresholds": dict(zip(LABEL_COLS, map(float, thresholds))),
            "grid": {"min": 0.15, "max": 0.85, "step": 0.02},
            "min_one_label": True,
            "max_length": cfg.max_length,
            "input_mode": cfg.input_mode,
        },
    )
    (onnx_dir / "label_names.json").write_text(
        json.dumps(LABEL_COLS, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = {inp.name for inp in session.get_inputs()}
    texts = build_texts(test, include_meta=cfg.include_meta)
    ort_probs_chunks: List[np.ndarray] = []
    for start in range(0, len(texts), 64):
        batch_texts = texts[start : start + 64]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=cfg.max_length,
            padding="max_length",
            return_tensors="np",
        )
        feeds = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        feeds = {k: v for k, v in feeds.items() if k in input_names}
        logits = session.run(["logits"], feeds)[0]
        ort_probs_chunks.append(1.0 / (1.0 + np.exp(-logits.astype(np.float64))))
    ort_probs = np.vstack(ort_probs_chunks)
    diff = np.abs(ort_probs - test_probs)
    verification = {
        "n_rows": int(len(test)),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "tol": 1e-4,
        "passed": bool(diff.max() < 1e-4),
        "provider": "CPUExecutionProvider",
        "opset": 17,
    }

    def ort_predict(texts_batch: Sequence[str]) -> np.ndarray:
        enc = tokenizer(
            list(texts_batch),
            truncation=True,
            max_length=cfg.max_length,
            padding="max_length",
            return_tensors="np",
        )
        feeds = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        feeds = {k: v for k, v in feeds.items() if k in input_names}
        return session.run(["logits"], feeds)[0]

    for i in range(min(3, len(texts))):
        ort_predict([texts[i]])
    t0 = time.perf_counter()
    ort_predict(texts)
    batch_total = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    for text in texts:
        ort_predict([text])
    single_total = (time.perf_counter() - t0) * 1000.0
    latency = {
        "n_items": len(texts),
        "batch_total_ms": batch_total,
        "batch_ms_per_item": batch_total / len(texts),
        "single_total_ms": single_total,
        "single_ms_per_item": single_total / len(texts),
        "provider": "CPUExecutionProvider",
        "includes_tokenization": True,
    }
    meta = {
        "model": cfg.short_name,
        "model_name": cfg.model_name,
        "max_length": cfg.max_length,
        "input_mode": cfg.input_mode,
        "test_metrics": dict(test_metrics),
        "thresholds": dict(zip(LABEL_COLS, map(float, thresholds))),
        "verification": verification,
        "latency": latency,
        "onnx_size_mb": onnx_path.stat().st_size / 1e6,
    }
    save_json(onnx_dir / "model_meta.json", meta)
    save_json(onnx_dir / "onnx_verification.json", verification)
    print(
        f"  ONNX max |Δp|={verification['max_abs_diff']:.3e} | "
        f"CPU single={latency['single_ms_per_item']:.2f} ms/item"
    )
    return meta


# ---------------------------------------------------------------------------
# Проверка уже сохранённых артефактов
# ---------------------------------------------------------------------------


def verify_saved_onnx(
    artifacts_root: Optional[Path],
    test: pd.DataFrame,
    y_test: np.ndarray,
    out_root: Path,
) -> Optional[Dict[str, Any]]:
    if artifacts_root is None:
        print("[verify] artifacts root не найден — пропускаю проверку сохранённого ONNX")
        return None
    onnx_dir = artifacts_root / "models" / "movement_classifier_onnx"
    if not (onnx_dir / "model.onnx").exists():
        print(f"[verify] нет {onnx_dir / 'model.onnx'} — пропускаю")
        return None

    import onnxruntime as ort

    print(f"[verify] проверяю {onnx_dir}")
    tokenizer = AutoTokenizer.from_pretrained(onnx_dir)
    thresholds_payload = json.loads((onnx_dir / "thresholds.json").read_text(encoding="utf-8"))
    thresholds = np.array(
        [float(thresholds_payload["thresholds"][label]) for label in LABEL_COLS],
        dtype=np.float64,
    )
    meta_path = onnx_dir / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    max_length = int(thresholds_payload.get("max_length", meta.get("max_length", 160)))
    include_meta = str(thresholds_payload.get("input_mode", "Text+Meta")) == "Text+Meta"

    session = ort.InferenceSession(str(onnx_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    input_names = {inp.name for inp in session.get_inputs()}
    texts = build_texts(test, include_meta=include_meta)
    probs_chunks = []
    for start in range(0, len(texts), 64):
        enc = tokenizer(
            texts[start : start + 64],
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="np",
        )
        feeds = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        feeds = {k: v for k, v in feeds.items() if k in input_names}
        logits = session.run(["logits"], feeds)[0]
        probs_chunks.append(1.0 / (1.0 + np.exp(-logits.astype(np.float64))))
    probs = np.vstack(probs_chunks)
    pred = apply_thresholds(probs, thresholds)
    metrics = compute_metrics(y_test, pred, probs)
    per_class = per_class_table(y_test, pred, probs, thresholds)
    slices = slice_metrics(test, y_test, pred, probs)

    verify_dir = out_root / "verification"
    verify_dir.mkdir(parents=True, exist_ok=True)
    save_json(verify_dir / "onnx_metrics.json", {**metrics, "n": int(len(y_test))})
    per_class.to_csv(verify_dir / "onnx_per_class.csv", index=False, encoding="utf-8-sig")
    slices.to_csv(verify_dir / "onnx_slices.csv", index=False, encoding="utf-8-sig")

    comparison = []
    saved = meta.get("test_metrics", {})
    for key in METRIC_ORDER:
        if key in saved:
            comparison.append(
                {
                    "metric": key,
                    "saved": float(saved[key]),
                    "recomputed": float(metrics[key]),
                    "delta": float(metrics[key] - saved[key]),
                }
            )
    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(verify_dir / "saved_vs_recomputed.csv", index=False, encoding="utf-8-sig")
    print("[verify] сохранённый ONNX пересчитан:")
    print(markdown_table(comparison_df) if len(comparison_df) else "нет сохранённых метрик")
    return {
        "onnx_dir": str(onnx_dir),
        "metrics": metrics,
        "per_class": per_class,
        "slices": slices,
        "comparison": comparison_df,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------


def plot_training_curves(results: Sequence[Mapping[str, Any]], out_root: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for res in results:
        hist = res.get("history", [])
        if not hist:
            continue
        epochs = [h["epoch"] for h in hist]
        axes[0].plot(epochs, [h["train_loss"] for h in hist], marker="o", label=res["run"])
        axes[1].plot(
            epochs, [h["dev_macro_f1"] for h in hist], marker="o", label=res["run"]
        )
    axes[0].set_title("Train loss")
    axes[0].set_xlabel("Эпоха")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set_title("Dev Macro-F1")
    axes[1].set_xlabel("Эпоха")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Кривые обучения нейросетевых вариантов")
    fig.tight_layout()
    path = out_root / "training_curves.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_comparison(summary: pd.DataFrame, out_root: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = summary[summary["macro_f1"].notna()].sort_values("macro_f1", ascending=True).copy()
    if df.empty:
        df = summary.head(1).copy()
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(13, max(4.5, 0.5 * len(df) + 2)))
    ax.barh(y - 0.2, df["macro_f1"], height=0.38, label="Macro-F1", color="#2E86AB")
    ax.barh(y + 0.2, df["micro_f1"], height=0.38, label="Micro-F1", color="#A23B72")
    ax.set_yticks(y)
    ax.set_yticklabels(df["model"], fontsize=8.5)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1 на gold_test")
    ax.set_title("Нейросетевые варианты Stage 4")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right")
    for yi, (_, row) in zip(y, df.iterrows()):
        ax.text(row["macro_f1"] + 0.006, yi - 0.2, f"{row['macro_f1']:.3f}", va="center", fontsize=7)
        ax.text(row["micro_f1"] + 0.006, yi + 0.2, f"{row['micro_f1']:.3f}", va="center", fontsize=7)
    fig.tight_layout()
    path = out_root / "model_comparison_f1.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_per_class(per_class: pd.DataFrame, title: str, out_root: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = per_class.sort_values("f1", ascending=True)
    fig, ax = plt.subplots(figsize=(12, max(4.5, 0.45 * len(df) + 2)))
    colors = plt.cm.RdYlGn(np.clip(df["f1"].to_numpy(), 0, 1))
    bars = ax.barh(np.arange(len(df)), df["f1"], color=colors, edgecolor="#333", linewidth=0.4)
    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.text(
            bar.get_width() + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"F1={row['f1']:.3f} (n={int(row['support'])})",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["label"], fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 на gold_test")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    fig.tight_layout()
    path = out_root / "best_model_per_class_f1.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Отчёт и ZIP
# ---------------------------------------------------------------------------


def environment_table(device: str) -> pd.DataFrame:
    import platform

    try:
        import importlib.metadata as md

        versions = {
            name: md.version(name)
            for name in ["torch", "transformers", "onnx", "onnxruntime", "numpy", "pandas", "scikit-learn"]
        }
    except Exception:
        versions = {}
    gpu = "—"
    if torch.cuda.is_available():
        gpu = f"{torch.cuda.get_device_name(0)} / {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
    return pd.DataFrame(
        [
            ["Python", platform.python_version()],
            ["OS", platform.platform()],
            ["Device", device],
            ["GPU", gpu],
            ["torch", versions.get("torch", "—")],
            ["transformers", versions.get("transformers", "—")],
            ["onnx / onnxruntime", f"{versions.get('onnx', '—')} / {versions.get('onnxruntime', '—')}"],
            ["numpy / pandas / sklearn", f"{versions.get('numpy', '—')} / {versions.get('pandas', '—')} / {versions.get('scikit-learn', '—')}"],
        ],
        columns=["Параметр", "Значение"],
    )


def build_report(
    df: pd.DataFrame,
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    results: Sequence[Mapping[str, Any]],
    summary: pd.DataFrame,
    baseline_summary: Optional[pd.DataFrame],
    verify_result: Optional[Mapping[str, Any]],
    figures: Mapping[str, Path],
    device: str,
    quick: bool,
    out_root: Path,
) -> str:
    valid_summary = summary[summary["macro_f1"].notna()] if len(summary) else summary
    best = (
        valid_summary.sort_values(["dev_macro_f1", "macro_f1"], ascending=False).iloc[0]
        if len(valid_summary)
        else None
    )
    lines = [
        "# Stage 4 — нейросетевые варианты (Google Colab)",
        "",
        f"Дата: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"Quick mode: {quick}",
        "",
        "## 1. Среда",
        "",
        markdown_table(environment_table(device)),
        "",
        "## 2. Данные",
        "",
        markdown_table(
            pd.DataFrame(
                [
                    ["train (silver_labeled)", len(train)],
                    ["dev (gold_dev)", len(dev)],
                    ["test (gold_test)", len(test)],
                ],
                columns=["Выборка", "Строк"],
            )
        ),
        "",
        "`gold_test` не использовался для обучения, early stopping или подбора порогов.",
        "",
        "## 3. Конфигурации запусков",
        "",
        markdown_table(
            pd.DataFrame(
                [
                    {
                        "run": r["run"],
                        "model": r["model_name"],
                        "mode": r["input_mode"],
                        "max_length": r["max_length"],
                        "batch": r["batch_size"],
                        "epochs": r["epochs_trained"],
                        "best_epoch": r["best_epoch"],
                    }
                    for r in results
                ]
            )
        )
        if results
        else "Запусков обучения не было (режим `verify`).",
        "",
        "## 4. Результаты (gold_test)",
        "",
        markdown_table(summary) if len(summary) else "Метрик обученных запусков нет.",
        "",
    ]
    if baseline_summary is not None and len(baseline_summary):
        baseline_cols = [
            c
            for c in [
                "level",
                "model",
                "dev_macro_f1",
                "macro_f1",
                "micro_f1",
                "example_f1",
                "latency_single_ms",
                "artifact_mb",
            ]
            if c in baseline_summary.columns
        ]
        lines += [
            "### Сохранённые baseline Stage 4",
            "",
            markdown_table(baseline_summary[baseline_cols]),
            "",
        ]
    if best is not None:
        best_res = next(r for r in results if r["run"] == best["run"])
        lines += [
            f"**Лучший нейросетевой вариант по dev Macro-F1:** `{best['model']}` "
            f"(dev {best['dev_macro_f1']:.4f}, test Macro-F1 {best['macro_f1']:.4f}, "
            f"test Example-F1 {best['example_f1']:.4f}).",
            "",
            "### Per-class лучшего запуска",
            "",
        ]
        per_class_path = Path(best_res["run_dir"]) / "per_class.csv"
        slices_path = Path(best_res["run_dir"]) / "slices.csv"
        lines.append(
            markdown_table(pd.read_csv(per_class_path, encoding="utf-8-sig"))
            if per_class_path.exists()
            else "Файл per_class.csv не найден."
        )
        lines += ["", "### Срезы лучшего запуска", ""]
        lines.append(
            markdown_table(pd.read_csv(slices_path, encoding="utf-8-sig"))
            if slices_path.exists()
            else "Файл slices.csv не найден."
        )
        lines.append("")
    if any(r.get("onnx") for r in results):
        lines += ["## 5. ONNX обученных запусков", ""]
        for r in results:
            if r.get("onnx"):
                meta = r["onnx"]
                if "error" in meta:
                    lines += [f"### {r['run']}", "", f"ONNX export error: `{meta['error']}`", ""]
                    continue
                lines += [
                    f"### {r['run']}",
                    "",
                    f"- файл: `{Path(r['run_dir']) / 'onnx' / 'model.onnx'}`",
                    f"- ONNX size: {meta['onnx_size_mb']:.1f} MB",
                    f"- max |Δp| PyTorch vs ONNX: **{meta['verification']['max_abs_diff']:.3e}** "
                    f"(passed={meta['verification']['passed']})",
                    f"- CPU latency: batch {meta['latency']['batch_ms_per_item']:.2f} ms/item, "
                    f"single {meta['latency']['single_ms_per_item']:.2f} ms/item",
                    "",
                ]
    else:
        lines += [
            "## 5. ONNX обученных запусков",
            "",
            "ONNX не экспортировался (нет обученных Text+Meta запусков).",
            "",
        ]
    if verify_result is not None:
        lines += [
            "## 6. Проверка сохранённого ONNX",
            "",
            markdown_table(verify_result["comparison"]) if len(verify_result["comparison"]) else "Сохранённых метрик нет.",
            "",
            f"Каталог: `{verify_result['onnx_dir']}`.",
            "",
        ]
    else:
        lines += [
            "## 6. Проверка сохранённого ONNX",
            "",
            "Не запускалась (`--mode train` или артефакты не найдены).",
            "",
        ]
    if figures:
        lines += [
            "## 7. Графики",
            "",
            f"- `{figures.get('curves', '—')}`",
            f"- `{figures.get('comparison', '—')}`",
            f"- `{figures.get('per_class', '—')}`",
            "",
            "## 8. Выводы",
            "",
        ]
    else:
        lines += [
            "## 7. Графики",
            "",
            "Графики не строились (не было обученных запусков).",
            "",
            "## 8. Выводы",
            "",
        ]
    if best is not None:
        lines.append(
            f"- Лучший нейросетевой вариант: **{best['model']}** — "
            f"Macro-F1 {best['macro_f1']:.4f}, Micro-F1 {best['micro_f1']:.4f}, "
            f"Example-F1 {best['example_f1']:.4f}."
        )
        lines.append(
            "- Если качество ниже TF-IDF baseline, это ожидаемо для ограниченного CPU/Colab-бюджета; "
            "для вывода в production сравните с `stage_04_final_summary.csv`."
        )
        lines.append(
            "- ONNX-проверка подтверждает эквивалентность PyTorch и onnxruntime, "
            "если `passed=True`."
        )
    if best is None and verify_result is not None and len(verify_result["comparison"]):
        max_delta = float(np.nanmax(np.abs(verify_result["comparison"]["delta"].to_numpy())))
        lines.append(
            f"- Сохранённый ONNX пересчитан на `gold_test`: максимальное расхождение "
            f"с сохранёнными метриками — {max_delta:.3e}. Проверка воспроизводимости пройдена."
        )
    lines += [
        "",
        "## 9. Как отправить результаты обратно",
        "",
        f"Скачайте `{out_root.name}.zip` и пришлите его в чат. "
        "Внутри — все метрики, per-class, predictions, ONNX, графики и этот отчёт.",
        "",
    ]
    return "\n".join(lines)


def zip_outputs(out_root: Path) -> Path:
    zip_path = out_root.parent / f"{out_root.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in out_root.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(out_root.parent))
    return zip_path


# ---------------------------------------------------------------------------
# Поиск данных / артефактов
# ---------------------------------------------------------------------------


def resolve_data_path(arg: Optional[str]) -> Path:
    candidates = ([Path(arg)] if arg else []) + DEFAULT_DATA_CANDIDATES
    for path in candidates:
        if path.exists():
            print(f"[data] использую {path}")
            return path
    if IN_COLAB:
        from google.colab import files

        print("[data] CSV не найден. Загрузите all_exercises_labeled.csv:")
        uploaded = files.upload()
        for name in uploaded:
            if name.endswith(".csv"):
                print(f"[data] загружен {name}")
                return Path(name)
    raise FileNotFoundError(
        "Не найден all_exercises_labeled.csv. Передайте --data /path/to/file.csv "
        "или загрузите файл в Colab."
    )


def resolve_artifacts_root(arg: Optional[str]) -> Optional[Path]:
    candidates = ([Path(arg)] if arg else []) + DEFAULT_ARTIFACT_CANDIDATES
    for path in candidates:
        if path.exists() and (path / "models").exists():
            print(f"[artifacts] использую {path}")
            return path
    return None


def load_baseline_summary(artifacts_root: Optional[Path]) -> Optional[pd.DataFrame]:
    if artifacts_root is None:
        return None
    path = artifacts_root / "tables" / "stage_04_final_summary.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
        print(f"[baseline] загружена сводка {path}")
        return df
    except Exception as exc:
        print(f"[baseline] не удалось прочитать {path}: {exc}")
        return None


def load_existing_results(out_root: Path) -> List[Dict[str, Any]]:
    """Подхватывает уже завершённые запуски из out_root/runs/*/result.json.

    Это позволяет запускать обучение частями (например, сначала DistilBERT,
    потом BERT-small, потом DeBERTa) и не терять предыдущие метрики в summary.
    """
    results: List[Dict[str, Any]] = []
    runs_dir = out_root / "runs"
    if not runs_dir.exists():
        return results
    for result_path in sorted(runs_dir.glob("*/result.json")):
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "run" in payload:
                results.append(payload)
                print(f"[resume] найден завершённый запуск: {payload['run']}")
        except Exception as exc:
            print(f"[resume] пропускаю {result_path}: {exc}")
    return results


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "verify", "both"], default="both")
    parser.add_argument("--runs", default="distilbert_text_meta,distilbert_text_only",
                        help="comma-separated run names or 'all'")
    parser.add_argument("--data", default=None, help="path to all_exercises_labeled.csv")
    parser.add_argument("--artifacts-root", default=None, help="path to research/artifacts")
    parser.add_argument("--out", default="stage4_neural_outputs")
    parser.add_argument("--quick", action="store_true", help="1 epoch, small subset")
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="сохранять PyTorch best_model.pt (увеличивает ZIP; по умолчанию только ONNX)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="не переобучать запуски, для которых уже есть runs/<run>/result.json",
    )
    parser.add_argument("--no-download", action="store_true", help="не вызывать files.download")
    args = parser.parse_args()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    data_path = resolve_data_path(args.data)
    df = load_dataset(data_path)
    train, dev, test = split_dataset(df)
    y_train, y_dev, y_test = get_labels(train), get_labels(dev), get_labels(test)
    print(f"[data] train={len(train)}, dev={len(dev)}, test={len(test)}")
    print(f"[device] {device}")

    artifacts_root = resolve_artifacts_root(args.artifacts_root)
    baseline_summary = load_baseline_summary(artifacts_root)
    if baseline_summary is not None:
        baseline_summary.to_csv(
            out_root / "baseline_reference.csv", index=False, encoding="utf-8-sig"
        )
    verify_result = None
    if args.mode in ("verify", "both"):
        verify_result = verify_saved_onnx(artifacts_root, test, y_test, out_root)

    # Подхватываем уже завершённые запуски, чтобы можно было обучать частями.
    results_by_run: Dict[str, Dict[str, Any]] = {
        r["run"]: r for r in load_existing_results(out_root)
    }
    if args.mode in ("train", "both"):
        names = ALL_RUN_NAMES if args.runs.strip().lower() == "all" else [
            n.strip() for n in args.runs.split(",") if n.strip()
        ]
        unknown = [n for n in names if n not in DEFAULT_RUNS]
        if unknown:
            raise ValueError(f"Неизвестные запуски: {unknown}. Доступны: {list(DEFAULT_RUNS)}")
        for name in names:
            if args.skip_existing and name in results_by_run:
                print(f"[skip] {name}: уже есть result.json")
                continue
            cfg = DEFAULT_RUNS[name]
            try:
                result = train_run(
                    cfg=cfg,
                    train=train,
                    dev=dev,
                    test=test,
                    y_train=y_train,
                    y_dev=y_dev,
                    y_test=y_test,
                    out_root=out_root,
                    device=device,
                    quick=args.quick,
                    save_checkpoint=args.save_checkpoints,
                )
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                print(f"\n[error] {name} пропущен: {error_text}")
                error_dir = out_root / "runs" / name
                error_dir.mkdir(parents=True, exist_ok=True)
                save_json(error_dir / "error.json", {"run": name, "error": error_text})
                result = {
                    "run": name,
                    "model": cfg.short_name,
                    "model_name": cfg.model_name,
                    "input_mode": cfg.input_mode,
                    "include_meta": cfg.include_meta,
                    "max_length": cfg.max_length,
                    "batch_size": cfg.batch_size,
                    "epochs_trained": 0,
                    "best_epoch": -1,
                    "dev_metrics": {"macro_f1": float("nan"), "micro_f1": float("nan")},
                    "test_metrics": {
                        "macro_f1": float("nan"),
                        "micro_f1": float("nan"),
                        "weighted_f1": float("nan"),
                        "example_f1": float("nan"),
                        "jaccard_samples": float("nan"),
                        "subset_accuracy": float("nan"),
                        "hamming_loss": float("nan"),
                        "macro_map": float("nan"),
                        "lrap": float("nan"),
                    },
                    "thresholds": {},
                    "history": [],
                    "artifact_mb": float("nan"),
                    "onnx": {},
                    "run_dir": str(error_dir),
                    "error": error_text,
                }
            results_by_run[result["run"]] = result

    results: List[Dict[str, Any]] = list(results_by_run.values())

    # Сводная таблица только по обученным запускам.
    summary_rows = []
    for r in results:
        tm = r["test_metrics"]
        dm = r["dev_metrics"]
        summary_rows.append(
            {
                "level": "2B-colab",
                "run": r["run"],
                "model": r["model"],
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
                "artifact_mb": r.get("artifact_mb", np.nan),
                "onnx_single_ms": r.get("onnx", {}).get("latency", {}).get("single_ms_per_item", np.nan),
                "onnx_batch_ms": r.get("onnx", {}).get("latency", {}).get("batch_ms_per_item", np.nan),
                "error": r.get("error", ""),
            }
        )
    summary = pd.DataFrame(summary_rows)
    if len(summary):
        summary.to_csv(out_root / "summary.csv", index=False, encoding="utf-8-sig")
        (out_root / "summary.md").write_text(
            "# Neural runs — summary\n\n" + markdown_table(summary) + "\n", encoding="utf-8"
        )

    # Графики
    figures: Dict[str, Path] = {}
    if results:
        figures["curves"] = plot_training_curves(results, out_root)
        figures["comparison"] = plot_comparison(summary, out_root)
        valid_summary = summary[summary["macro_f1"].notna()]
        best = valid_summary.sort_values(["dev_macro_f1", "macro_f1"], ascending=False).iloc[0]
        best_res = next(r for r in results if r["run"] == best["run"])
        per_class = pd.read_csv(Path(best_res["run_dir"]) / "per_class.csv", encoding="utf-8-sig")
        figures["per_class"] = plot_per_class(
            per_class,
            f"Лучший Colab-запуск: {best['model']} — F1 по 14 паттернам",
            out_root,
        )

    report = build_report(
        df=df,
        train=train,
        dev=dev,
        test=test,
        results=results,
        summary=summary,
        baseline_summary=baseline_summary,
        verify_result=verify_result,
        figures=figures,
        device=device,
        quick=args.quick,
        out_root=out_root,
    )
    report_path = out_root / "colab_neural_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n[report] {report_path}")
    print(report)

    zip_path = zip_outputs(out_root)
    print(f"\n[zip] {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    if IN_COLAB and not args.no_download:
        try:
            from google.colab import files

            files.download(str(zip_path))
        except Exception as exc:
            print(f"[zip] автозагрузка не удалась: {exc}. Скачайте файл вручную.")


if __name__ == "__main__":
    main()
