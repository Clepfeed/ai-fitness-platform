"""Этап 4, вторая половина — Уровень 2Б: fine-tuning компактного трансформера
и экспорт лучшей модели в ONNX.

Запуск из корня проекта:
    python research/scripts/train_transformer.py

Методика:
* train = ``silver_labeled`` (2459), dev = ``gold_dev`` (150), test = ``gold_test`` (300);
* ``gold_test`` не используется ни для обучения, ни для early stopping, ни для порогов;
* два режима: ``Enriched (Text-only)`` и ``Enriched (Text+Meta)``;
* BCEWithLogitsLoss с ``pos_weight = (N_neg / N_pos).clamp(max=15)``;
* Description Dropout p=0.35 на каждой эпохе (описание заменяется на "");
* лучший чекпоинт выбирается по dev Macro-F1 после подбора порогов на dev;
* лучшая Text+Meta модель экспортируется в ONNX (opset 17), проверяется
  onnxruntime на CPU и замеряется latency.

Выбор модели под железо:
* GPU -> ``microsoft/deberta-v3-small``;
* CPU-only -> компактный ``google/bert_uncased_L-4_H-512_A-8``
  (BERT-small, 4 слоя / hidden 512), ``max_length=96``, чтобы обучение
  двух режимов укладывалось в разумное время на CPU.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# Потоки CPU и HF-кэш настраиваем до импорта torch/transformers.
CPU_THREADS = max(1, os.cpu_count() or 8)
os.environ.setdefault("OMP_NUM_THREADS", str(CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(CPU_THREADS))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONHASHSEED", "42")

SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = SCRIPT_DIR.parent
HF_CACHE_DIR = RESEARCH_DIR / "data" / "caches" / "hf_cache"
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_utils as eu  # noqa: E402

RANDOM_SEED = eu.RANDOM_SEED
START_TIME = time.time()

# ---------------------------------------------------------------------------
# Гиперпараметры
# ---------------------------------------------------------------------------

MAX_LENGTH = 96
DESC_DROPOUT = 0.35
BATCH_SIZE = 64
EVAL_BATCH_SIZE = 64
EPOCHS = 4
PATIENCE = 1
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
ONNX_OPSET = 17

TRANSFORMER_MODELS_DIR = eu.MODELS_DIR / "transformer"
ONNX_DIR = eu.MODELS_DIR / "movement_classifier_onnx"


def log(message: str) -> None:
    elapsed = time.time() - START_TIME
    print(f"[{elapsed:7.1f}s] {message}", flush=True)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_model_name() -> Tuple[str, str, str]:
    """Возвращает (имя модели, устройство, короткое имя) под железо."""
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        log(f"GPU найден: {gpu}; используем microsoft/deberta-v3-small")
        return "microsoft/deberta-v3-small", "cuda", "DeBERTa-v3-small"
    log(
        "GPU не найден: CPU-only режим; используем google/bert_uncased_L-4_H-512_A-8 "
        "(BERT-small, 4 слоя / hidden 512), max_length=96 "
        "(компактный трансформер, разумное время обучения на CPU)"
    )
    return "google/bert_uncased_L-4_H-512_A-8", "cpu", "BERT-small"


# ---------------------------------------------------------------------------
# Dataset с Description Dropout
# ---------------------------------------------------------------------------


class ExerciseDataset(Dataset):
    """Предтокенизированный датасет с двумя вариантами текста.

    Для train на каждой эпохе с вероятностью ``desc_dropout`` выбирается
    вариант без Description (Title + метаданные), иначе — полный текст.
    Для dev/test всегда используется полный текст.
    """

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
        if len(self.input_ids_full) != len(self.labels):
            raise ValueError("Tokenized inputs and labels have different lengths")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        use_no_desc = self.training and self.desc_dropout > 0 and (
            np.random.random() < self.desc_dropout
        )
        if use_no_desc:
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


def build_texts_no_desc(df: pd.DataFrame, desc_mode: str, include_meta: bool) -> List[str]:
    """Тексты с принудительно пустым Description (Title + опционально meta)."""
    clone = df.copy()
    for col in ("Desc", "desc_enriched", "desc_effective"):
        if col in clone.columns:
            clone[col] = ""
    return eu.build_texts(clone, desc_mode=desc_mode, include_meta=include_meta)


# ---------------------------------------------------------------------------
# Инференс и обучение
# ---------------------------------------------------------------------------


class TransformerPredictor:
    """Обёртка model + tokenizer для latency и инференса на DataFrame."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        desc_mode: str,
        include_meta: bool,
        max_length: int = MAX_LENGTH,
        device: str = "cpu",
        batch_size: int = EVAL_BATCH_SIZE,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.desc_mode = desc_mode
        self.include_meta = include_meta
        self.max_length = max_length
        self.device = device
        self.batch_size = batch_size

    def predict_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.model.eval()
        chunks: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = list(texts[start : start + self.batch_size])
                enc = tokenize_texts(self.tokenizer, batch_texts, self.max_length)
                input_ids = enc["input_ids"].to(self.device)
                attention_mask = enc["attention_mask"].to(self.device)
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
                chunks.append(torch.sigmoid(logits).float().cpu().numpy())
        if not chunks:
            return np.zeros((0, eu.N_LABELS), dtype=np.float64)
        return np.vstack(chunks).astype(np.float64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        texts = eu.build_texts(
            X, desc_mode=self.desc_mode, include_meta=self.include_meta
        )
        return self.predict_texts(texts)


def make_loader(dataset: ExerciseDataset, training: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE if training else EVAL_BATCH_SIZE,
        shuffle=training,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    criterion: nn.Module,
    device: str,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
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


def make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int) -> Any:
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate_dev(
    model: nn.Module,
    dev_loader: DataLoader,
    y_dev: np.ndarray,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float], List[Dict[str, Any]]]:
    probs = predict_probs(model, dev_loader, device)
    thresholds, details = eu.tune_thresholds(y_dev, probs)
    pred = eu.apply_thresholds(probs, thresholds)
    metrics = eu.compute_metrics(y_dev, pred, probs)
    return probs, thresholds, metrics, details


def train_mode(
    df: pd.DataFrame,
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    y_dev: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    model_label: str,
    device: str,
    mode_name: str,
    include_meta: bool,
    pos_weight: torch.Tensor,
) -> Dict[str, Any]:
    desc_mode = "enriched"
    slug = eu.slugify(f"2B {mode_name}")
    log("=" * 90)
    log(f"Режим: {mode_name} | model={model_name} ({model_label}) | device={device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    texts_full_train = eu.build_texts(train, desc_mode=desc_mode, include_meta=include_meta)
    texts_no_desc_train = build_texts_no_desc(train, desc_mode=desc_mode, include_meta=include_meta)
    texts_dev = eu.build_texts(dev, desc_mode=desc_mode, include_meta=include_meta)
    texts_test = eu.build_texts(test, desc_mode=desc_mode, include_meta=include_meta)

    log("Токенизация train/dev/test ...")
    enc_train_full = tokenize_texts(tokenizer, texts_full_train, MAX_LENGTH)
    enc_train_no_desc = tokenize_texts(tokenizer, texts_no_desc_train, MAX_LENGTH)
    enc_dev = tokenize_texts(tokenizer, texts_dev, MAX_LENGTH)
    enc_test = tokenize_texts(tokenizer, texts_test, MAX_LENGTH)

    train_ds = ExerciseDataset(
        enc_train_full, enc_train_no_desc, y_train, desc_dropout=DESC_DROPOUT, training=True
    )
    dev_ds = ExerciseDataset(enc_dev, enc_dev, y_dev, desc_dropout=0.0, training=False)
    test_ds = ExerciseDataset(enc_test, enc_test, y_test, desc_dropout=0.0, training=False)

    train_loader = make_loader(train_ds, training=True)
    dev_loader = make_loader(dev_ds, training=False)
    test_loader = make_loader(test_ds, training=False)

    model_kwargs: Dict[str, Any] = {
        "num_labels": eu.N_LABELS,
        "problem_type": "multi_label_classification",
    }
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, attn_implementation="eager", **model_kwargs
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, **model_kwargs)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    total_steps = len(train_loader) * EPOCHS
    scheduler = make_scheduler(optimizer, total_steps)

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_score = -1.0
    best_epoch = -1
    best_thresholds: Optional[np.ndarray] = None
    best_threshold_details: List[Dict[str, Any]] = []
    best_dev_probs: Optional[np.ndarray] = None
    best_dev_metrics: Dict[str, float] = {}
    history: List[Dict[str, Any]] = []
    bad_epochs = 0

    mode_dir = TRANSFORMER_MODELS_DIR / slug
    mode_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device
        )
        dev_probs, thresholds, dev_metrics, details = evaluate_dev(
            model, dev_loader, y_dev, device
        )
        elapsed = time.perf_counter() - t0
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_macro_f1": dev_metrics["macro_f1"],
            "dev_micro_f1": dev_metrics["micro_f1"],
            "dev_example_f1": dev_metrics["example_f1"],
            "dev_hamming_loss": dev_metrics["hamming_loss"],
            "lr_end": float(scheduler.get_last_lr()[0]) if scheduler is not None else LEARNING_RATE,
            "seconds": elapsed,
        }
        history.append(record)
        log(
            f"  epoch {epoch}: loss={train_loss:.4f} | "
            f"dev Macro-F1={dev_metrics['macro_f1']:.4f}, "
            f"Micro-F1={dev_metrics['micro_f1']:.4f}, "
            f"Example-F1={dev_metrics['example_f1']:.4f} ({elapsed:.1f}s)"
        )

        score = (dev_metrics["macro_f1"], dev_metrics["micro_f1"])
        if score > (best_score, best_dev_metrics.get("micro_f1", -1.0)):
            best_score = float(dev_metrics["macro_f1"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_thresholds = thresholds.copy()
            best_threshold_details = details
            best_dev_probs = dev_probs
            best_dev_metrics = dev_metrics
            bad_epochs = 0
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": best_state,
                    "epoch": best_epoch,
                    "dev_metrics": best_dev_metrics,
                    "thresholds": dict(zip(eu.LABEL_COLS, map(float, thresholds))),
                },
                mode_dir / "best_model.pt",
            )
            log(f"  new best checkpoint (epoch {epoch}, dev Macro-F1={best_score:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                log(f"  early stopping после {epoch} эпох (patience={PATIENCE})")
                break

    if best_state is None or best_thresholds is None or best_dev_probs is None:
        raise RuntimeError("Training produced no best checkpoint")

    model.load_state_dict(best_state)
    model.to(device)
    log(
        f"  best epoch={best_epoch}, dev Macro-F1={best_dev_metrics['macro_f1']:.4f}; "
        "финальный инференс на gold_test ..."
    )

    dev_probs = predict_probs(model, dev_loader, device)
    test_probs = predict_probs(model, test_loader, device)
    predictor = TransformerPredictor(
        model=model,
        tokenizer=tokenizer,
        desc_mode=desc_mode,
        include_meta=include_meta,
        max_length=MAX_LENGTH,
        device=device,
        batch_size=EVAL_BATCH_SIZE,
    )
    run_name = f"Уровень 2Б — {model_label} | {mode_name}"
    extra = {
        "level": "2B",
        "family": "fine_tuned_transformer",
        "model_name": model_name,
        "model_label": model_label,
        "desc_mode": desc_mode,
        "input_mode": "Text+Meta" if include_meta else "Text-only",
        "include_meta": include_meta,
        "max_length": MAX_LENGTH,
        "desc_dropout": DESC_DROPOUT,
        "pos_weight_max": 15.0,
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "history": history,
        "device": device,
    }
    result = eu.evaluate_run(
        run_name=run_name,
        dev_probs=dev_probs,
        test_probs=test_probs,
        y_dev=y_dev,
        y_test=y_test,
        df_test=test,
        predict_proba=predictor.predict_proba,
        artifact=None,
        extra=extra,
    )

    # Размер артефакта — сохранённый state_dict (без joblib-обёртки).
    checkpoint_path = mode_dir / "best_model.pt"
    artifact_mb = checkpoint_path.stat().st_size / (1024.0 ** 2)
    tokenizer.save_pretrained(mode_dir)
    (mode_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    history_path = mode_dir / "training_history.json"
    result.update(
        {
            "level": "2B",
            "short_name": f"{model_label} | {mode_name}",
            "family": "fine_tuned_transformer",
            "classifier": f"{model_label} + linear head",
            "desc_mode": desc_mode,
            "input_mode": "Text+Meta" if include_meta else "Text-only",
            "include_meta": include_meta,
            "model_name": model_name,
            "model_label": model_label,
            "dev_probs": dev_probs,
            "test_probs": test_probs,
            "test_pred": eu.apply_thresholds(test_probs, result["thresholds"]),
            "artifact_mb": artifact_mb,
            "artifact_path": str(checkpoint_path),
            "best_epoch": best_epoch,
            "history": history,
            "model_obj": model,
            "tokenizer": tokenizer,
            "mode_dir": mode_dir,
            "history_path": history_path,
        }
    )

    # Обновляем metrics.json, чтобы в нём был честный размер артефакта.
    metrics_path = eu.PREDICTIONS_DIR / eu.slugify(run_name) / "metrics.json"
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        payload["artifact_mb"] = artifact_mb
        payload["model_name"] = model_name
        payload["max_length"] = MAX_LENGTH
        payload["desc_dropout"] = DESC_DROPOUT
        payload["best_epoch"] = best_epoch
        eu.save_json(metrics_path, payload)

    log(
        f"  test Macro-F1={result['test_metrics']['macro_f1']:.4f}, "
        f"Example-F1={result['test_metrics']['example_f1']:.4f}, "
        f"latency={result['latency']['batch_ms_per_item']:.2f} ms/item"
    )
    return result


# ---------------------------------------------------------------------------
# ONNX export + проверка + latency
# ---------------------------------------------------------------------------


class LogitsWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_onnx_and_verify(
    best_result: Dict[str, Any],
    test: pd.DataFrame,
    test_probs: np.ndarray,
) -> Dict[str, Any]:
    import onnxruntime as ort

    model: nn.Module = best_result["model_obj"]
    tokenizer = best_result["tokenizer"]
    model.eval()
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = ONNX_DIR / "model.onnx"

    log("=" * 90)
    log(f"Экспорт в ONNX (opset={ONNX_OPSET}) -> {onnx_path}")
    wrapper = LogitsWrapper(model).eval()
    dummy_ids = torch.zeros((2, MAX_LENGTH), dtype=torch.long)
    dummy_mask = torch.ones((2, MAX_LENGTH), dtype=torch.long)
    with torch.inference_mode():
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
            opset_version=ONNX_OPSET,
            do_constant_folding=True,
            export_params=True,
            verbose=False,
            dynamo=False,
        )
    log(f"  ONNX сохранён: {onnx_path.stat().st_size / 1e6:.1f} MB")

    tokenizer.save_pretrained(ONNX_DIR)
    model_label = best_result.get("model_label", "BERT-small")
    thresholds_payload = {
        "model": f"{model_label} | Enriched (Text+Meta)",
        "thresholds": dict(
            zip(eu.LABEL_COLS, map(float, best_result["thresholds"]))
        ),
        "grid": {
            "min": eu.THRESHOLD_MIN,
            "max": eu.THRESHOLD_MAX,
            "step": eu.THRESHOLD_STEP,
        },
        "min_one_label": eu.MIN_ONE_LABEL,
        "max_length": MAX_LENGTH,
        "input_mode": "Text+Meta",
        "desc_field": "desc_effective",
    }
    eu.save_json(ONNX_DIR / "thresholds.json", thresholds_payload)
    (ONNX_DIR / "label_names.json").write_text(
        json.dumps(eu.LABEL_COLS, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # --- проверка ORT vs PyTorch на всех 300 строках gold_test ---------------
    log("Проверка ONNX Runtime vs PyTorch на gold_test ...")
    texts = eu.build_texts(test, desc_mode="enriched", include_meta=True)
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_names = {inp.name for inp in session.get_inputs()}
    ort_probs_chunks: List[np.ndarray] = []
    for start in range(0, len(texts), EVAL_BATCH_SIZE):
        batch_texts = texts[start : start + EVAL_BATCH_SIZE]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=MAX_LENGTH,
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
        "p99_abs_diff": float(np.percentile(diff, 99)),
        "tol": 1e-4,
        "passed": bool(diff.max() < 1e-4),
        "provider": "CPUExecutionProvider",
        "opset": ONNX_OPSET,
        "onnx_size_mb": float(onnx_path.stat().st_size / 1e6),
    }
    log(
        f"  max abs diff={verification['max_abs_diff']:.3e}, "
        f"mean abs diff={verification['mean_abs_diff']:.3e}, "
        f"passed={verification['passed']}"
    )
    if not verification["passed"]:
        raise RuntimeError(
            f"ONNX verification failed: max abs diff {verification['max_abs_diff']} >= 1e-4"
        )

    # --- latency ONNX CPU ---------------------------------------------------
    log("Замер ONNX CPU latency (batch 300 + single 300) ...")
    for i in range(3):
        _ort_predict(session, tokenizer, [texts[i]], input_names)
    t0 = time.perf_counter()
    _ort_predict(session, tokenizer, texts, input_names)
    batch_total_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    for text in texts:
        _ort_predict(session, tokenizer, [text], input_names)
    single_total_ms = (time.perf_counter() - t0) * 1000.0
    latency = {
        "n_items": len(texts),
        "batch_total_ms": batch_total_ms,
        "batch_ms_per_item": batch_total_ms / len(texts),
        "single_total_ms": single_total_ms,
        "single_ms_per_item": single_total_ms / len(texts),
        "provider": "CPUExecutionProvider",
        "includes_tokenization": True,
        "threads": CPU_THREADS,
    }
    log(
        f"  ONNX latency: batch={latency['batch_ms_per_item']:.2f} ms/item, "
        f"single={latency['single_ms_per_item']:.2f} ms/item"
    )

    meta = {
        "model_name": best_result.get("model_name", "google/bert_uncased_L-4_H-512_A-8"),
        "model_label": model_label,
        "architecture": (
            f"{model_label} ({best_result.get('model_name', 'google/bert_uncased_L-4_H-512_A-8')}); "
            "multi-label head на 14 паттернов"
        ),
        "export_mode": "torch.onnx.export",
        "export_device": "cpu",
        "opset": ONNX_OPSET,
        "max_length": MAX_LENGTH,
        "input_mode": "Text+Meta",
        "desc_mode": "enriched",
        "desc_dropout": DESC_DROPOUT,
        "labels": eu.LABEL_COLS,
        "thresholds": dict(zip(eu.LABEL_COLS, map(float, best_result["thresholds"]))),
        "dev_metrics": best_result["dev_metrics"],
        "test_metrics": best_result["test_metrics"],
        "verification": verification,
        "latency": latency,
        "artifact_files": [
            "model.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "thresholds.json",
            "label_names.json",
            "model_meta.json",
            "onnx_verification.json",
        ],
    }
    eu.save_json(ONNX_DIR / "model_meta.json", meta)
    eu.save_json(ONNX_DIR / "onnx_verification.json", verification)
    return {"verification": verification, "latency": latency, "path": str(onnx_path), "meta": meta}


def _ort_predict(
    session: Any,
    tokenizer: Any,
    texts: Sequence[str],
    input_names: set,
) -> np.ndarray:
    enc = tokenizer(
        list(texts),
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors="np",
    )
    feeds = {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
    }
    feeds = {k: v for k, v in feeds.items() if k in input_names}
    return session.run(["logits"], feeds)[0]


# ---------------------------------------------------------------------------
# Сводка и main
# ---------------------------------------------------------------------------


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
                "best_epoch": r.get("best_epoch", np.nan),
                "fallback_rows": tm.get("fallback_rows", 0),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    set_seeds()
    torch.set_num_threads(CPU_THREADS)
    for d in (eu.MODELS_DIR, eu.TABLES_DIR, eu.PREDICTIONS_DIR, eu.REPORTS_DIR, TRANSFORMER_MODELS_DIR, ONNX_DIR):
        d.mkdir(parents=True, exist_ok=True)

    model_name, device, model_label = pick_model_name()
    log(f"torch={torch.__version__}, threads={CPU_THREADS}, HF_HOME={HF_CACHE_DIR}")

    df = eu.load_dataset()
    train, dev, test = eu.split_dataset(df)
    y_train = eu.get_labels(train)
    y_dev = eu.get_labels(dev)
    y_test = eu.get_labels(test)
    log(f"Данные: train={len(train)}, dev={len(dev)}, test={len(test)}")

    n_pos = y_train.sum(axis=0).astype(np.float64)
    n_neg = len(y_train) - n_pos
    pos_weight_np = np.clip(n_neg / np.maximum(n_pos, 1.0), 1.0, 15.0)
    pos_weight = torch.tensor(pos_weight_np, dtype=torch.float32)
    pos_weight_table = pd.DataFrame(
        {
            "label": eu.LABEL_COLS,
            "positive": n_pos.astype(int),
            "negative": n_neg.astype(int),
            "pos_weight": pos_weight_np,
        }
    )
    log("pos_weight (train):\n" + eu.markdown_table(pos_weight_table))

    results: List[Dict[str, Any]] = []
    for mode_name, include_meta in (
        ("Enriched (Text-only)", False),
        ("Enriched (Text+Meta)", True),
    ):
        result = train_mode(
            df=df,
            train=train,
            dev=dev,
            test=test,
            y_train=y_train,
            y_dev=y_dev,
            y_test=y_test,
            model_name=model_name,
            model_label=model_label,
            device=device,
            mode_name=mode_name,
            include_meta=include_meta,
            pos_weight=pos_weight,
        )
        results.append(result)

    # Экспортируем именно Enriched Text+Meta (требование этапа).
    best_text_meta = next(r for r in results if r["include_meta"])
    onnx_info = export_onnx_and_verify(
        best_text_meta, test, best_text_meta["test_probs"]
    )

    summary = summary_frame(results)
    summary_path = eu.TABLES_DIR / "stage_04b_transformer_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    (eu.TABLES_DIR / "stage_04b_transformer_summary.md").write_text(
        "# Stage 4B — fine-tuned transformer (gold_test)\n\n"
        + eu.markdown_table(summary)
        + "\n",
        encoding="utf-8",
    )

    payload = {
        "model_name": model_name,
        "model_label": model_label,
        "device": device,
        "max_length": MAX_LENGTH,
        "desc_dropout": DESC_DROPOUT,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "epochs_max": EPOCHS,
        "patience": PATIENCE,
        "pos_weight": dict(zip(eu.LABEL_COLS, map(float, pos_weight_np))),
        "modes": {
            r["short_name"]: {
                "input_mode": r["input_mode"],
                "include_meta": r["include_meta"],
                "dev_metrics": r["dev_metrics"],
                "test_metrics": r["test_metrics"],
                "thresholds": dict(zip(eu.LABEL_COLS, map(float, r["thresholds"]))),
                "latency": r["latency"],
                "artifact_mb": r["artifact_mb"],
                "best_epoch": r["best_epoch"],
                "history": r["history"],
                "run_dir": str(eu.PREDICTIONS_DIR / eu.slugify(r["run_name"])),
                "artifact_path": r["artifact_path"],
            }
            for r in results
        },
        "onnx": onnx_info,
    }
    eu.save_json(eu.MODELS_DIR / "transformer_results.json", payload)

    # Ablation-контраст Text-only -> Text+Meta для L2B.
    mode_metrics = {r["input_mode"]: r["test_metrics"] for r in results}
    contrast_rows = []
    for metric in eu.METRIC_ORDER:
        a = mode_metrics.get("Text-only", {}).get(metric, np.nan)
        b = mode_metrics.get("Text+Meta", {}).get(metric, np.nan)
        contrast_rows.append(
            {"metric": metric, "Text-only": a, "Text+Meta": b, "Delta Meta-Text": b - a}
        )
    contrast = pd.DataFrame(contrast_rows)
    contrast.to_csv(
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
    print(f"\nГотово за {time.time() - START_TIME:.1f}s")


if __name__ == "__main__":
    main()
