"""
Standalone training script (no external config or side effects).

Usage (from project root):
  python -m src.new_train

This script embeds all parameters below and saves outputs to `outputs/new_train/`.
It does not modify or depend on other project config files.
"""

import os
import logging
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed,
)


# ---------------- Parameters (edit here) ----------------
@dataclass
class Params:
    # Data
    dataset_dir: str = "data/sample"  # expects train.csv, dev.csv, test.csv with columns: text,label
    text_column: str = "text"
    label_column: str = "label"

    # Model
    # Prefer local checkpoint if available; otherwise use a hub model id
    local_model_dir: str = "outputs/wwm/best"
    hub_model_id: str = "bert-base-chinese"  # alternative: "hfl/chinese-bert-wwm-ext"
    num_labels: int = 3
    id2label: Dict[int, str] = None  # set in __post_init__
    label2id: Dict[str, int] = None  # set in __post_init__

    # Training
    output_dir: str = "outputs/new_train"
    max_length: int = 256
    batch_size: int = 16
    num_epochs: int = 3
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    seed: int = 42
    logging_steps: int = 50
    save_total_limit: int = 2
    metric_for_best_model: str = "f1"
    greater_is_better: bool = True
    fp16: bool = False
    bf16: bool = False

    def __post_init__(self):
        if self.id2label is None:
            self.id2label = {0: "负面", 1: "正面", 2: "中性"}
        if self.label2id is None:
            self.label2id = {v: k for k, v in self.id2label.items()}


P = Params()


# ---------------- Utilities ----------------
def _abs_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    return os.path.abspath(os.path.join(here, path))


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _init_logging() -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )


def _load_splits(dataset_dir: str, *, text_col: str, label_col: str) -> DatasetDict:
    def read_csv(path: str) -> Dataset:
        df = pd.read_csv(path)
        if text_col not in df.columns:
            raise ValueError(f"Missing text column: {text_col}")
        if label_col in df.columns:
            df[label_col] = df[label_col].astype("int64")
        return Dataset.from_pandas(df, preserve_index=False)

    train = read_csv(os.path.join(dataset_dir, "train.csv"))
    dev = read_csv(os.path.join(dataset_dir, "dev.csv"))
    test = read_csv(os.path.join(dataset_dir, "test.csv"))
    return DatasetDict(train=train, validation=dev, test=test)


def _build_tokenize_fn(tokenizer, *, max_length: int, text_col: str):
    def fn(batch: Dict[str, List[str]]):
        return tokenizer(batch[text_col], max_length=max_length, truncation=True, padding=False)
    return fn


def _compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    if isinstance(logits, (list, tuple)):
        logits = logits[0]
    preds = np.asarray(logits).argmax(axis=-1)
    labels = np.asarray(labels)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"accuracy": float(acc), "precision": float(p), "recall": float(r), "f1": float(f1)}


def _load_model_and_tokenizer() -> tuple:
    """Load tokenizer and model. Prefer local dir if exists, else download from hub."""
    local_dir = _abs_path(P.local_model_dir)
    if os.path.isdir(local_dir):
        tok = AutoTokenizer.from_pretrained(local_dir, use_fast=True, local_files_only=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            local_dir,
            local_files_only=True,
            ignore_mismatched_sizes=True,
            num_labels=P.num_labels,
            id2label=P.id2label,
            label2id=P.label2id,
        )
        return tok, mdl
    # fallback to hub
    tok = AutoTokenizer.from_pretrained(P.hub_model_id, use_fast=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        P.hub_model_id,
        num_labels=P.num_labels,
        id2label=P.id2label,
        label2id=P.label2id,
    )
    return tok, mdl


def main() -> None:
    _init_logging()
    set_seed(P.seed)

    abs_output = _abs_path(P.output_dir)
    abs_dataset = _abs_path(P.dataset_dir)
    _ensure_dir(abs_output)

    tokenizer, model = _load_model_and_tokenizer()

    # Data
    ds = _load_splits(abs_dataset, text_col=P.text_column, label_col=P.label_column)
    tokenize_fn = _build_tokenize_fn(tokenizer, max_length=P.max_length, text_col=P.text_column)
    ds_tok = ds.map(tokenize_fn, batched=True, remove_columns=[P.text_column])
    if P.label_column in ds_tok["train"].column_names and P.label_column != "labels":
        ds_tok = ds_tok.rename_column(P.label_column, "labels")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Training args
    training_args = TrainingArguments(
        output_dir=abs_output,
        per_device_train_batch_size=P.batch_size,
        per_device_eval_batch_size=P.batch_size,
        learning_rate=P.lr,
        weight_decay=P.weight_decay,
        warmup_ratio=P.warmup_ratio,
        num_train_epochs=P.num_epochs,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=P.save_total_limit,
        metric_for_best_model=P.metric_for_best_model,
        greater_is_better=P.greater_is_better,
        load_best_model_at_end=True,
        logging_steps=P.logging_steps,
        fp16=P.fp16,
        bf16=P.bf16,
        report_to=["none"],
        save_safetensors=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok.get("validation") or ds_tok["train"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    logging.info("Start training ...")
    trainer.train()
    logging.info("Evaluating best model ...")
    metrics = trainer.evaluate()
    logging.info({k: float(v) for k, v in metrics.items()})

    # Save best checkpoint to outputs/new_train/best
    best_dir = os.path.join(abs_output, "best")
    _ensure_dir(best_dir)
    trainer.model.save_pretrained(best_dir, safe_serialization=False)
    if trainer.tokenizer is not None:
        trainer.tokenizer.save_pretrained(best_dir)

    # Persist label mapping for downstream use
    try:
        import json
        with open(os.path.join(best_dir, "labels.json"), "w", encoding="utf-8") as f:
            json.dump({"id2label": P.id2label, "label2id": P.label2id}, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    # Save training curves (loss/F1) if matplotlib is available
    try:
        import csv
        log_hist = getattr(trainer.state, "log_history", None) or []
        # Always export a CSV for analysis
        csv_path = os.path.join(abs_output, "training_logs.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "epoch", "loss", "eval_loss", "eval_f1"]) 
            writer.writeheader()
            for r in log_hist:
                writer.writerow({
                    "step": r.get("step"),
                    "epoch": r.get("epoch"),
                    "loss": r.get("loss"),
                    "eval_loss": r.get("eval_loss"),
                    "eval_f1": r.get("eval_f1"),
                })
        try:
            import matplotlib.pyplot as plt  # type: ignore
            steps, losses = [], []
            epochs_f1, f1s = [], []
            epochs_eloss, eloss = [], []
            for r in log_hist:
                if "loss" in r and "step" in r:
                    steps.append(int(r.get("step")))
                    losses.append(float(r.get("loss")))
                if "eval_f1" in r and "epoch" in r:
                    epochs_f1.append(float(r.get("epoch")))
                    f1s.append(float(r.get("eval_f1")))
                if "eval_loss" in r and "epoch" in r:
                    epochs_eloss.append(float(r.get("epoch")))
                    eloss.append(float(r.get("eval_loss")))
            if steps or epochs_f1:
                plt.figure(figsize=(9, 4.8))
                ax1 = plt.gca()
                if steps:
                    ax1.plot(steps, losses, label="train_loss", color="#2563eb")
                    ax1.set_xlabel("step")
                    ax1.set_ylabel("train_loss")
                if epochs_f1:
                    ax2 = ax1.twinx()
                    ax2.plot(epochs_f1, f1s, label="eval_f1", color="#10b981")
                    ax2.set_ylabel("eval_f1")
                if epochs_eloss:
                    ax3 = ax1.twinx()
                    # Offset right spine to avoid overlap
                    ax3.spines["right"].set_position(("axes", 1.08))
                    ax3.plot(epochs_eloss, eloss, label="eval_loss", color="#f59e0b")
                    ax3.set_ylabel("eval_loss")
                plt.title("Training Curves")
                # Compose legend
                lines, labels = [], []
                for ax in plt.gcf().axes:
                    for line in ax.get_lines():
                        lines.append(line)
                    for lab in [l.get_label() for l in ax.get_lines()]:
                        labels.append(lab)
                if lines:
                    plt.legend(lines, labels, loc="best")
                out_png = os.path.join(abs_output, "training_curves.png")
                plt.tight_layout()
                plt.savefig(out_png, dpi=160)
                plt.close()
        except Exception:
            pass
    except Exception:
        pass

    logging.info(f"Best checkpoint saved to: {best_dir}")


if __name__ == "__main__":
    main()


