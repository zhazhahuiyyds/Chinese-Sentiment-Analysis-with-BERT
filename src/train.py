import argparse
import os
import logging
from typing import Dict, Any, Optional, List

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed,
    EarlyStoppingCallback,
)

try:
    from .config import ProjectConfig
    from .data import load_csv_splits, build_tokenize_fn, build_tokenize_fn_wordseg
    from .metrics import compute_classification_metrics
    from .utils import to_abs_path, ensure_dir, init_logging, set_global_seed
except Exception:  # pragma: no cover
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.config import ProjectConfig
    from src.data import load_csv_splits, build_tokenize_fn, build_tokenize_fn_wordseg
    from src.metrics import compute_classification_metrics
    from src.utils import to_abs_path, ensure_dir, init_logging, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Chinese BERT sentiment classifier")
    parser.add_argument("--model_name", type=str, default=ProjectConfig.model_name)
    parser.add_argument("--dataset_dir", type=str, default=ProjectConfig.dataset_dir)
    parser.add_argument("--output_dir", type=str, default=ProjectConfig.output_dir)
    parser.add_argument("--max_length", type=int, default=ProjectConfig.max_length)
    parser.add_argument("--batch_size", type=int, default=ProjectConfig.batch_size)
    parser.add_argument("--num_epochs", type=int, default=ProjectConfig.num_epochs)
    parser.add_argument("--lr", type=float, default=ProjectConfig.lr)
    parser.add_argument("--weight_decay", type=float, default=ProjectConfig.weight_decay)
    parser.add_argument("--warmup_ratio", type=float, default=ProjectConfig.warmup_ratio)
    parser.add_argument("--seed", type=int, default=ProjectConfig.seed)
    parser.add_argument("--fp16", action="store_true", default=ProjectConfig.fp16)
    parser.add_argument("--bf16", action="store_true", default=ProjectConfig.bf16)
    parser.add_argument("--eval_strategy", type=str, default=ProjectConfig.eval_strategy)
    parser.add_argument("--save_strategy", type=str, default=ProjectConfig.save_strategy)
    parser.add_argument("--save_total_limit", type=int, default=ProjectConfig.save_total_limit)
    parser.add_argument("--metric_for_best_model", type=str, default=ProjectConfig.metric_for_best_model)
    parser.add_argument(
        "--greater_is_better",
        type=lambda x: str(x).lower() in ("1", "true", "t", "yes", "y"),
        default=ProjectConfig.greater_is_better,
        help="Whether a higher metric is better for model selection (true/false)",
    )
    parser.add_argument("--logging_steps", type=int, default=ProjectConfig.logging_steps)
    parser.add_argument("--gradient_accumulation", type=int, default=ProjectConfig.gradient_accumulation)
    parser.add_argument("--push_to_hub", action="store_true", default=ProjectConfig.push_to_hub)
    parser.add_argument("--hub_model_id", type=str, default=ProjectConfig.hub_model_id)
    # Tokenization & tuning options
    parser.add_argument("--tokenize_by_word", action="store_true", default=ProjectConfig.tokenize_by_word)
    parser.add_argument("--segmenter", type=str, default=ProjectConfig.segmenter)
    parser.add_argument("--tune", action="store_true", default=ProjectConfig.tune)
    parser.add_argument("--tune_trials", type=int, default=ProjectConfig.tune_trials)
    parser.add_argument("--tune_max_epochs", type=int, default=ProjectConfig.tune_max_epochs)
    parser.add_argument("--tune_include_lr", action="store_true", default=ProjectConfig.tune_include_lr)
    return parser.parse_args()


def build_trainer(args: argparse.Namespace, *, override_epochs: Optional[float] = None, output_dir_override: Optional[str] = None) -> Trainer:
    # Paths
    abs_output_dir = to_abs_path(output_dir_override or args.output_dir)
    abs_dataset_dir = to_abs_path(args.dataset_dir)
    ensure_dir(abs_output_dir)

    # Seed
    set_global_seed(int(args.seed))
    set_seed(int(args.seed))

    # Model & tokenizer with offline fallback
    def _load_model_and_tokenizer(model_name: str):
        errors: List[str] = []
        # try local directory first if it exists
        try:
            local_path = to_abs_path(model_name)
            if os.path.isdir(local_path):
                tok = AutoTokenizer.from_pretrained(local_path, use_fast=True, local_files_only=True)
                mdl = AutoModelForSequenceClassification.from_pretrained(
                    local_path,
                    local_files_only=True,
                    ignore_mismatched_sizes=True,
                    num_labels=ProjectConfig.num_labels,
                    id2label=getattr(ProjectConfig, "id2label", None),
                    label2id=getattr(ProjectConfig, "label2id", None),
                )
                return tok, mdl
        except Exception as e0:
            logging.warning(f"Failed to load local model path '{model_name}': {e0}")
            errors.append(str(e0))
        # try online
        try:
            tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=ProjectConfig.num_labels,
                id2label=getattr(ProjectConfig, "id2label", None),
                label2id=getattr(ProjectConfig, "label2id", None),
            )
            return tok, mdl
        except Exception as e:
            logging.warning(f"Failed to download model/tokenizer from hub: {e}")
            errors.append(str(e))
        # try local best checkpoint
        best_dir_try = os.path.join(abs_output_dir, "best")
        if os.path.isdir(best_dir_try):
            try:
                tok = AutoTokenizer.from_pretrained(best_dir_try, use_fast=True, local_files_only=True)
                mdl = AutoModelForSequenceClassification.from_pretrained(best_dir_try, local_files_only=True)
                # ensure label space
                cfg = getattr(mdl, "config", None)
                if cfg is not None:
                    cfg.num_labels = ProjectConfig.num_labels
                    cfg.id2label = getattr(ProjectConfig, "id2label", None)
                    cfg.label2id = getattr(ProjectConfig, "label2id", None)
                return tok, mdl
            except Exception as e2:
                logging.warning(f"Failed to load local best checkpoint: {e2}")
                errors.append(str(e2))
        # try cache-only for the declared model_name
        try:
            tok = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                local_files_only=True,
                num_labels=ProjectConfig.num_labels,
                id2label=getattr(ProjectConfig, "id2label", None),
                label2id=getattr(ProjectConfig, "label2id", None),
            )
            return tok, mdl
        except Exception as e3:
            errors.append(str(e3))
            raise RuntimeError(
                "Unable to load the pretrained model/tokenizer. "
                "Please set ProjectConfig.model_name to a local directory with config.json & tokenizer files, "
                "or ensure network access to huggingface.co (or set HF_ENDPOINT to a mirror).\n"
                + "Last errors: " + " | ".join(errors[:3])
            )

    tokenizer, model = _load_model_and_tokenizer(args.model_name)

    # Data
    ds = load_csv_splits(abs_dataset_dir)
    if bool(getattr(args, "tokenize_by_word", False)):
        tokenize_fn = build_tokenize_fn_wordseg(tokenizer, int(args.max_length), ProjectConfig.text_column, getattr(args, "segmenter", "jieba"))
    else:
        tokenize_fn = build_tokenize_fn(tokenizer, int(args.max_length), ProjectConfig.text_column)
    ds_tokenized = ds.map(tokenize_fn, batched=True, remove_columns=[ProjectConfig.text_column])
    # Ensure Trainer-compatible label column name
    label_col = getattr(ProjectConfig, "label_column", "label")
    if label_col in ds_tokenized["train"].column_names and label_col != "labels":
        ds_tokenized = ds_tokenized.rename_column(label_col, "labels")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=abs_output_dir,
        per_device_train_batch_size=int(args.batch_size),
        per_device_eval_batch_size=int(args.batch_size),
        learning_rate=float(args.lr),
        weight_decay=float(args.weight_decay),
        warmup_ratio=float(args.warmup_ratio),
        num_train_epochs=(float(override_epochs) if override_epochs is not None else float(args.num_epochs)),
        evaluation_strategy=str(args.eval_strategy),
        save_strategy=str(args.save_strategy),
        save_total_limit=int(args.save_total_limit),
        metric_for_best_model=str(args.metric_for_best_model),
        greater_is_better=bool(args.greater_is_better),
        load_best_model_at_end=True,
        logging_steps=int(args.logging_steps),
        gradient_accumulation_steps=int(args.gradient_accumulation),
        fp16=bool(args.fp16),
        bf16=bool(args.bf16),
        report_to=["none"],
        push_to_hub=bool(args.push_to_hub),
        hub_model_id=args.hub_model_id,
        save_safetensors=False,
    )

    def compute_metrics_fn(eval_pred) -> Dict[str, float]:
        logits, labels = eval_pred
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        preds = np.asarray(logits)
        labels = np.asarray(labels)
        return compute_classification_metrics(preds, labels)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tokenized["train"],
        eval_dataset=ds_tokenized.get("validation") or ds_tokenized["train"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    return trainer


def _iter_param_grid(args: argparse.Namespace, include_lr: bool) -> List[Dict[str, Any]]:
    """Build a small parameter grid for manual tuning without extra dependencies."""
    lr_list = [float(args.lr)]
    if include_lr:
        # Keep 0.05 as requested but try safer neighbors to reduce divergence risk
        lr_list = sorted({float(args.lr), 0.02, 0.01})
    grid = []
    for bs in [8, 16, 32]:
        for wd in [0.0, 0.01, 0.1]:
            for wr in [0.0, 0.06, 0.1]:
                for ml in [128, 256]:
                    for lr in lr_list:
                        grid.append({
                            "batch_size": bs,
                            "weight_decay": wd,
                            "warmup_ratio": wr,
                            "max_length": ml,
                            "lr": lr,
                        })
    # Limit grid size by trials if specified
    trials = int(getattr(args, "tune_trials", 0) or 0)
    if trials and trials < len(grid):
        import random as _rnd
        _rnd.seed(int(getattr(args, "seed", 42)))
        grid = _rnd.sample(grid, trials)
    return grid


def run_tuning(args: argparse.Namespace) -> Dict[str, Any]:
    """Run a simple manual tuning loop and return best params dict."""
    grid = _iter_param_grid(args, bool(getattr(args, "tune_include_lr", False)))
    best = {"score": float("-inf"), "params": None}
    base_out = to_abs_path(args.output_dir)
    for i, p in enumerate(grid):
        trial_dir = os.path.join(base_out, f"tune_trial_{i}")
        os.makedirs(trial_dir, exist_ok=True)
        # Mutate a shallow copy of args-like object
        class _A:  # minimal proxy to avoid copying all fields
            pass
        trial_args = argparse.Namespace(**vars(args))
        trial_args.batch_size = int(p["batch_size"])
        trial_args.weight_decay = float(p["weight_decay"])
        trial_args.warmup_ratio = float(p["warmup_ratio"])
        trial_args.max_length = int(p["max_length"])
        trial_args.lr = float(p["lr"])
        # Build trainer with fewer epochs for speed
        tune_epochs = int(getattr(args, "tune_max_epochs", 2) or 2)
        trainer = build_trainer(trial_args, override_epochs=float(tune_epochs), output_dir_override=trial_dir)
        trainer.train()
        metrics = trainer.evaluate()
        key = str(args.metric_for_best_model)
        score = float(metrics.get(key, float("-inf")))
        logging.info({"trial": i, **p, key: score})
        if score > best["score"]:
            best = {"score": score, "params": p}
    if not best["params"]:
        raise RuntimeError("Tuning did not produce any results.")
    logging.info({"best_score": best["score"], "best_params": best["params"]})
    return best["params"]  # type: ignore


def save_best_checkpoint(trainer: Trainer, output_dir: str) -> str:
    """Save best model + tokenizer into <output_dir>/best and return the path."""
    best_dir = os.path.join(output_dir, "best")
    ensure_dir(best_dir)
    # Force classic .bin saving to avoid safetensors contiguous requirement
    trainer.model.save_pretrained(best_dir, safe_serialization=False)
    if trainer.tokenizer is not None:
        trainer.tokenizer.save_pretrained(best_dir)
    # also persist label mapping if present
    config = getattr(trainer.model, "config", None)
    if config is not None:
        id2label = getattr(config, "id2label", None)
        label2id = getattr(config, "label2id", None)
        if id2label and label2id:
            try:
                import json
                with open(os.path.join(best_dir, "labels.json"), "w", encoding="utf-8") as f:
                    json.dump({"id2label": id2label, "label2id": label2id}, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
    return best_dir


def main() -> None:
    init_logging()
    args = parse_args()
    if bool(getattr(args, "tune", False)):
        logging.info("Starting hyperparameter tuning ...")
        best_params = run_tuning(args)
        # Apply best params and train full epochs
        for k, v in best_params.items():
            setattr(args, k, v)
    logging.info("Loading trainer and datasets ...")
    trainer = build_trainer(args)
    logging.info("Start training ...")
    trainer.train()
    logging.info("Evaluating best model ...")
    metrics = trainer.evaluate()
    logging.info({k: float(v) for k, v in metrics.items()})
    best_path = save_best_checkpoint(trainer, to_abs_path(args.output_dir))
    logging.info(f"Best checkpoint saved to: {best_path}")


def _build_programmatic_args_for_30() -> argparse.Namespace:
    """Construct args programmatically to train 30 epochs without CLI."""
    cfg = ProjectConfig()
    return argparse.Namespace(
        model_name=cfg.model_name,
        dataset_dir=cfg.dataset_dir,
        output_dir=cfg.output_dir,
        max_length=cfg.max_length,
        batch_size=cfg.batch_size,
        num_epochs=30,  # force 30 epochs
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        seed=cfg.seed,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        eval_strategy=cfg.eval_strategy,
        save_strategy=cfg.save_strategy,
        save_total_limit=cfg.save_total_limit,
        metric_for_best_model=cfg.metric_for_best_model,
        greater_is_better=cfg.greater_is_better,
        logging_steps=cfg.logging_steps,
        gradient_accumulation=cfg.gradient_accumulation,
        push_to_hub=cfg.push_to_hub,
        hub_model_id=cfg.hub_model_id,
        # tokenizer & tuning
        tokenize_by_word=getattr(cfg, "tokenize_by_word", True),
        segmenter=getattr(cfg, "segmenter", "jieba"),
        tune=False,
        tune_trials=getattr(cfg, "tune_trials", 0),
        tune_max_epochs=getattr(cfg, "tune_max_epochs", 2),
        tune_include_lr=getattr(cfg, "tune_include_lr", False),
    )


def main_programmatic_30() -> None:
    """Run training for 30 epochs without relying on CLI arguments."""
    init_logging()
    args = _build_programmatic_args_for_30()
    logging.info("Loading trainer and datasets (programmatic, 30 epochs)...")
    trainer = build_trainer(args, override_epochs=30.0)
    logging.info("Start training (30 epochs)...")
    trainer.train()
    logging.info("Evaluating best model ...")
    metrics = trainer.evaluate()
    logging.info({k: float(v) for k, v in metrics.items()})
    best_path = save_best_checkpoint(trainer, to_abs_path(args.output_dir))
    logging.info(f"Best checkpoint saved to: {best_path}")


if __name__ == "__main__":
    # Default to programmatic 30-epoch training so users can run without CLI
    main_programmatic_30()

