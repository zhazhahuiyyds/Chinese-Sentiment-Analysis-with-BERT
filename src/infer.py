import argparse
import os
import logging
from typing import List, Optional

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
try:
    from .config import ProjectConfig  # when run as module: python -m src.infer
    from .utils import to_abs_path, init_logging
except Exception:  # pragma: no cover
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.config import ProjectConfig  # when run as script: python src/infer.py
    from src.utils import to_abs_path, init_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for Chinese BERT sentiment classifier")
    parser.add_argument("--checkpoint_dir", type=str, default=os.path.join(ProjectConfig.output_dir, "best"))
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--input_file", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=ProjectConfig.max_length)
    parser.add_argument("--print_each", action="store_true", help="Print each prediction to console")
    return parser.parse_args()


def predict_texts(model, tokenizer, texts: List[str], max_length: int) -> List[int]:
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = model(**{k: v for k, v in encoded.items()})
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1).cpu().tolist()
    return preds


def main() -> None:
    init_logging()
    args = parse_args()
    # Resolve and validate checkpoint path to avoid being treated as a Hub repo id
    checkpoint_dir = to_abs_path(args.checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_dir}. "
            f"Please set --checkpoint_dir to the folder containing config.json."
        )

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    model.eval()
    id2label = getattr(model.config, "id2label", None) or {}

    # If no explicit input provided, default to a local test file
    if not args.text and not args.input_file:
        prefer_txt = to_abs_path(os.path.join("data", "test.txt"))
        fallback_csv = to_abs_path(os.path.join(ProjectConfig.dataset_dir, "test.csv"))
        if os.path.exists(prefer_txt):
            args.input_file = prefer_txt
            if not args.output_file:
                args.output_file = os.path.join(checkpoint_dir, "preds.txt")
        elif os.path.exists(fallback_csv):
            args.input_file = fallback_csv
            if not args.output_file:
                args.output_file = os.path.join(checkpoint_dir, "preds.csv")
        else:
            raise ValueError(
                f"No --text/--input_file provided and default test file not found: {prefer_txt} or {fallback_csv}"
            )

    if args.text:
        preds = predict_texts(model, tokenizer, [args.text], args.max_length)
        label = preds[0]
        name = id2label.get(int(label), str(int(label)))
        logging.info({"text": args.text, "label_id": int(label), "label": name})
        return

    if args.input_file:
        path = str(args.input_file)
        ext = os.path.splitext(path)[-1].lower()
        if ext == ".txt":
            with open(path, "r", encoding="utf-8") as f:
                raw_lines = [ln.strip() for ln in f.readlines()]
            texts: List[str] = []
            for ln in raw_lines:
                if not ln:
                    continue
                candidate = ln
                for sep in ("\t", ","):
                    if sep in ln:
                        left, right = ln.split(sep, 1)
                        left = left.strip()
                        if left.isdigit() or left.lower() in ("id", "index", "序号"):
                            candidate = right.strip()
                            break
                texts.append(candidate)
            preds = predict_texts(model, tokenizer, texts, args.max_length)
            out_path = args.output_file or os.path.join(checkpoint_dir, "preds.txt")
            with open(out_path, "w", encoding="utf-8") as fw:
                fw.write("index\ttext\tpred_id\tpred_label\n")
                for i, (t, p) in enumerate(zip(texts, preds)):
                    name = id2label.get(int(p), str(int(p)))
                    fw.write(f"{i}\t{t}\t{int(p)}\t{name}\n")
                    if args.print_each:
                        logging.info({"index": i, "text": t, "label_id": int(p), "label": name})
            logging.info(f"Saved predictions to {out_path}")
            return
        else:
            df = pd.read_csv(path)
            if "text" not in df.columns:
                raise ValueError("Input CSV must contain a 'text' column")
            texts = df["text"].astype(str).tolist()
            preds = predict_texts(model, tokenizer, texts, args.max_length)
            df_out = df.copy()
            df_out["pred"] = preds
            if id2label:
                df_out["pred_label"] = [id2label.get(int(x), str(int(x))) for x in preds]
            out_path = args.output_file or os.path.join(checkpoint_dir, "preds.csv")
            df_out.to_csv(out_path, index=False)
            logging.info(f"Saved predictions to {out_path}")
            return

    raise ValueError("Either --text or --input_file must be provided")


if __name__ == "__main__":
    main()









