# -*- coding: utf-8 -*-
"""
生成“图6-7 延迟—吞吐与参数关系图”。
输出：src/py.picture/figs/ch6/latency_throughput.{png,svg}
依赖：torch, transformers, matplotlib
"""
import os, time
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BEST_DIR = os.path.join("outputs", "wwm", "best")
DEVICE = (
    "cuda" if torch.cuda.is_available() else (
        "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    )
)
TEXT = "今天的阳光真温暖，让人心情愉悦。"
MAX_LENGTHS = [128, 256]
BATCH_SIZES = [8, 16, 32]
REPEATS = 12
WARMUP = 2
OUT_DIR = os.path.join("../../scripts/figures/src", "py.picture", "figs", "ch6")


def load_model():
    tok = AutoTokenizer.from_pretrained(BEST_DIR, use_fast=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(BEST_DIR)
    mdl.to(DEVICE).eval()
    return tok, mdl


@torch.inference_mode()
def bench(tokenizer, model, batch_size: int, max_len: int):
    texts = [TEXT] * batch_size
    # 预编与热身
    _ = tokenizer(texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt").to(DEVICE)
    for _ in range(WARMUP):
        enc = tokenizer(texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt").to(DEVICE)
        _ = model(**enc).logits
        if DEVICE == "cuda":
            torch.cuda.synchronize()
    # 测量
    lat_ms = []
    t0 = time.time()
    for _ in range(REPEATS):
        t1 = time.time()
        enc = tokenizer(texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt").to(DEVICE)
        _ = model(**enc).logits
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.time() - t1) * 1000.0)
    total_s = time.time() - t0
    p50 = float(np.percentile(lat_ms, 50))
    p95 = float(np.percentile(lat_ms, 95))
    tps = (batch_size * REPEATS) / total_s
    return dict(p50=p50, p95=p95, tps=float(tps))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tokenizer, model = load_model()
    results = {}
    for ml in MAX_LENGTHS:
        rows = {"bs": [], "p95": [], "tps": []}
        for bs in BATCH_SIZES:
            m = bench(tokenizer, model, bs, ml)
            rows["bs"].append(bs)
            rows["p95"].append(m["p95"])
            rows["tps"].append(m["tps"])
            print(f"[{DEVICE}] max_len={ml} batch={bs} -> P95={m['p95']:.1f}ms, TPS={m['tps']:.1f}")
        results[ml] = rows

    plt.figure(figsize=(10, 4))
    # P95 延迟
    ax1 = plt.subplot(1, 2, 1)
    for ml, rows in results.items():
        ax1.plot(rows["bs"], rows["p95"], marker="o", label=f"max_len={ml}")
    ax1.set_title("P95 延迟（越低越好)")
    ax1.set_xlabel("batch_size"); ax1.set_ylabel("ms")
    ax1.grid(alpha=0.3); ax1.legend()
    # 吞吐
    ax2 = plt.subplot(1, 2, 2)
    for ml, rows in results.items():
        ax2.plot(rows["bs"], rows["tps"], marker="o", label=f"max_len={ml}")
    ax2.set_title("吞吐（条/秒，越高越好)")
    ax2.set_xlabel("batch_size"); ax2.set_ylabel("samples/sec")
    ax2.grid(alpha=0.3); ax2.legend()

    png = os.path.join(OUT_DIR, "latency_throughput.png")
    svg = os.path.join(OUT_DIR, "latency_throughput.svg")
    plt.tight_layout(); plt.savefig(png, dpi=300); plt.savefig(svg)
    print(f"Saved: {png}\nSaved: {svg}")


if __name__ == "__main__":
    main()


