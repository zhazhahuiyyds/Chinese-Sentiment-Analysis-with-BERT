#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Chinese subword tokenization diagrams using the project's tokenizer.

Outputs:
  - figures/fig_subword_tokens.png (and .svg)
  - figures/fig_token_ids_padding.png (and .svg)

Usage (from project root):
  python scripts/make_subword_diagram.py \
      --text "今天的阳光真温暖，让人心情愉悦。" \
      --max_length 32

Notes:
  - The script prefers tokenizer from outputs/wwm/best/, falling back to
    hfl/chinese-bert-wwm-ext if not found.
  - It visualizes [CLS]/[SEP], subword pieces, offsets, token ids and padding/truncation.
"""

from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from transformers import AutoTokenizer
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties


def resolve_tokenizer_path(prefer_dir: str, fallback_model: str) -> str:
    prefer_dir = os.path.abspath(prefer_dir)
    if os.path.isdir(prefer_dir) and os.path.isfile(os.path.join(prefer_dir, "config.json")):
        return prefer_dir
    return fallback_model


def color_for_piece(idx: int) -> str:
    # pleasant repeating palette
    palette = ["#4f7cff", "#00c6ae", "#ffb44f", "#9b59b6", "#16a085", "#ff6b6b"]
    return palette[idx % len(palette)]


def find_chinese_font() -> str:
    """Locate a usable Chinese font file path if available, else empty string."""
    here = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
    candidates = [
        os.path.join(here, "src", "static", "fonts", "simhei.ttf"),
        os.path.join(here, "src", "static", "fonts", "simsun.ttc"),
        os.path.join(here, "src", "static", "fonts", "SimHei.ttf"),
        os.path.join(here, "src", "static", "fonts", "msyh.ttc"),
        # Windows
        r"C:\\Windows\\Fonts\\msyh.ttc",
        r"C:\\Windows\\Fonts\\simhei.ttf",
        r"C:\\Windows\\Fonts\\simsun.ttc",
        # macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        # Linux (common CJK)
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    # scan any font dropped into static/fonts
    fonts_dir = os.path.join(here, "src", "static", "fonts")
    if os.path.isdir(fonts_dir):
        for name in os.listdir(fonts_dir):
            if name.lower().endswith((".ttf", ".ttc", ".otf")):
                return os.path.join(fonts_dir, name)
    return ""


def setup_chinese_font() -> FontProperties | None:
    """Register and set a Chinese font globally for matplotlib if found."""
    fp = find_chinese_font()
    if not fp:
        return None
    try:
        font_manager.fontManager.addfont(fp)
        prop = FontProperties(fname=fp)
        plt.rcParams['font.family'] = prop.get_name()
        plt.rcParams['axes.unicode_minus'] = False
        return prop
    except Exception:
        return None


def layout_boxes(ax, labels: List[str], title: str, y: float, box_h: float = 0.9,
                 gap: float = 0.1, start_x: float = 0.0, special_mask: List[bool] | None = None,
                 colors: List[str] | None = None) -> Tuple[List[Tuple[float, float]], float]:
    """Draw a row of labeled boxes and return their centers and total width."""
    x = start_x
    centers = []
    for i, lab in enumerate(labels):
        w = max(0.9, min(2.8, 0.6 + 0.12 * len(lab)))
        face = colors[i] if colors and i < len(colors) else ("#12172b" if not special_mask or not special_mask[i] else "#0f1426")
        edge = "#4f7cff" if special_mask and special_mask[i] else "#242a40"
        rect = Rectangle((x, y), w, box_h, facecolor=face, edgecolor=edge, linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + box_h/2, lab, color="#e6e8ef", ha="center", va="center", fontsize=9)
        centers.append((x + w/2, y + box_h/2))
        x += w + gap
    ax.text(start_x, y + box_h + 0.15, title, color="#a6abc2", fontsize=10, va="bottom")
    return centers, x - gap


def draw_arrows(ax, src: List[Tuple[float, float]], dst: List[Tuple[float, float]]):
    n = min(len(src), len(dst))
    for i in range(n):
        ax.annotate(
            "",
            xy=dst[i], xytext=src[i],
            arrowprops=dict(arrowstyle="->", color="#6b9bff", lw=1.0, shrinkA=5, shrinkB=5)
        )


def visualize_subwords(tokenizer, text: str, max_length: int, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    # Ensure Chinese font is available for rendering
    setup_chinese_font()

    # Encode with offsets to split original text into character spans
    enc = tokenizer(
        [text],
        truncation=True,
        max_length=max_length,
        padding=False,
        return_offsets_mapping=True,
        return_tensors=None,
    )
    ids: List[int] = enc["input_ids"][0]
    toks: List[str] = tokenizer.convert_ids_to_tokens(ids)
    offsets: List[Tuple[int, int]] = enc["offset_mapping"][0]

    # Special tokens mask ([CLS], [SEP], [PAD])
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    special_mask = [tid in special_ids for tid in ids]

    # Map offsets back to original chars (skip special tokens with (0,0))
    pieces_text = []
    for (s, e), lab in zip(offsets, toks):
        if e > s:
            pieces_text.append(text[s:e])
        else:
            pieces_text.append(lab)

    # Assign colors by contiguous original-word spans: same span -> same color
    colors = []
    span_index = -1
    prev = (-1, -1)
    for (s, e) in offsets:
        if e == s:  # special
            colors.append("#1f253f")
            prev = (s, e)
            continue
        if (s, e) != prev:
            span_index += 1
        colors.append(color_for_piece(span_index))
        prev = (s, e)

    # Figure 1: tokens row + arrows from original text chunks
    fig, ax = plt.subplots(figsize=(min(16, max(8, 0.65 * len(toks))), 4))
    ax.set_facecolor("#0b1020")
    fig.patch.set_facecolor("#0b1020")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Row A: original text segmented by offsets (coarse visualization)
    # Build coarse segments from offsets merging equal spans
    seg_labels, seg_mask, seg_colors = [], [], []
    seen = []
    for (s, e), col in zip(offsets, colors):
        if e == s:  # skip specials in the original row
            continue
        key = (s, e)
        if not seen or seen[-1] != key:
            seg_labels.append(text[s:e])
            seg_mask.append(False)
            seg_colors.append(col)
            seen.append(key)
    centers_top, width_top = layout_boxes(
        ax, seg_labels or [text], title="原始文本片段（按偏移合并）",
        y=7.0, special_mask=[False]*len(seg_labels or [text]), colors=seg_colors or None
    )

    # Row B: tokenizer tokens (with specials)
    centers_mid, width_mid = layout_boxes(
        ax, toks, title="Tokenizer 子词（含特殊符号）", y=4.0, special_mask=special_mask, colors=colors
    )

    # Draw connector arrows (simple left-aligned mapping)
    draw_arrows(ax, centers_top[:len(centers_mid)], centers_mid[:len(centers_top)])

    # Row C: token ids
    id_labels = [str(tid) for tid in ids]
    centers_bot, width_bot = layout_boxes(
        ax, id_labels, title="Token IDs", y=1.0, special_mask=special_mask
    )

    # Overall width adjustment
    total_w = max(width_top, width_mid, width_bot)
    ax.set_xlim(0, total_w + 0.5)

    out1_png = os.path.join(out_dir, "fig_subword_tokens.png")
    out1_svg = os.path.join(out_dir, "fig_subword_tokens.svg")
    plt.tight_layout()
    plt.savefig(out1_png, dpi=220, facecolor=fig.get_facecolor())
    plt.savefig(out1_svg, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Figure 2: show padding/truncation with a given max_length
    enc_pad = tokenizer(
        [text], truncation=True, max_length=max_length, padding="max_length",
        return_offsets_mapping=True
    )
    ids_pad = enc_pad["input_ids"][0]
    toks_pad = tokenizer.convert_ids_to_tokens(ids_pad)
    off_pad = enc_pad["offset_mapping"][0]
    special_mask_pad = [tid in special_ids for tid in ids_pad]
    # Colors for padded sequence: use grey for [PAD]
    colors_pad = []
    for tid, (s, e) in zip(ids_pad, off_pad):
        if tid == tokenizer.pad_token_id:
            colors_pad.append("#2a3150")
        elif e == s:
            colors_pad.append("#1f253f")
        else:
            colors_pad.append("#4f7cff")

    fig2, ax2 = plt.subplots(figsize=(min(16, max(8, 0.52 * len(toks_pad))), 3.6))
    ax2.set_facecolor("#0b1020")
    fig2.patch.set_facecolor("#0b1020")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 6.5)
    ax2.axis('off')

    title = f"定长序列（max_length={max_length}）：截断与填充演示"
    layout_boxes(ax2, toks_pad, title=title, y=3.0, special_mask=special_mask_pad, colors=colors_pad)
    id_labels_pad = [str(tid) for tid in ids_pad]
    layout_boxes(ax2, id_labels_pad, title="Token IDs（含 [PAD]）", y=0.6, special_mask=special_mask_pad)
    total_w2 = 0.6 * len(toks_pad) + 0.5
    ax2.set_xlim(0, max(total_w2, 10))

    out2_png = os.path.join(out_dir, "fig_token_ids_padding.png")
    out2_svg = os.path.join(out_dir, "fig_token_ids_padding.svg")
    plt.tight_layout()
    plt.savefig(out2_png, dpi=220, facecolor=fig2.get_facecolor())
    plt.savefig(out2_svg, dpi=220, facecolor=fig2.get_facecolor())
    plt.close(fig2)

    print(f"Saved: {out1_png}\nSaved: {out1_svg}\nSaved: {out2_png}\nSaved: {out2_svg}")


def main():
    parser = argparse.ArgumentParser(description="Draw Chinese subword tokenization diagrams")
    parser.add_argument("--text", type=str, default="今天的阳光真温暖，让人心情愉悦。")
    parser.add_argument("--max_length", type=int, default=32)
    parser.add_argument("--prefer_checkpoint", type=str, default=os.path.join("outputs", "wwm", "best"))
    parser.add_argument("--fallback_model", type=str, default="hfl/chinese-bert-wwm-ext")
    parser.add_argument("--out_dir", type=str, default=os.path.join("figures"))
    args = parser.parse_args()

    model_path = resolve_tokenizer_path(args.prefer_checkpoint, args.fallback_model)
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    visualize_subwords(tok, args.text, args.max_length, args.out_dir)


if __name__ == "__main__":
    main()


