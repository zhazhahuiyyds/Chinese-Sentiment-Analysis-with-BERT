import os
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib import font_manager, rcParams


def _use_project_font() -> None:
    base_dir = os.path.dirname(__file__)
    fonts_dir = os.path.join(base_dir, "fonts")
    try:
        font_files = [
            os.path.join(fonts_dir, name)
            for name in os.listdir(fonts_dir)
            if name.lower().endswith((".ttf", ".otf", ".ttc"))
        ]
    except Exception:
        font_files = []
    for fp in font_files:
        try:
            font_manager.fontManager.addfont(fp)
        except Exception:
            pass
    preferred = ("simhei", "msyh", "yahei", "simsun", "song", "heiti")
    picked = None
    for fp in font_files:
        lower = os.path.basename(fp).lower()
        if any(k in lower for k in preferred):
            picked = fp
            break
    if picked is None and font_files:
        picked = font_files[0]
    if picked:
        try:
            prop = font_manager.FontProperties(fname=picked)
            family = prop.get_name()
            rcParams["font.sans-serif"] = [family]
            rcParams["axes.unicode_minus"] = False
        except Exception:
            pass


def box(ax, x, y, w, h, title, desc=None, fc="#ffffff"):
    rect = Rectangle((x, y), w, h, facecolor=fc, edgecolor="#334155", linewidth=1.2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h*0.65, title, ha="center", va="center", fontsize=12, weight="bold", color="#0f172a")
    if desc:
        ax.text(x + w/2, y + h*0.3, desc, ha="center", va="center", fontsize=9.5, color="#334155")
    return rect


def arrow(ax, x1, y1, x2, y2, text=None):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, linewidth=1.2, color="#475569")
    ax.add_patch(arr)
    if text:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.18, text, ha="center", va="bottom", fontsize=9, color="#334155")


def export(figdir="figs/ch4", name="data_tokenize_flow"):
    os.makedirs(figdir, exist_ok=True)
    plt.savefig(os.path.join(figdir, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(figdir, f"{name}.svg"), bbox_inches="tight")


if __name__ == "__main__":
    _use_project_font()
    plt.figure(figsize=(12, 5.2))
    ax = plt.gca()
    ax.set_axis_off()
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)

    ax.text(0.5, 5.6, "数据载入—分词—动态填充流程", fontsize=14, weight="bold", color="#0f172a")

    y = 3.4
    box(ax, 0.6, y, 2.2, 1.2, "CSV 数据集", "data/train, dev, test.csv", fc="#f8fafc")
    box(ax, 3.1, y, 2.3, 1.2, "加载与校验", "src/data.py: load_csv_splits", fc="#f1f5f9")
    box(ax, 5.8, y, 2.3, 1.2, "Tokenizer 编码", "AutoTokenizer(truncation=True)", fc="#eef2f7")
    box(ax, 8.5, y, 2.3, 1.2, "动态填充", "DataCollatorWithPadding", fc="#e9eef5")
    box(ax, 11.2, y, 2.2, 1.2, "Trainer 训练/评估", "compute_metrics(加权F1)", fc="#e2e8f0")

    arrow(ax, 2.8, y+0.6, 3.1, y+0.6, "CSV→HF Datasets")
    arrow(ax, 5.4, y+0.6, 5.8, y+0.6, "remove_columns=[text]")
    arrow(ax, 8.2, y+0.6, 8.5, y+0.6, "按 batch 最长对齐")
    arrow(ax, 11.0, y+0.6, 11.2, y+0.6, "eval/save=epoch")

    export()
    print("Saved to figs/ch4/data_tokenize_flow.{png,svg}")
















