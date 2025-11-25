import os
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib import font_manager, rcParams

def _use_project_font() -> None:
    """Register and set a Chinese font from src/py.picture/fonts for matplotlib.
    Falls back silently if no font found; prefers SimHei/MSYH/SIMSUN families.
    """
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

    preferred_order = ("simhei", "msyh", "yahei", "simsun", "song", "heiti")
    picked = None
    for fp in font_files:
        lower = os.path.basename(fp).lower()
        if any(key in lower for key in preferred_order):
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

def add_token(ax, x, y, text, fc="#EDEDED", ec="#666666"):
    r = Rectangle((x, y), 1.6, 0.6, facecolor=fc, edgecolor=ec, linewidth=1)
    ax.add_patch(r)
    ax.text(x + 0.8, y + 0.3, text, ha="center", va="center", fontsize=10, color="#222222")

def add_arrow(ax, x1, y1, x2, y2, text=None):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, linewidth=1, color="#666")
    ax.add_patch(arr)
    if text:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.15, text, ha="center", va="bottom", fontsize=10, color="#444")

def draw_mlm(ax, x0=0.5, y0=2.0):
    ax.text(x0, y0+1.05, "MLM（掩码语言模型）", fontsize=12, weight="bold")
    toks = ["[CLS]", "我", "喜欢", "[MASK]", "音乐", "[SEP]"]
    colors = ["#D0E7FF", "#EDEDED", "#EDEDED", "#FFE082", "#EDEDED", "#D0E7FF"]
    for i, (t, c) in enumerate(zip(toks, colors)):
        add_token(ax, x0 + i*1.8, y0, t, fc=c)
    add_arrow(ax, x0 + 3*1.8 + 0.8, y0, x0 + 3*1.8 + 0.8, y0 - 0.9, text="预测被掩码子词")
    add_token(ax, x0 + 3*1.8, y0 - 1.4, "喜欢", fc="#FFF3CD", ec="#666666")

def draw_nsp(ax, x0=0.5, y0=0.0):
    ax.text(x0, y0+2.05, "NSP（下一句预测）", fontsize=12, weight="bold")
    # 句子A
    add_token(ax, x0, y0+1.2, "[CLS]", fc="#D0E7FF")
    add_token(ax, x0+1.8, y0+1.2, "今天天气不错", fc="#EDEDED")
    add_token(ax, x0+3.6, y0+1.2, "[SEP]", fc="#D0E7FF")
    # 句子B
    add_token(ax, x0, y0+0.4, "我们去郊游吧", fc="#EDEDED")
    add_token(ax, x0+1.8, y0+0.4, "[SEP]", fc="#D0E7FF")
    # 判别箭头与输出
    add_arrow(ax, x0+2.0, y0+0.9, x0+5.5, y0+0.9, text="IsNext / NotNext")
    add_token(ax, x0+5.8, y0+0.7, "判别输出", fc="#F0F0F0")

def export(figdir="figs/ch2", name="bert_mlm_nsp"):
    os.makedirs(figdir, exist_ok=True)
    plt.savefig(os.path.join(figdir, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(figdir, f"{name}.svg"), bbox_inches="tight")

if __name__ == "__main__":
    _use_project_font()
    plt.figure(figsize=(11, 5))
    ax = plt.gca()
    ax.set_axis_off()
    draw_mlm(ax, x0=0.6, y0=2.1)
    draw_nsp(ax, x0=0.6, y0=0.1)
    ax.set_xlim(0, 12.8)
    ax.set_ylim(-0.2, 3.6)
    export()
    print("Saved to figs/ch2/bert_mlm_nsp.{png,svg}")