import os
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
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


def _add_token(ax, x, y, text, fc="#EDEDED", ec="#666666", w=1.6, h=0.6):
    r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=1)
    ax.add_patch(r)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, color="#222222")


def _draw_panel(ax, x0, y0, title, tokens, mask_indices):
    ax.text(x0, y0 + 1.1, title, fontsize=12, weight="bold")
    special_fc = "#D0E7FF"
    normal_fc = "#EDEDED"
    mask_fc = "#FFE082"

    x = x0
    for i, tok in enumerate(tokens):
        if tok in ("[CLS]", "[SEP]"):
            fc = special_fc
            text = tok
        else:
            if i in mask_indices:
                fc = mask_fc
                text = "[MASK]"
            else:
                fc = normal_fc
                text = tok
        _add_token(ax, x, y0, text, fc=fc)
        x += 1.8


def export(figdir="figs/ch2", name="wwm_vs_mlm"):
    os.makedirs(figdir, exist_ok=True)
    plt.savefig(os.path.join(figdir, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(figdir, f"{name}.svg"), bbox_inches="tight")


if __name__ == "__main__":
    _use_project_font()

    # 示例序列：中文词“北京大学”通常被切为单字子词
    tokens = ["[CLS]", "北", "京", "大", "学", "[SEP]"]

    plt.figure(figsize=(11, 4.6))
    ax = plt.gca()
    ax.set_axis_off()

    # 左：子词级 MLM（随机掩码部分子词）——仅掩码“学”（索引4）
    _draw_panel(ax, x0=0.6, y0=2.2, title="子词级 MLM（随机掩码子词）", tokens=tokens, mask_indices={4})
    ax.text(0.6, 1.45, "示例词：北京大学（子词：北/京/大/学）", fontsize=10, color="#444444")

    # 右：WWM（整词掩码）——若选择“北京大学”，其所有子词均掩码（索引1~4）
    _draw_panel(ax, x0=0.6, y0=0.6, title="中文 WWM（整词整体掩码）", tokens=tokens, mask_indices={1, 2, 3, 4})

    ax.set_xlim(0, 13.2)
    ax.set_ylim(0.1, 3.6)

    export()
    print("Saved to figs/ch2/wwm_vs_mlm.{png,svg}")


