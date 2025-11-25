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


def box(ax, x, y, w, h, text, fc="#ffffff"):
    rect = Rectangle((x, y), w, h, facecolor=fc, edgecolor="#334155", linewidth=1.2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=10, color="#0f172a")
    return rect


def arrow(ax, x1, y1, x2, y2, text=None):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, linewidth=1.2, color="#475569")
    ax.add_patch(arr)
    if text:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.15, text, ha="center", va="bottom", fontsize=9, color="#334155")


def export(figdir="figs/ch3", name="dataflow"):
    os.makedirs(figdir, exist_ok=True)
    plt.savefig(os.path.join(figdir, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(figdir, f"{name}.svg"), bbox_inches="tight")


if __name__ == "__main__":
    _use_project_font()
    plt.figure(figsize=(12, 7))
    ax = plt.gca()
    ax.set_axis_off()
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)

    ax.text(0.5, 9.7, "训练/推理/评测数据流示意", fontsize=14, weight="bold", color="#0f172a")

    # 训练流（上）
    y = 8.4
    box(ax, 0.6, y, 2.1, 0.9, "数据集\n(data/train,dev,test.csv)", fc="#f8fafc")
    box(ax, 3.0, y, 2.0, 0.9, "加载与校验\nsrc/data.py", fc="#f1f5f9")
    box(ax, 5.3, y, 2.0, 0.9, "Tokenizer 编码\nAutoTokenizer", fc="#eef2f7")
    box(ax, 7.6, y, 2.0, 0.9, "模型训练/评估\nHF Trainer", fc="#e9eef5")
    box(ax, 9.9, y, 2.1, 0.9, "最优模型固化\noutputs/wwm/best/", fc="#e2e8f0")
    arrow(ax, 2.7, y+0.45, 3.0, y+0.45, "CSV→HF Datasets")
    arrow(ax, 5.0, y+0.45, 5.3, y+0.45, "动态填充")
    arrow(ax, 7.3, y+0.45, 7.6, y+0.45, "F1选优")
    arrow(ax, 9.6, y+0.45, 9.9, y+0.45, "保存权重+映射")

    # 推理流（中）
    y = 5.9
    box(ax, 0.6, y, 2.1, 0.9, "输入文本/文件\n(text / txt / csv)", fc="#f8fafc")
    box(ax, 3.0, y, 2.0, 0.9, "文件解析与清洗\nsrc/infer.py", fc="#f1f5f9")
    box(ax, 5.3, y, 2.0, 0.9, "批量编码\nTokenizer", fc="#eef2f7")
    box(ax, 7.6, y, 2.0, 0.9, "前向推理\n并行/禁梯度", fc="#e9eef5")
    box(ax, 9.9, y, 2.1, 0.9, "输出与映射\npred / pred_label", fc="#e2e8f0")
    arrow(ax, 2.7, y+0.45, 3.0, y+0.45, "TXT行清洗/CSV校验")
    arrow(ax, 5.0, y+0.45, 5.3, y+0.45, "max_length/批量填充")
    arrow(ax, 7.3, y+0.45, 7.6, y+0.45, "GPU/CPU/混合精度")
    arrow(ax, 9.6, y+0.45, 9.9, y+0.45, "id2label映射")

    # 评测流（下）
    y = 3.4
    box(ax, 0.6, y, 2.1, 0.9, "带标签数据\n(text,label/label_name)", fc="#f8fafc")
    box(ax, 3.0, y, 2.0, 0.9, "标签规范化\n字符串→ID", fc="#f1f5f9")
    box(ax, 5.3, y, 2.0, 0.9, "评测计算\nconfusion_matrix", fc="#eef2f7")
    box(ax, 7.6, y, 2.0, 0.9, "报告生成\nclassification_report", fc="#e9eef5")
    box(ax, 9.9, y, 2.1, 0.9, "可视化与下载\n热力图/报告", fc="#e2e8f0")
    arrow(ax, 2.7, y+0.45, 3.0, y+0.45, "label/label_name 兼容")
    arrow(ax, 5.0, y+0.45, 5.3, y+0.45, "zero_division=0")
    arrow(ax, 7.3, y+0.45, 7.6, y+0.45, "保存 eval_report.txt")
    arrow(ax, 9.6, y+0.45, 9.9, y+0.45, "热力图 蓝→红")

    export()
    print("Saved to figs/ch3/dataflow.{png,svg}")
















