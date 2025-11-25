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


def box(ax, x, y, w, h, title=None, items=None, fc="#ffffff"):
    rect = Rectangle((x, y), w, h, facecolor=fc, edgecolor="#334155", linewidth=1.2)
    ax.add_patch(rect)
    if title:
        ax.text(x + 0.02 * w, y + h - 0.18, title, ha="left", va="top", fontsize=12, weight="bold", color="#0f172a")
    if items:
        txt = "\n".join(items)
        ax.text(x + 0.02 * w, y + h - 0.42, txt, ha="left", va="top", fontsize=10, color="#334155")
    return rect


def arrow(ax, x1, y1, x2, y2):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, linewidth=1.2, color="#475569")
    ax.add_patch(arr)


def export(figdir="figs/ch3", name="arch_layers"):
    os.makedirs(figdir, exist_ok=True)
    plt.savefig(os.path.join(figdir, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(figdir, f"{name}.svg"), bbox_inches="tight")


if __name__ == "__main__":
    _use_project_font()
    plt.figure(figsize=(12.5, 8.5))
    ax = plt.gca()
    ax.set_axis_off()

    # Canvas coordinates
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 11)

    # Layer backgrounds
    layer_h = 2.0
    gap = 0.4
    y0 = 11 - layer_h

    # 1) 表现层（前端）
    box(ax, 0.5, y0, 11, layer_h, title="表现层（Web 前端）",
        items=[
            "模板：src/templates/index.html",
            "静态：src/static/{css,js,images,fonts}",
            "图表：Chart.js、热力表格、词云展示"
        ], fc="#f8fafc")

    # 2) 应用路由层
    y1 = y0 - (layer_h + gap)
    box(ax, 0.5, y1, 11, layer_h, title="应用路由层（Flask 应用）",
        items=[
            "路由与控制：src/app.py",
            "上传/下载校验、日志记录、评测与报告",
            "Logo 全页签、主题切换、错误处理"
        ], fc="#f1f5f9")

    # 3) 推理服务层
    y2 = y1 - (layer_h + gap)
    box(ax, 0.5, y2, 11, layer_h, title="推理服务层（离线/在线共用）",
        items=[
            "推理接口：src/infer.py（predict_texts 等）",
            "批量编码、并行前向、概率与注意力热力",
            "CLI 与 Web 共用一套推理逻辑"
        ], fc="#eef2f7")

    # 4) 模型与训练层
    y3 = y2 - (layer_h + gap)
    box(ax, 0.5, y3, 11, layer_h, title="模型与训练层",
        items=[
            "训练：src/train.py（HF Trainer）",
            "指标：src/metrics.py（Acc/Prec/Rec/Weighted F1）",
            "最优模型：outputs/wwm/best/（权重+分词器+映射）"
        ], fc="#e9eef5")

    # 5) 数据与存储层
    y4 = y3 - (layer_h + gap)
    box(ax, 0.5, y4, 11, layer_h, title="数据与存储层",
        items=[
            "数据集：data/{train,dev,test}.csv",
            "日志与报告：outputs/web_logs/*.csv, eval_report.txt",
            "脚本与图：src/py.picture/*, scripts/figures/*"
        ], fc="#e2e8f0")

    # Vertical arrows
    arrow(ax, 6.0, y0 - 0.05, 6.0, y1 + layer_h + 0.05)
    arrow(ax, 6.0, y1 - 0.05, 6.0, y2 + layer_h + 0.05)
    arrow(ax, 6.0, y2 - 0.05, 6.0, y3 + layer_h + 0.05)
    arrow(ax, 6.0, y3 - 0.05, 6.0, y4 + layer_h + 0.05)

    # Title
    ax.text(0.5, 10.7, "系统分层架构示意", fontsize=14, weight="bold", color="#0f172a")

    export()
    print("Saved to figs/ch3/arch_layers.{png,svg}")


