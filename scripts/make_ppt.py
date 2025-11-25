# -*- coding: utf-8 -*-
import os, glob
from pptx import Presentation
from pptx.util import Inches, Pt


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "outputs", "slides")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_FILE = os.path.join(OUT_DIR, "sentiment_system.pptx")


def add_title(prs, title, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    if subtitle:
        slide.placeholders[1].text = subtitle


def add_bullets(prs, title, bullets):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    tf = slide.shapes.placeholders[1].text_frame
    tf.clear()
    for i, b in enumerate(bullets):
        p = tf.add_paragraph() if i else tf.paragraphs[0]
        p.text = b
        p.level = 0


def add_table(prs, title, headers, rows):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
    rows_n, cols_n = len(rows) + 1, len(headers)
    left, top, width, height = Inches(0.7), Inches(1.8), Inches(9.0), Inches(0.8 + 0.3 * rows_n)
    table = slide.shapes.add_table(rows_n, cols_n, left, top, width, height).table
    for j, h in enumerate(headers):
        table.cell(0, j).text = h
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            table.cell(i, j).text = str(v)


def add_image(prs, title, img_path, note=None, height=Inches(4.7)):
    if not os.path.exists(img_path):
        return
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
    slide.shapes.add_picture(img_path, Inches(0.9), Inches(1.5), height=height)
    if note:
        tx = slide.shapes.add_textbox(Inches(0.9), Inches(6.3), Inches(9.0), Inches(1.0)).text_frame
        p = tx.paragraphs[0]
        p.text = note
        p.font.size = Pt(12)


def first_exist(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def pick_first_png(folder):
    if not os.path.isdir(folder):
        return None
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    return files[0] if files else None


def main():
    prs = Presentation()

    # 封面
    add_title(prs, "中文情感分析系统（BERT-WWM）", "数据—训练—评测—推理—可视化—部署闭环")

    # 背景与目标
    add_bullets(prs, "研究背景与目标", [
        "中文 UGC 规模化，情感极性抽取需求强",
        "三分类（负面/正面/中性）端到端系统",
        "BERT-WWM 微调，统一 id2label/label2id",
        "命令行 + Web；日志与报告；部署与性能"
    ])

    # 数据与标签
    add_table(prs, "三分类标签映射", ["类别ID", "名称", "说明"], [
        [0, "负面", "不满/抱怨/负向体验"],
        [1, "正面", "满意/认可/正向体验"],
        [2, "中性", "客观描述/弱情感"]
    ])
    add_bullets(prs, "数据与预处理", [
        "CSV（text,label）；data/{train,dev,test}.csv",
        "AutoTokenizer；训练动态填充，推理批量填充",
        "TXT 行号/索引清洗；CSV 强制校验 text"
    ])

    # 理论图示
    mlm = first_exist([os.path.join(ROOT, "src", "py.picture", "figs", "ch2", "bert_mlm_nsp.png")])
    wwm = first_exist([os.path.join(ROOT, "src", "py.picture", "figs", "ch2", "wwm_vs_mlm.png")])
    if mlm:
        add_image(prs, "BERT 预训练任务（MLM/NSP）", mlm)
    if wwm:
        add_image(prs, "中文 WWM 与子词级 MLM 的掩码差异", wwm)

    # 架构与数据流
    arch = first_exist([os.path.join(ROOT, "src", "py.picture", "figs", "ch3", "arch_layers.png")])
    flow = first_exist([os.path.join(ROOT, "src", "py.picture", "figs", "ch3", "dataflow.png")])
    token_flow = first_exist([os.path.join(ROOT, "src", "py.picture", "figs", "ch4", "data_tokenize_flow.png")])
    if arch:
        add_image(prs, "系统分层架构示意", arch)
    if flow:
        add_image(prs, "训练/推理/评测数据流", flow)
    if token_flow:
        add_image(prs, "数据载入—分词—动态填充流程", token_flow)

    # 模型与训练
    add_bullets(prs, "模型与训练配置", [
        "模型：hfl/chinese-bert-wwm-ext（num_labels=3）",
        "训练：lr=2e-5, wd=0.01, warmup=0.06, batch=16, epochs=3, max_len=256",
        "评测：Acc/Prec/Rec/Weighted F1（以 F1 选优）"
    ])

    # 推理与 Web
    add_bullets(prs, "推理与 Web 功能", [
        "CLI：--text/--input_file（TXT/CSV）",
        "Web：单文本/批量/历史/评测；概率、热力、词云、混淆矩阵、报告下载",
        "日志：outputs/web_logs/pred_logs.csv"
    ])

    # 可视化与样例
    wc_img = pick_first_png(os.path.join(ROOT, "src", "static", "wordclouds"))
    if wc_img:
        add_image(prs, "词云样例（批量）", wc_img)

    # 部署与性能
    add_bullets(prs, "部署与安全要点", [
        "best 只读；web_logs/wordclouds 可写；路径白名单与上传校验",
        "Nginx+Gunicorn 或容器化；SECRET_KEY 与日志脱敏/轮转"
    ])
    bench = first_exist([os.path.join(ROOT, "src", "py.picture", "figs", "ch6", "latency_throughput.png")])
    if bench:
        add_image(prs, "延迟—吞吐与参数关系图", bench)

    # 实验与展望
    add_bullets(prs, "实验要点与展望", [
        "统一口径（Weighted F1 主指标）、混淆矩阵热力、典型误差归因",
        "多模型对比、稳健训练（类权重/Focal/对抗）、蒸馏量化与加速"
    ])

    prs.save(OUT_FILE)
    print("Saved:", OUT_FILE)


if __name__ == "__main__":
    main()








