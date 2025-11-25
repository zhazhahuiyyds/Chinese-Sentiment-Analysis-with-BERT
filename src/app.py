import os
import json
import io
from typing import List
import time
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory

from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
import torch
import torch.nn.functional as F

try:
    from .config import ProjectConfig
    from .utils import to_abs_path, get_logs_dir
    from .infer import predict_texts
except Exception:  # pragma: no cover
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.config import ProjectConfig
    from src.utils import to_abs_path, get_logs_dir
    from src.infer import predict_texts


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = "secret-key-change-me"

    # Optional HTTP compression and static caching to improve frontend load speed
    try:
        from flask_compress import Compress  # type: ignore
        Compress(app)
    except Exception:
        pass
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 3600

    # Project config instance for runtime label mappings
    _proj_cfg = ProjectConfig()

    checkpoint_dir = to_abs_path(os.path.join(_proj_cfg.output_dir, "best"))
    if not os.path.isdir(checkpoint_dir):
        os.makedirs(checkpoint_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=True)
    # Ensure correct label configuration when checkpoint config misses num_labels/id2label
    cfg = AutoConfig.from_pretrained(checkpoint_dir)
    # Prefer label mapping saved by training, if available
    try:
        labels_json_path = os.path.join(checkpoint_dir, "labels.json")
        if os.path.isfile(labels_json_path):
            with open(labels_json_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                saved_id2 = saved.get("id2label")
                saved_l2i = saved.get("label2id")
                if saved_id2 and saved_l2i:
                    cfg.id2label = {int(k): str(v) for k, v in saved_id2.items()}
                    cfg.label2id = {str(k): int(v) for k, v in saved_l2i.items()}
    except Exception:
        pass
    if getattr(cfg, "num_labels", None) != _proj_cfg.num_labels:
        cfg.num_labels = _proj_cfg.num_labels
    if not getattr(cfg, "id2label", None):
        cfg.id2label = _proj_cfg.id2label
    if not getattr(cfg, "label2id", None):
        cfg.label2id = _proj_cfg.label2id
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir,
        config=cfg,
        ignore_mismatched_sizes=True,
    )
    model.eval()
    # Normalize label mappings to prefer Chinese names
    _id2 = getattr(model.config, "id2label", None) or {}
    def _looks_like_default_ids(m: dict) -> bool:
        try:
            vals = [str(m.get(i, "")) for i in range(int(getattr(cfg, "num_labels", 0) or 0))]
            return all(v.upper().startswith("LABEL_") for v in vals if v)
        except Exception:
            return False
    if (not _id2) or _looks_like_default_ids(_id2):
        _id2 = getattr(cfg, "id2label", None) or getattr(_proj_cfg, "id2label", {})
        _l2i = getattr(cfg, "label2id", None) or getattr(_proj_cfg, "label2id", {})
        try:
            model.config.id2label = dict((int(k), str(v)) for k, v in _id2.items())
            model.config.label2id = dict((str(k), int(v)) for k, v in _l2i.items())
        except Exception:
            pass
    id2label = getattr(model.config, "id2label", None) or {}
    # Build a stable display mapping (prefer ProjectConfig's Chinese names)
    try:
        _nlabels = int(getattr(model.config, "num_labels", None) or getattr(cfg, "num_labels", None) or len(id2label) or _proj_cfg.num_labels)
    except Exception:
        _nlabels = ProjectConfig.num_labels
    display_id2label = {}
    for i in range(_nlabels):
        name = (getattr(_proj_cfg, "id2label", {}).get(i)
                or id2label.get(i)
                or f"LABEL_{i}")
        display_id2label[i] = str(name)

    def predict_proba_texts(model, tokenizer, texts: List[str], max_length: int) -> List[List[float]]:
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
            probs = F.softmax(logits, dim=-1).cpu().tolist()
        return probs

    def explain_by_attention(model, tokenizer, text: str, max_length: int):
        """Return per-character attention scores using last-layer averaged attention from [CLS]."""
        enc = tokenizer(
            [text],
            truncation=True,
            max_length=max_length,
            padding=False,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")[0].tolist()  # list of [start, end]
        with torch.no_grad():
            out = model(**{k: v for k, v in enc.items()}, output_attentions=True)
        atts = out.attentions  # tuple of layers
        if not atts:
            return []
        last = atts[-1][0]  # (heads, seq, seq)
        avg = last.mean(dim=0)  # (seq, seq)
        cls_to_all = avg[0]  # (seq,)
        # accumulate token attention to characters
        char_scores = [0.0] * len(text)
        for idx, (s, e) in enumerate(offsets):
            if idx == 0:  # [CLS]
                continue
            if e > s and s < len(text):
                weight = float(cls_to_all[idx].item())
                for p in range(s, min(e, len(text))):
                    char_scores[p] += weight
        maxv = max(char_scores) if char_scores else 0.0
        if maxv > 0:
            char_scores = [round(c / maxv, 6) for c in char_scores]
        return [{"ch": ch, "w": (char_scores[i] if i < len(char_scores) else 0.0)} for i, ch in enumerate(text)]

    def _ensure_web_log_schema() -> None:
        """Ensure CSV has columns: timestamp, idx, text, label_id, label_name, elapsed_ms, confidence."""
        import csv
        logs_dir = get_logs_dir()
        log_path = os.path.join(logs_dir, "pred_logs.csv")
        if not os.path.isfile(log_path):
            return
        # Peek header
        with open(log_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
        if not header:
            return
        desired = ["timestamp", "idx", "text", "label_id", "label_name", "elapsed_ms", "confidence"]
        if all(col in header for col in desired):
            return
        # Migrate: backup and rewrite with all desired columns
        bak_path = os.path.join(logs_dir, "pred_logs.bak.csv")
        try:
            if os.path.isfile(bak_path):
                os.remove(bak_path)
        except Exception:
            pass
        os.replace(log_path, bak_path)
        # Use file mtime as a reasonable timestamp for legacy rows
        mtime = datetime.fromtimestamp(os.path.getmtime(bak_path)).strftime("%Y-%m-%d %H:%M:%S")
        with open(bak_path, "r", encoding="utf-8", newline="") as src, \
             open(log_path, "w", encoding="utf-8", newline="") as dst:
            old_reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=desired)
            writer.writeheader()
            for row in old_reader:
                writer.writerow({
                    "timestamp": row.get("timestamp", mtime),
                    "idx": row.get("idx", ""),
                    "text": row.get("text", ""),
                    "label_id": row.get("label_id", ""),
                    "label_name": row.get("label_name", ""),
                    "elapsed_ms": row.get("elapsed_ms", ""),
                    "confidence": row.get("confidence", ""),
                })

    def _append_log(entries: List[dict]) -> None:
        import csv
        logs_dir = get_logs_dir()
        log_path = os.path.join(logs_dir, "pred_logs.csv")
        file_exists = os.path.isfile(log_path)
        with open(log_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["timestamp", "idx", "text", "label_id", "label_name", "elapsed_ms", "confidence"])
            if not file_exists:
                writer.writeheader()
            for e in entries:
                row = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    **e,
                }
                writer.writerow(row)

    def _read_recent_history(limit: int = 10) -> List[dict]:
        import csv
        log_path = os.path.join(get_logs_dir(), "pred_logs.csv")
        rows: List[dict] = []
        if os.path.isfile(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    r = dict(r)
                    r.setdefault("timestamp", "")
                    for key in ("timestamp", "idx", "text", "label_id", "label_name"):
                        if r.get(key) is None:
                            r[key] = ""
                        else:
                            r[key] = str(r[key])
                    rows.append(r)
        # Keep last `limit` rows
        return rows[-limit:]

    def _compute_home_stats() -> dict:
        import csv
        log_path = os.path.join(get_logs_dir(), "pred_logs.csv")
        total = 0
        resp_values = []
        conf_values = []
        if os.path.isfile(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    total += 1
                    try:
                        if r.get("elapsed_ms"):
                            resp_values.append(float(r.get("elapsed_ms")))
                    except Exception:
                        pass
                    try:
                        if r.get("confidence"):
                            v = float(r.get("confidence"))
                            # Only accept valid probability values in [0, 1]
                            if 0.0 <= v <= 1.0:
                                conf_values.append(v)
                    except Exception:
                        pass
        avg_resp = (sum(resp_values) / len(resp_values)) if resp_values else None
        avg_conf = (sum(conf_values) / len(conf_values)) if conf_values else None
        return {"total": total, "avg_resp": avg_resp, "avg_conf": avg_conf}

    # Cache home stats for a short TTL to avoid recomputing on every request
    _home_stats_cache = {"ts": 0.0, "value": None}

    def _get_home_stats() -> dict:
        now = time.time()
        if (now - _home_stats_cache["ts"]) > 5 or _home_stats_cache["value"] is None:
            _home_stats_cache["value"] = _compute_home_stats()
            _home_stats_cache["ts"] = now
        return _home_stats_cache["value"]

    def _select_sentiment_image(label_id: int, label_name: str) -> str:
        name = (label_name or "").lower()
        # Use actual files under src/static/images/
        # 积极.jpg、消极.jpg、一般.jpg
        if ("正" in label_name) or ("positive" in name) or ("pos" in name) or (label_id == 1):
            return "images/积极.jpg"
        if ("负" in label_name) or ("negative" in name) or ("neg" in name) or (label_id == 0):
            return "images/消极.jpg"
        if ("中性" in label_name) or ("neutral" in name) or (label_id == 2):
            return "images/一般.jpg"
        # default
        return "images/一般.jpg"

    def _find_chinese_font() -> str:
        """Return a usable Chinese font path if available, else empty string."""
        here = os.path.dirname(__file__)
        candidates = [
            os.path.join(here, "static", "fonts", "SimHei.ttf"),
            os.path.join(here, "static", "fonts", "msyh.ttc"),
            os.path.join(here, "static", "fonts", "SourceHanSansCN-Regular.otf"),
            r"C:\\Windows\\Fonts\\msyh.ttc",
            r"C:\\Windows\\Fonts\\simhei.ttf",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        # search any font dropped into static/fonts
        fonts_dir = os.path.join(here, "static", "fonts")
        if os.path.isdir(fonts_dir):
            for name in os.listdir(fonts_dir):
                if name.lower().endswith((".ttf", ".ttc", ".otf")):
                    return os.path.join(fonts_dir, name)
        return ""

    def _strip_numeric_label_prefix(s: str) -> str:
        """Strip a leading single-digit label (0/1/2) followed by punctuation/space.
        Examples handled: '1, 文本' '0\t文本' '2 文本' '1！。文本' '0- 文本'.
        Does not strip when the digit is glued to a word like '1号店'.
        """
        try:
            import re
            if not s:
                return s
            # Case 1: digit then one or more non-word chars (punctuation/space)
            m = re.match(r"^\s*([0-2])\W+(.+)$", s)
            if m and m.group(2):
                return m.group(2).strip()
            # Case 2: digit then up to 3 spaces
            m = re.match(r"^\s*([0-2])\s{1,3}(.+)$", s)
            if m and m.group(2):
                return m.group(2).strip()
            # Case 3: digit then specific separators (fallback)
            m = re.match(r"^\s*([0-2])\s*(?:[,，:：；;|/\\-]|[!！.?。])+\s*(.+)$", s)
            if m and m.group(2):
                return m.group(2).strip()
        except Exception:
            pass
        return s

    def _read_csv_from_bytes(content: bytes):
        """Read CSV from bytes with relaxed encoding handling.
        Tries: chardet-detected, utf-8, utf-8-sig, gb18030, gbk, cp936; then a tolerant fallback.
        """
        import pandas as pd
        encodings = []
        try:
            import chardet  # type: ignore
            det = chardet.detect(content)
            enc = (det or {}).get("encoding")
            if enc:
                encodings.append(enc)
        except Exception:
            pass
        encodings += ["utf-8", "utf-8-sig", "gb18030", "gbk", "cp936"]
        seen = set()
        for enc in encodings:
            key = (enc or "").lower()
            if key in seen:
                continue
            seen.add(key)
            try:
                return pd.read_csv(io.BytesIO(content), engine="python", encoding=enc)
            except Exception:
                continue
        # last resort: tolerant decode and parse
        try:
            text = content.decode("gb18030", errors="ignore")
            from io import StringIO
            return pd.read_csv(StringIO(text), engine="python")
        except Exception as e:
            raise e

    def _get_logo_path() -> str:
        """Return relative static path like 'images/logo.png' if exists, else empty.
        Tries common names and falls back to any file starting with 'logo.'.
        """
        static_images = os.path.join(os.path.dirname(__file__), "static", "images")
        candidates = ["logo.png", "logo.jpg", "logo.jpeg", "logo.svg", "logo.webp"]
        try:
            for name in candidates:
                p = os.path.join(static_images, name)
                if os.path.isfile(p):
                    return f"images/{name}"
            # fallback: any file starting with logo.
            if os.path.isdir(static_images):
                for name in os.listdir(static_images):
                    low = name.lower()
                    if low.startswith("logo."):
                        return f"images/{name}"
        except Exception:
            pass
        return ""

    def _ensure_wordcloud_dir_and_migrate() -> str:
        """Ensure a dedicated static/wordclouds directory exists and migrate old images.
        Returns absolute path to the wordclouds directory.
        """
        base_dir = os.path.dirname(__file__)
        images_dir = os.path.join(base_dir, "static", "images")
        wc_dir = os.path.join(base_dir, "static", "wordclouds")
        try:
            os.makedirs(wc_dir, exist_ok=True)
        except Exception:
            pass
        # migrate old files named wordcloud_*.png from images -> wordclouds
        try:
            if os.path.isdir(images_dir):
                for name in os.listdir(images_dir):
                    low = name.lower()
                    if low.startswith("wordcloud_") and low.endswith(".png"):
                        src = os.path.join(images_dir, name)
                        dst = os.path.join(wc_dir, name)
                        if os.path.isfile(src) and not os.path.isfile(dst):
                            try:
                                os.replace(src, dst)
                            except Exception:
                                pass
        except Exception:
            pass
        return wc_dir

    def _load_eval_df(upload_file):
        """Load evaluation dataframe from various formats: CSV/TXT, XLSX, JSON/JSONL.
        Returns pandas DataFrame or raises Exception.
        """
        import pandas as pd
        content = upload_file.read()
        # ensure we can reuse content multiple times
        ext = os.path.splitext(upload_file.filename.lower())[1]
        # Try by extension first
        def _read_csv_guess():
            return pd.read_csv(io.BytesIO(content), engine="python", sep=None)
        if ext in (".csv", ".txt"):
            return _read_csv_guess()
        if ext == ".xlsx":
            return pd.read_excel(io.BytesIO(content), engine="openpyxl")
        if ext in (".json", ".jsonl"):
            try:
                return pd.read_json(io.BytesIO(content), lines=True)
            except Exception:
                return pd.read_json(io.BytesIO(content))
        # Fallback attempts
        try:
            return _read_csv_guess()
        except Exception:
            try:
                return pd.read_json(io.BytesIO(content), lines=True)
            except Exception as e:
                raise e

    # Ensure log schema on startup
    _ensure_web_log_schema()

    @app.route("/", methods=["GET", "POST"])
    def index():
        active_tab = request.args.get("tab", "single")
        history = None
        recent_history = _read_recent_history(10)
        if request.method == "POST":
            text = request.form.get("text", "").strip()
            file = request.files.get("file")

            # Handle evaluation uploads first to avoid generic fallback
            if active_tab == "eval":
                from sklearn.metrics import confusion_matrix, classification_report
                import pandas as pd
                eval_file = request.files.get("eval_file")
                if not eval_file or not eval_file.filename:
                    flash("请上传包含 text 与 label 列的文件（支持 CSV/TXT/XLSX/JSON/JSONL）")
                    return redirect(url_for("index", tab="eval"))
                try:
                    df = _load_eval_df(eval_file)
                except Exception as e:
                    flash(f"文件解析失败: {e}")
                    return redirect(url_for("index", tab="eval"))
                if "text" not in df.columns:
                    flash("文件需包含 text 列")
                    return redirect(url_for("index", tab="eval"))
                if "label" in df.columns:
                    label_col = "label"
                elif "label_name" in df.columns:
                    label_col = "label_name"
                else:
                    flash("文件需包含 label 或 label_name 列")
                    return redirect(url_for("index", tab="eval"))
                texts = df["text"].astype(str).tolist()
                # Clean potential leading numeric label prefixes in text (e.g., "1, 文本")
                texts = [_strip_numeric_label_prefix(t) for t in texts]
                # Clean potential leading numeric label prefixes in text (e.g., "1, 文本")
                texts = [_strip_numeric_label_prefix(t) for t in texts]
                id2 = display_id2label or (getattr(model.config, "id2label", None) or {})
                label2 = getattr(model.config, "label2id", None) or {v: int(k) for k, v in id2.items()}
                num_labels = (len(id2) if isinstance(id2, dict) and id2 else None)
                # Build a robust name->id map that accepts label2id keys, id2label values, and display names
                norm_map = {}
                def _add_alias(name, idx):
                    try:
                        key = str(name).strip().lower()
                        if key:
                            norm_map[key] = int(idx)
                    except Exception:
                        pass
                for k, v in (label2.items() if isinstance(label2, dict) else []):
                    _add_alias(k, v)
                for i, name in (id2.items() if isinstance(id2, dict) else []):
                    _add_alias(name, i)
                for i, name in (display_id2label.items() if isinstance(display_id2label, dict) else []):
                    _add_alias(name, i)
                # Normalize ground-truth labels with robust handling of 1-based ids
                raw_vals = df[label_col].tolist()
                raw_strs = ["" if pd.isna(v) else str(v).strip() for v in raw_vals]
                digit_vals = [int(s) for s in raw_strs if s.isdigit()]
                is_one_based = False
                if num_labels and digit_vals:
                    s = set(digit_vals)
                    if (0 not in s) and (min(s, default=1) == 1) and (max(s, default=1) == num_labels):
                        is_one_based = True
                y_true = []
                unknown_labels = []
                for vs in raw_strs:
                    if not vs:
                        y_true.append(0)
                        continue
                    if vs.isdigit():
                        vi = int(vs)
                        if is_one_based:
                            vi = vi - 1
                        if (num_labels is not None) and (vi < 0 or vi >= num_labels):
                            unknown_labels.append(vs)
                            continue
                        y_true.append(vi)
                    else:
                        key = vs.lower()
                        if key in norm_map:
                            y_true.append(norm_map[key])
                        else:
                            unknown_labels.append(vs)
                if unknown_labels:
                    sample = ", ".join(list(dict.fromkeys(unknown_labels))[:5])
                    expect_keys = ", ".join(list(norm_map.keys())[:10])
                    flash(f"发现未知标签，共 {len(unknown_labels)} 个。例如: {sample}。请确保与 label2id 的键一致（可用键: {expect_keys} ...）")
                    return redirect(url_for("index", tab="eval"))
                y_pred = predict_texts(model, tokenizer, texts, ProjectConfig.max_length)
                # Ensure label ids align with model classes when available
                label_ids = (list(range(num_labels)) if num_labels else sorted(set(y_true) | set(map(int, y_pred))))
                cm = confusion_matrix(y_true, y_pred, labels=label_ids)
                cm_labels = [display_id2label.get(int(i), str(int(i))) for i in label_ids]
                # Use per-row (true label) sums as the x-axis max for stacked rows
                cm_max = int(cm.sum(axis=1).max()) if cm.size else 0
                # Align report labels with cm to ensure consistent order/length
                eval_report_text = classification_report(
                    y_true,
                    y_pred,
                    labels=label_ids,
                    target_names=cm_labels,
                    digits=4,
                    zero_division=0,
                )
                with open(os.path.join(get_logs_dir(), "eval_report.txt"), "w", encoding="utf-8") as f:
                    f.write(eval_report_text)
                stats = _get_home_stats()
                return render_template(
                    "index.html",
                    active_tab="eval",
                    recent_history=_read_recent_history(10),
                    home_stats=stats,
                    logo_path=_get_logo_path(),
                    cm=(cm.tolist() if cm is not None else None),
                    cm_labels=cm_labels,
                    cm_max=cm_max,
                    eval_report_text=eval_report_text,
                )

            if text:
                # Preserve original for UI, but use cleaned text for inference/logs
                raw_text = text
                clean_text = _strip_numeric_label_prefix(raw_text)
                t0 = datetime.now()
                probs = predict_proba_texts(model, tokenizer, [clean_text], ProjectConfig.max_length)[0]
                # Get top label
                top_idx = max(range(len(probs)), key=lambda i: probs[i]) if probs else 0
                label_id = int(top_idx)
                label_name = display_id2label.get(label_id, str(label_id))
                elapsed_ms = int((datetime.now() - t0).total_seconds() * 1000)
                confidence = float(probs[top_idx]) if probs else None
                _append_log([{ "idx": 0, "text": clean_text, "label_id": label_id, "label_name": label_name, "elapsed_ms": elapsed_ms, "confidence": confidence }])
                recent_history = _read_recent_history(10)
                prob_labels = [display_id2label.get(i, str(i)) for i in range(len(probs))]
                prob_values = probs
                # build inline explanation heat
                try:
                    inline_heat = explain_by_attention(model, tokenizer, clean_text, ProjectConfig.max_length)
                except Exception:
                    inline_heat = []

                stats = _get_home_stats()
                return render_template(
                    "index.html",
                    active_tab="single",
                    text=raw_text,
                    label_id=label_id,
                    label_name=label_name,
                    prob_labels=prob_labels,
                    prob_values=prob_values,
                    sentiment_img=_select_sentiment_image(label_id, label_name),
                    recent_history=recent_history,
                    inline_heat=inline_heat,
                    home_stats=stats,
                    logo_path=_get_logo_path(),
                )

            if file and file.filename:
                content_bytes = file.read()
                ext = os.path.splitext((file.filename or "").lower())[1]
                texts: List[str] = []
                if ext == ".csv":
                    try:
                        # Prefer flexible CSV parsing with encoding detection
                        df = _read_csv_from_bytes(content_bytes)
                        # Choose a text-like column if exists, else first column
                        pref = ["text", "内容", "评论", "sentence", "review", "comment"]
                        col = None
                        low_cols = {str(c).lower(): c for c in df.columns}
                        for name in pref:
                            if name in low_cols:
                                col = low_cols[name]
                                break
                        if col is None and len(df.columns) > 0:
                            col = df.columns[0]
                        if col is None:
                            raise ValueError("CSV 未发现可用文本列")
                        for v in df[col].astype(str).tolist():
                            v = (v or "").strip()
                            if not v:
                                continue
                            texts.append(_strip_numeric_label_prefix(v))
                    except Exception as e:
                        flash(f"CSV 解析失败: {e}")
                        return redirect(url_for("index", tab="batch"))
                else:
                    # Assume plain text; decode and split lines
                    lines = content_bytes.decode("utf-8", errors="ignore").splitlines()
                    for ln in lines:
                        ln = ln.strip()
                        if not ln:
                            continue
                        # Reuse the same stripping rule for batch lines
                        candidate = _strip_numeric_label_prefix(ln)
                        texts.append(candidate)
                if not texts:
                    flash("文件为空或未包含有效文本")
                    return redirect(url_for("index", tab="batch"))
                t0 = datetime.now()
                # compute probabilities for all texts to get per-item confidence
                probs_list = predict_proba_texts(model, tokenizer, texts, ProjectConfig.max_length)
                elapsed_ms = int((datetime.now() - t0).total_seconds() * 1000)
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                results = []
                # Use per-item average elapsed time for batch entries
                per_item_elapsed_ms = int(round(elapsed_ms / max(1, len(texts))))
                for i, (t, prob_vec) in enumerate(zip(texts, probs_list)):
                    if not prob_vec:
                        top_idx = 0
                        conf = None
                    else:
                        top_idx = max(range(len(prob_vec)), key=lambda j: prob_vec[j])
                        conf = float(prob_vec[top_idx])
                    label_id = int(top_idx)
                    label_name = display_id2label.get(label_id, str(label_id))
                    results.append({
                        "timestamp": now_str,
                        "idx": i,
                        "text": t,
                        "label_id": label_id,
                        "label_name": label_name,
                        "elapsed_ms": per_item_elapsed_ms,
                        "confidence": (conf if conf is not None else ""),
                    })
                _append_log(results)
                recent_history = _read_recent_history(10)
                # Generate word cloud image for batch texts
                batch_wc_path = None
                try:
                    from wordcloud import WordCloud
                    import jieba
                    # Build a merged string and tokenize Chinese
                    joined = "\n".join(texts)
                    words = " ".join(jieba.cut(joined, cut_all=False))
                    # Find Chinese font or fallback
                    font_path = _find_chinese_font() or None
                    wc = WordCloud(
                        width=900,
                        height=360,
                        background_color="white",
                        mode="RGB",
                        font_path=font_path,
                        collocations=False,
                    )
                    img = wc.generate(words).to_image()
                    # Save into dedicated wordclouds folder
                    static_wc = _ensure_wordcloud_dir_and_migrate()
                    fname = f"wordcloud_{int(datetime.now().timestamp())}.png"
                    img.save(os.path.join(static_wc, fname))
                    batch_wc_path = f"wordclouds/{fname}"
                except Exception:
                    batch_wc_path = None

                stats = _get_home_stats()
                # Build per-label distributions and word clouds
                label_counts = {}
                texts_by_label = {}
                for r in results:
                    name = r.get("label_name") or str(r.get("label_id"))
                    label_counts[name] = label_counts.get(name, 0) + 1
                    texts_by_label.setdefault(name, []).append(r.get("text", ""))
                total_n = len(results) or 1
                batch_label_ratios = [
                    {"label": k, "count": v, "ratio": float(v) / float(total_n)} for k, v in sorted(label_counts.items())
                ]
                # Generate per-label word clouds
                batch_label_clouds = {}
                try:
                    from wordcloud import WordCloud
                    import jieba
                    import re
                    font_path = _find_chinese_font() or None
                    static_wc = _ensure_wordcloud_dir_and_migrate()
                    ts_id = int(datetime.now().timestamp())
                    for label_name_key, texts_list in texts_by_label.items():
                        joined = "\n".join(texts_list)
                        words = " ".join(jieba.cut(joined, cut_all=False))
                        if not words.strip():
                            continue
                        wc = WordCloud(
                            width=600,
                            height=300,
                            background_color="white",
                            mode="RGB",
                            font_path=font_path,
                            collocations=False,
                        )
                        img = wc.generate(words).to_image()
                        safe = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(label_name_key))
                        fname = f"wordcloud_{safe}_{ts_id}.png"
                        img.save(os.path.join(static_wc, fname))
                        batch_label_clouds[label_name_key] = f"wordclouds/{fname}"
                except Exception:
                    batch_label_clouds = {}

                # Save batch prediction results to CSV for download
                try:
                    import pandas as pd
                    export_df = pd.DataFrame(results)[["idx", "text", "label_id", "label_name"]]
                    export_name = f"batch_preds_{ts_id}.csv"
                    export_path = os.path.join(get_logs_dir(), export_name)
                    export_df.to_csv(export_path, index=False)
                except Exception:
                    export_name = None

                return render_template(
                    "index.html",
                    active_tab="batch",
                    batch_results=results,
                    recent_history=recent_history,
                    batch_wordcloud=batch_wc_path,
                    batch_label_ratios=batch_label_ratios,
                    batch_label_clouds=batch_label_clouds,
                    batch_texts_by_label=texts_by_label,
                    batch_download=export_name,
                    batch_done=True,
                    home_stats=stats,
                    logo_path=_get_logo_path(),
                )

            flash("请输入文本或上传文件")
            return redirect(url_for("index", tab=active_tab))

        # load history when tab is history
        if active_tab == "history":
            import csv
            log_path = os.path.join(get_logs_dir(), "pred_logs.csv")
            rows = []
            if os.path.isfile(log_path):
                with open(log_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        r = dict(r)
                        r.setdefault("timestamp", "")
                        for key in ("timestamp", "idx", "text", "label_id", "label_name"):
                            if r.get(key) is None:
                                r[key] = ""
                            else:
                                r[key] = str(r[key])
                        rows.append(r)
            # Filters
            q = request.args.get("q", "").strip()
            label = request.args.get("label", "").strip()
            start = request.args.get("start", "").strip()
            end = request.args.get("end", "").strip()
            try:
                per_page = max(1, min(200, int(request.args.get("per_page", "20"))))
            except Exception:
                per_page = 20
            try:
                page = max(1, int(request.args.get("page", "1")))
            except Exception:
                page = 1

            def parse_ts(ts: str):
                try:
                    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
                except Exception:
                    return None

            # label options (unique names)
            label_options = sorted({r.get("label_name", "") for r in rows if r.get("label_name")})

            filtered = rows
            if q:
                q_low = q.lower()
                filtered = [r for r in filtered if q_low in r.get("text", "").lower()]
            if label:
                filtered = [r for r in filtered if r.get("label_name") == label or r.get("label_id") == label]
            if start:
                try:
                    start_dt = datetime.strptime(start, "%Y-%m-%d")
                except Exception:
                    start_dt = None
                if start_dt:
                    filtered = [r for r in filtered if (parse_ts(r.get("timestamp", "")) or datetime.min) >= start_dt]
            if end:
                try:
                    end_dt = datetime.strptime(end, "%Y-%m-%d")
                except Exception:
                    end_dt = None
                if end_dt:
                    # include the whole end day
                    end_dt = end_dt.replace(hour=23, minute=59, second=59)
                    filtered = [r for r in filtered if (parse_ts(r.get("timestamp", "")) or datetime.min) <= end_dt]

            # Sort newest first by timestamp before pagination
            filtered.sort(key=lambda r: (parse_ts(r.get("timestamp", "")) or datetime.min), reverse=True)

            # Build sentiment trend by day and totals for filtered rows
            from collections import defaultdict
            date_to_label_counts = defaultdict(lambda: defaultdict(int))
            label_totals = defaultdict(int)
            labels_set = set()
            for r in filtered:
                dt = parse_ts(r.get("timestamp", ""))
                if not dt:
                    continue
                dkey = dt.strftime("%Y-%m-%d")
                lname = r.get("label_name") or str(r.get("label_id") or "")
                if not lname:
                    continue
                labels_set.add(lname)
                date_to_label_counts[dkey][lname] += 1
                label_totals[lname] += 1
            trend_dates = sorted(date_to_label_counts.keys())
            trend_labels = sorted(labels_set)
            # Ensure every date has all labels with 0 default
            trend_matrix = []
            for lname in trend_labels:
                series = [int(date_to_label_counts[d].get(lname, 0)) for d in trend_dates]
                trend_matrix.append(series)
            total_labels = trend_labels
            total_values = [int(label_totals.get(l, 0)) for l in total_labels]

            total = len(filtered)
            pages = max(1, (total + per_page - 1) // per_page)
            if page > pages:
                page = pages
            start_idx = (page - 1) * per_page
            end_idx = start_idx + per_page
            history = filtered[start_idx:end_idx]

            # Render with extra context for filters and pagination
            stats = _get_home_stats()
            return render_template(
                "index.html",
                active_tab=active_tab,
                history=history,
                history_all=filtered,
                recent_history=recent_history,
                home_stats=stats,
                q=q,
                label=label,
                label_options=label_options,
                start=start,
                end=end,
                page=page,
                pages=pages,
                per_page=per_page,
                total=total,
                history_trend_dates=trend_dates,
                history_trend_labels=trend_labels,
                history_trend_matrix=trend_matrix,
                history_total_labels=total_labels,
                history_total_values=total_values,
                logo_path=_get_logo_path(),
            )

        # evaluation tab
        if active_tab == "eval":
            import pandas as pd
            from sklearn.metrics import confusion_matrix, classification_report
            cm = None
            cm_labels = None
            cm_max = None
            eval_report_text = None
            if request.method == "POST":
                file = request.files.get("eval_file")
                if not file or not file.filename:
                    flash("请上传包含 text 与 label 列的 CSV 文件")
                    return redirect(url_for("index", tab="eval"))
                try:
                    df = _load_eval_df(file)
                except Exception as e:
                    flash(f"文件解析失败: {e}")
                    return redirect(url_for("index", tab="eval"))
                if "text" not in df.columns:
                    flash("CSV 需包含 text 列")
                    return redirect(url_for("index", tab="eval"))
                # normalize label column
                if "label" in df.columns:
                    label_col = "label"
                elif "label_name" in df.columns:
                    label_col = "label_name"
                else:
                    flash("CSV 需包含 label 或 label_name 列")
                    return redirect(url_for("index", tab="eval"))
                texts = df["text"].astype(str).tolist()
                # build y_true with robust normalization (support 1-based ids)
                id2 = display_id2label or (getattr(model.config, "id2label", None) or {})
                label2 = getattr(model.config, "label2id", None) or {v: int(k) for k, v in id2.items()}
                num_labels = (len(id2) if isinstance(id2, dict) and id2 else None)
                # Build a robust name->id map that accepts label2id keys, id2label values, and display names
                norm_map = {}
                def _add_alias(name, idx):
                    try:
                        key = str(name).strip().lower()
                        if key:
                            norm_map[key] = int(idx)
                    except Exception:
                        pass
                for k, v in (label2.items() if isinstance(label2, dict) else []):
                    _add_alias(k, v)
                for i, name in (id2.items() if isinstance(id2, dict) else []):
                    _add_alias(name, i)
                for i, name in (display_id2label.items() if isinstance(display_id2label, dict) else []):
                    _add_alias(name, i)
                raw_vals = df[label_col].tolist()
                raw_strs = ["" if pd.isna(v) else str(v).strip() for v in raw_vals]
                digit_vals = [int(s) for s in raw_strs if s.isdigit()]
                is_one_based = False
                if num_labels and digit_vals:
                    s = set(digit_vals)
                    if (0 not in s) and (min(s, default=1) == 1) and (max(s, default=1) == num_labels):
                        is_one_based = True
                y_true = []
                unknown_labels = []
                for vs in raw_strs:
                    if not vs:
                        y_true.append(0)
                        continue
                    if vs.isdigit():
                        vi = int(vs)
                        if is_one_based:
                            vi = vi - 1
                        if (num_labels is not None) and (vi < 0 or vi >= num_labels):
                            unknown_labels.append(vs)
                            continue
                        y_true.append(vi)
                    else:
                        key = vs.lower()
                        if key in norm_map:
                            y_true.append(norm_map[key])
                        else:
                            unknown_labels.append(vs)
                if unknown_labels:
                    sample = ", ".join(list(dict.fromkeys(unknown_labels))[:5])
                    expect_keys = ", ".join(list(norm_map.keys())[:10])
                    flash(f"发现未知标签，共 {len(unknown_labels)} 个。例如: {sample}。请确保与 label2id 的键一致（可用键: {expect_keys} ...）")
                    return redirect(url_for("index", tab="eval"))
                # predictions
                y_pred = predict_texts(model, tokenizer, texts, ProjectConfig.max_length)
                # labels list aligned with model classes when available
                label_ids = (list(range(num_labels)) if num_labels else sorted(set(y_true) | set(map(int, y_pred))))
                cm = confusion_matrix(y_true, y_pred, labels=label_ids)
                cm_labels = [display_id2label.get(int(i), str(int(i))) for i in label_ids]
                cm_max = int(cm.sum(axis=1).max()) if cm.size else 0
                eval_report_text = classification_report(
                    y_true,
                    y_pred,
                    labels=label_ids,
                    target_names=cm_labels,
                    digits=4,
                    zero_division=0,
                )
                # save report for download
                logs_dir = get_logs_dir()
                with open(os.path.join(logs_dir, "eval_report.txt"), "w", encoding="utf-8") as f:
                    f.write(eval_report_text)
            stats = _get_home_stats()
            return render_template(
                "index.html",
                active_tab=active_tab,
                recent_history=recent_history,
                home_stats=stats,
                logo_path=_get_logo_path(),
                cm=(cm.tolist() if cm is not None else None),
                cm_labels=cm_labels,
                cm_max=cm_max,
                eval_report_text=eval_report_text,
            )

        stats = _get_home_stats()
        return render_template("index.html", active_tab=active_tab, history=history, recent_history=recent_history, home_stats=stats, logo_path=_get_logo_path())

    @app.route("/download_report", methods=["GET"])
    def download_report():
        logs_dir = get_logs_dir()
        path = os.path.join(logs_dir, "eval_report.txt")
        if not os.path.isfile(path):
            flash("暂无可下载的评测报告，请先在评测页上传数据评测。")
            return redirect(url_for("index", tab="eval"))
        return send_from_directory(logs_dir, "eval_report.txt", as_attachment=True)

    def _delete_history_row(timestamp: str, idx: str, text: str) -> int:
        """Delete one row from pred_logs.csv matching timestamp+idx+text. Returns number of rows deleted (0/1+)."""
        import csv
        logs_dir = get_logs_dir()
        log_path = os.path.join(logs_dir, "pred_logs.csv")
        if not os.path.isfile(log_path):
            return 0
        tmp_path = os.path.join(logs_dir, "pred_logs.tmp.csv")
        deleted = 0
        with open(log_path, "r", encoding="utf-8", newline="") as src, \
             open(tmp_path, "w", encoding="utf-8", newline="") as dst:
            reader = csv.DictReader(src)
            fieldnames = ["timestamp", "idx", "text", "label_id", "label_name", "elapsed_ms", "confidence"]
            writer = csv.DictWriter(dst, fieldnames=fieldnames)
            writer.writeheader()
            for r in reader:
                r_ts = str(r.get("timestamp", ""))
                r_idx = str(r.get("idx", ""))
                r_text = str(r.get("text", ""))
                if r_ts == str(timestamp) and r_idx == str(idx) and r_text == str(text):
                    deleted += 1
                    continue
                writer.writerow({k: r.get(k, "") for k in fieldnames})
        try:
            os.replace(tmp_path, log_path)
        except Exception:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        return deleted

    def _clear_history_log() -> None:
        import csv
        logs_dir = get_logs_dir()
        log_path = os.path.join(logs_dir, "pred_logs.csv")
        os.makedirs(logs_dir, exist_ok=True)
        with open(log_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["timestamp", "idx", "text", "label_id", "label_name", "elapsed_ms", "confidence"])
            writer.writeheader()

    @app.route("/history/delete", methods=["POST"])
    def history_delete():
        ts = request.form.get("timestamp", "")
        idx = request.form.get("idx", "")
        text = request.form.get("text", "")
        n = _delete_history_row(ts, idx, text)
        if n:
            flash("已删除 1 条记录")
        else:
            flash("未找到要删除的记录")
        return redirect(url_for("index", tab="history"))

    @app.route("/history/clear", methods=["POST"])
    def history_clear():
        _clear_history_log()
        flash("已清空历史记录")
        return redirect(url_for("index", tab="history"))

    @app.route("/download_batch/<path:filename>")
    def download_batch(filename: str):
        # Security: only allow files inside logs dir
        logs_dir = get_logs_dir()
        safe_path = os.path.join(logs_dir, os.path.basename(filename))
        if not os.path.isfile(safe_path):
            flash("文件不存在或已删除")
            return redirect(url_for("index", tab="batch"))
        return send_from_directory(logs_dir, os.path.basename(filename), as_attachment=True)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=True)



