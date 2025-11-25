"""
Plot training loss and eval F1/loss curves from a HuggingFace Trainer trainer_state.json.

Usage examples (from project root):
  python -m src.plot_curves --checkpoint_dir outputs/wwm/checkpoint-765
  python -m src.plot_curves --state outputs/wwm/checkpoint-765/trainer_state.json

Outputs:
  - <dir>/training_curves.png
  - <dir>/training_logs.csv
"""

import argparse
import json
import os
from typing import Dict, Any, List


def _abs(path: str) -> str:
    if os.path.isabs(path):
        return path
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    return os.path.abspath(os.path.join(here, path))


def _load_state(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_csv(log_history: List[Dict[str, Any]], out_dir: str) -> str:
    import csv
    csv_path = os.path.join(out_dir, "training_logs.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "epoch", "loss", "eval_loss", "eval_f1"]) 
        writer.writeheader()
        for r in log_history:
            writer.writerow({
                "step": r.get("step"),
                "epoch": r.get("epoch"),
                "loss": r.get("loss"),
                "eval_loss": r.get("eval_loss"),
                "eval_f1": r.get("eval_f1"),
            })
    return csv_path


def _plot(log_history: List[Dict[str, Any]], out_dir: str) -> str:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return ""
    steps, losses = [], []
    epochs_f1, f1s = [], []
    epochs_eloss, eloss = [], []
    for r in log_history:
        if "loss" in r and "step" in r:
            steps.append(int(r.get("step")))
            losses.append(float(r.get("loss")))
        if "eval_f1" in r and "epoch" in r:
            epochs_f1.append(float(r.get("epoch")))
            f1s.append(float(r.get("eval_f1")))
        if "eval_loss" in r and "epoch" in r:
            epochs_eloss.append(float(r.get("epoch")))
            eloss.append(float(r.get("eval_loss")))
    if not (steps or epochs_f1 or epochs_eloss):
        return ""
    plt.figure(figsize=(9, 4.8))
    ax1 = plt.gca()
    if steps:
        ax1.plot(steps, losses, label="train_loss", color="#2563eb")
        ax1.set_xlabel("step")
        ax1.set_ylabel("train_loss")
    if epochs_f1:
        ax2 = ax1.twinx()
        ax2.plot(epochs_f1, f1s, label="eval_f1", color="#10b981")
        ax2.set_ylabel("eval_f1")
    if epochs_eloss:
        ax3 = ax1.twinx()
        ax3.spines["right"].set_position(("axes", 1.08))
        ax3.plot(epochs_eloss, eloss, label="eval_loss", color="#f59e0b")
        ax3.set_ylabel("eval_loss")
    # Compose legend
    lines, labels = [], []
    for ax in plt.gcf().axes:
        for line in ax.get_lines():
            lines.append(line)
        for lab in [l.get_label() for l in ax.get_lines()]:
            labels.append(lab)
    if lines:
        plt.legend(lines, labels, loc="best")
    plt.title("Training Curves")
    out_png = os.path.join(out_dir, "training_curves.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", type=str, default="")
    ap.add_argument("--state", type=str, default="")
    args = ap.parse_args()

    state_path = args.state
    if not state_path:
        if not args.checkpoint_dir:
            raise SystemExit("Provide --checkpoint_dir or --state")
        state_path = os.path.join(args.checkpoint_dir, "trainer_state.json")
    state_path = _abs(state_path)
    if not os.path.isfile(state_path):
        raise SystemExit(f"Not found: {state_path}")
    out_dir = os.path.dirname(state_path)
    state = _load_state(state_path)
    log_hist = state.get("log_history", [])
    _write_csv(log_hist, out_dir)
    out_png = _plot(log_hist, out_dir)
    print(out_png or "training_curves.png not generated (matplotlib missing or no logs)")


if __name__ == "__main__":
    main()





