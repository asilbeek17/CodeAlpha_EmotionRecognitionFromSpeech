#!/usr/bin/env python3
"""Collect the runs in reports/runs into tables and figures.

Each speaker is in exactly one test fold, so the predictions of the five folds
are pooled and scored once. The default model for the app is chosen on the
validation score, never on the test score.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ser.config import EMOTIONS, MODEL_DIR, N_FOLDS, REPORT_DIR  # noqa: E402
from ser.datasets import parse_filename  # noqa: E402
from ser.metrics import confusion, scores  # noqa: E402

NAMES = {"svm": "SVM baseline", "cnn": "CNN", "lstm": "LSTM", "cnn_lstm": "CNN + LSTM"}
BLUE, GREY, INK = "#257de0", "#a9b2bf", "#222222"


def load_runs():
    runs = {}
    for name in NAMES:
        files = [REPORT_DIR / "runs" / f"{name}_fold{i}.json" for i in range(N_FOLDS)]
        if all(f.exists() for f in files):
            runs[name] = [json.loads(f.read_text()) for f in files]
        else:
            print(f"skipping {name}: not all {N_FOLDS} folds are there")
    return runs


def summarise(folds):
    true = sum((f["test_true"] for f in folds), [])
    pred = sum((f["test_pred"] for f in folds), [])
    files = sum((f["test_files"] for f in folds), [])
    out = scores(true, pred)
    out["uar_std"] = float(np.std([f["test"]["uar"] for f in folds]))
    if "val_uar" in folds[0]:
        out["val_uar"] = float(np.mean([f["val_uar"] for f in folds]))

    corpora = [parse_filename(f).corpus for f in files]
    out["by_corpus"] = {}
    for corpus in sorted(set(corpora)):
        keep = [i for i, c in enumerate(corpora) if c == corpus]
        part = scores([true[i] for i in keep], [pred[i] for i in keep])
        out["by_corpus"][corpus] = {"accuracy": part["accuracy"], "uar": part["uar"], "clips": len(keep)}
    return out, confusion(true, pred)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


def plot_confusion(matrix, title, path):
    share = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            if share[i, j] >= 0.005:
                ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center",
                        color="white" if share[i, j] > 0.5 else INK, fontsize=9)
    ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=35, ha="right")
    ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_comparison(summary, path):
    names = sorted(summary, key=lambda n: summary[n]["uar"])
    values = [summary[n]["uar"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(names) + 1.2))
    ax.barh([NAMES[n] for n in names], values, height=0.6,
            color=[GREY if n == "svm" else BLUE for n in names],
            xerr=[summary[n]["uar_std"] for n in names], error_kw={"ecolor": INK, "lw": 1})
    for y, (n, v) in enumerate(zip(names, values)):
        ax.text(v + summary[n]["uar_std"] + 0.012, y, f"{v:.1%}", va="center", fontsize=10)
    ax.axvline(1 / len(EMOTIONS), color=INK, lw=1, ls=":")
    ax.text(1 / len(EMOTIONS) + 0.008, len(names) - 0.45, "chance", fontsize=8)
    ax.set_xlim(0, 0.9)
    ax.set_ylim(-0.6, len(names) - 0.2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Unweighted average recall on unseen speakers (bar: spread over folds)",
                 loc="left", fontsize=10)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_history(folds, name, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, title in ((axes[0], "loss", "training loss"),
                           (axes[1], "val_uar", "validation UAR")):
        for f in folds:
            ax.plot([h["epoch"] for h in f["history"]], [h[key] for h in f["history"]],
                    color=BLUE, alpha=0.45, lw=1.5)
        ax.set_title(f"{NAMES[name]}: {title}", loc="left", fontsize=10)
        ax.set_xlabel("epoch (one line per fold)", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    runs = load_runs()
    if not runs:
        raise SystemExit("Nothing to report. Run scripts/train.py first.")

    summary, matrices = {}, {}
    for name, folds in runs.items():
        summary[name], matrices[name] = summarise(folds)

    networks = [n for n in summary if "val_uar" in summary[n]]
    best = max(networks, key=lambda n: summary[n]["val_uar"])
    (MODEL_DIR / "best.txt").write_text(best + "\n")

    plot_confusion(matrices[best], f"{NAMES[best]}, unseen speakers (rows add to 100%)",
                   REPORT_DIR / "confusion_matrix.png")
    plot_comparison(summary, REPORT_DIR / "model_comparison.png")
    plot_history(runs[best], best, REPORT_DIR / "training_curves.png")
    (REPORT_DIR / "results.json").write_text(json.dumps({"best": best, "models": summary}, indent=2))

    lines = ["| Model | Accuracy | UAR | Macro F1 | Validation UAR |", "|---|---|---|---|---|"]
    for name in sorted(summary, key=lambda n: -summary[n]["uar"]):
        s = summary[name]
        val = f"{s['val_uar']:.1%}" if "val_uar" in s else "-"
        lines.append(f"| {NAMES[name]} | {s['accuracy']:.1%} | {s['uar']:.1%} ± "
                     f"{s['uar_std']:.1%} | {s['macro_f1']:.1%} | {val} |")
    table = "\n".join(lines)
    (REPORT_DIR / "results_table.md").write_text(table + "\n")
    print(table)
    print("\ndefault model:", best)
    for corpus, s in summary[best]["by_corpus"].items():
        print(f"  {corpus}: acc {s['accuracy']:.1%}, uar {s['uar']:.1%} ({s['clips']} clips)")


if __name__ == "__main__":
    main()
