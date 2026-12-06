"""Plot saved read-only training diagnostics; does not load or train a model."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", type=Path, required=True)
    args = parser.parse_args()
    d = json.loads(args.diagnostics.read_text())
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    epochs = [r["epoch"] for r in d["history"]]
    for ax, key, title in zip(axes[0], ["alignment", "reconstruction"],
                              ["InfoNCE", "Reconstruction (four paths)"]):
        for split, label, color in [("align_train", "Train (online)", "#147d92"),
                                    ("align_val", "Validation", "#d35d38")]:
            ax.plot(epochs, [r[split][key] for r in d["history"]],
                    label=label, color=color, linewidth=2)
        ax.set(title=title, xlabel="Epoch", ylabel="Loss", xticks=[1, 5, 10, 15, 20])
        ax.axvline(1, color="gray", linestyle=":", label="Best total val: epoch 1")
        ax.grid(alpha=.15)
        ax.legend(fontsize=9)
    ax = axes[1, 0]
    xpos = np.arange(2)
    series = [("real_depth_contact_mae_um", "Real -> sim", "#147d92"),
              ("sim_depth_contact_mae_um", "Sim -> sim", "#d35d38"),
              ("zero_depth_contact_mae_um", "Predict zero", "#a5acb5")]
    for i, (key, label, color) in enumerate(series):
        y = [d["evaluation"]["last"][s]["overall"][key] for s in ["align_train", "align_val"]]
        bars = ax.bar(xpos + (i - 1) * .25, y, .24, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
    ax.set(xticks=xpos, xticklabels=["Train", "Validation"], ylim=(0, 16),
           ylabel="Contact-cell MAE (µm)", title="Epoch 20: true contact cells (>1 µm)")
    ax.legend(fontsize=9, loc="upper left")
    ax = axes[1, 1]
    cells = [49, 60, 61, 72, 73]
    r = d["evaluation"]["last"]["align_val"]["contact_states"]["both_contact"]
    for i, (prefix, suffix, label, color) in enumerate([
        ("depth", "target", "Target", "#a5acb5"),
        ("real_depth", "pred", "Real -> sim", "#147d92"),
        ("sim_depth", "pred", "Sim -> sim", "#d35d38"),
    ]):
        y = [r[f"{prefix}_cell_{c}_{suffix}_um"] for c in cells]
        ax.bar(np.arange(5) + (i - 1) * .25, y, .24, label=label, color=color)
    ax.set(xticks=np.arange(5), xticklabels=cells, xlabel="Taxel index (zero-based)",
           ylabel="Mean depth (µm)", title="Validation contact frames: wrong spatial pattern")
    ax.legend(fontsize=9)
    fig.suptitle("ID3 pretrain v1 — checkpoint diagnosis", fontsize=16)
    fig.savefig(args.diagnostics.with_name("training_diagnosis.png"), dpi=170)
    fig.savefig(args.diagnostics.with_name("training_diagnosis.svg"))
    plt.close(fig)


if __name__ == "__main__":
    main()
