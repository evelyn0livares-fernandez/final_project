#!/usr/bin/env python3
"""
plot_training.py - train the 1D CNN on one dataset and plot training and validation accuracy
against epoch.

Usage:
    python plot_training.py --data data/bc30.csv --pool max --blocks 4 --out training_curve.png
    python plot_training.py --data data/bc30.csv --pool flatten --blocks 3 --out training_curve_flatten.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

TRAIN_COLOR, VAL_COLOR, INK, INK2, GRID = "#444444", "#257de0", "#191919", "#666666", "#e6e6e6"


def plot_history(history, path, title="Training and validation accuracy"):
    """Save a figure of train_acc and val_acc against epoch, with the best
    validation epoch marked. `history` is the list returned by train.train_model.

    Args:
        history: List of per-epoch dicts from train.train_model
        path: Output image path (.png)
        title: Plot title

    Returns:
        None. Saves a figure.
    """
    if not history:
        raise ValueError("history is empty")
    epochs = [h["epoch"] for h in history]
    train = [100 * h["train_acc"] for h in history]
    val = [100 * h["val_acc"] for h in history]
    best = max(range(len(val)), key=lambda i: val[i])

    fig, ax = plt.subplots(figsize=(10, 5.8), facecolor="white")
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb"); ax.spines["bottom"].set_color("#bbbbbb")
    ax.grid(axis="y", color=GRID, linewidth=1); ax.set_axisbelow(True)
    ax.plot(epochs, train, color=TRAIN_COLOR, linewidth=2.2, linestyle=(0, (5, 3)), zorder=3)
    ax.plot(epochs, val, color=VAL_COLOR, linewidth=2.6, zorder=4)
    ax.scatter([epochs[best]], [val[best]], s=90, color=VAL_COLOR, edgecolor="white", linewidth=2, zorder=5)
    ax.annotate(f"best validation: {val[best]:.0f}% (epoch {epochs[best]})", (epochs[best], val[best]),
                textcoords="offset points", xytext=(18, -38), ha="left", fontsize=12, color=INK,
                arrowprops={"arrowstyle": "-", "color": "#999999", "linewidth": 1})
    ax.text(epochs[-1] + 0.3, train[-1], "training", color=INK, fontsize=14, fontweight="bold", va="center")
    ax.text(epochs[-1] + 0.3, val[-1], "validation", color=INK, fontsize=14, fontweight="bold", va="center")
    ax.set_xlim(min(epochs) - 0.5, max(epochs) + 5)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20)); ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(length=0, labelsize=13, colors=INK2)
    ax.set_xlabel("Epoch", fontsize=14, color=INK2, labelpad=10)
    ax.set_ylabel("Accuracy", fontsize=14, color=INK2, labelpad=10)
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold", color=INK, pad=14)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main(argv=None):
    """Command-line entry point: train a CNN and save its accuracy curves.

    Args:
        argv: Command-line arguments (None = use sys.argv)

    Returns:
        None
    """
    p = argparse.ArgumentParser(description="Train the 1D CNN and plot training / validation accuracy.")
    p.add_argument("--data", required=True, help="dataset .csv from data_generator.py")
    p.add_argument("--pool", choices=("flatten", "max"), default="max")
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="training_curve.png")
    a = p.parse_args(argv)

    import train                                   # PyTorch is only needed from here on
    from data_generator import load_dataset
    data = load_dataset(a.data)
    _model, history = train.train_model(data, epochs=a.epochs, seed=a.seed, patience=a.patience,
                                        pool=a.pool, blocks=a.blocks)
    plot_history(history, a.out, f"Training and validation accuracy ({a.pool} head, {a.blocks} blocks)")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
