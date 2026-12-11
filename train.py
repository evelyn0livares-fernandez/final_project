#!/usr/bin/env python3
"""
train.py - train the 1D CNN on a dataset made by data_generator.py and report test accuracy.

The model is trained on the training split, the epoch with the best validation accuracy is
kept (training stops early if validation stops improving), and the test split is used once,
at the end.

Usage:
    python train.py --data data/plain.csv
    python train.py --data data/plain.csv --epochs 40 --lr 0.001 --out cnn1d.pt
    python train.py --data data/bc30.csv --pool max --blocks 4     # barcode at a random position
"""
import argparse
import random

import numpy as np
import torch
from torch import nn

from data_generator import load_dataset
from dtw_algorithm import confusion_matrix
from cnn_models import CNN1D, POOLS


def set_seed(seed):
    """Seed every random number generator involved, for repeatable runs.

    Args:
        seed: Integer seed.

    Returns:
        None.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device():
    """Choose where to run the network.

    Returns:
        torch.device: the GPU if one is available, otherwise the CPU.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensors(X, y):
    """Reads (n, length) -> (n, 1, length) float tensor; labels -> long tensor.

    Args:
        X: Array of reads, shape (n, length).
        y: Array of integer labels.

    Returns:
        (inputs, labels): float tensor (n, 1, length) and long tensor (n,).
    """
    return (torch.as_tensor(np.asarray(X), dtype=torch.float32).unsqueeze(1),
            torch.as_tensor(np.asarray(y), dtype=torch.long))


def prepare_inputs(data):
    """Network inputs for every read, (n, 1, length), and the labels.

    Args:
        data: Dataset dict.

    Returns:
        (inputs, labels) tensors for every read.
    """
    return to_tensors(data["X"], data["y"])


def build_model(X, n_classes, pool="flatten", blocks=3):
    """Create the network matching the prepared inputs X. `blocks` is the number of
    convolution blocks (more blocks see a wider stretch of the read).

    Args:
        X: Prepared input tensor (gives the read length).
        n_classes: Number of classes.
        pool: 'flatten' or 'max' head.
        blocks: Number of conv blocks.

    Returns:
        A new, untrained CNN1D.
    """
    channels = tuple(min(16 * 2 ** i, 64) for i in range(blocks))
    return CNN1D(X.shape[-1], n_classes, channels=channels, pool=pool)


def predict(model, X, device, batch_size=256):
    """Predicted class index for every row of X (a (n, 1, length) tensor).

    Args:
        model: The network.
        X: Input tensor (n, 1, length).
        device: torch device.
        batch_size: Reads per forward pass.

    Returns:
        NumPy array with the predicted class for every row.
    """
    model.eval()
    guesses = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            guesses.append(model(X[i:i + batch_size].to(device)).argmax(dim=1).cpu())
    return torch.cat(guesses).numpy()


def accuracy(model, X, y, device):
    """Accuracy of the network on a set of reads.

    Args:
        model: The network.
        X: Input tensor.
        y: Label tensor.
        device: torch device.

    Returns:
        Fraction of reads classified correctly (0 to 1).
    """
    return float(np.mean(predict(model, X, device) == y.numpy()))


def train_model(data, epochs=30, lr=1e-3, batch_size=32, seed=0, patience=8, device=None,
                verbose=True, pool="flatten", blocks=3):
    """Train a CNN on data["train_idx"]. Returns (model with the best-validation weights,
    history), where history is a list of {"epoch", "train_loss", "train_acc", "val_acc"}.
    train_acc is measured on the training reads after each epoch, with the network in
    evaluation mode (so it is not the running average over the epoch).

    Args:
        data: Dataset dict with train/val/test indices.
        epochs: Maximum number of passes over the training data.
        lr: Adam learning rate.
        batch_size: Reads per training step.
        seed: Random seed.
        patience: Stop after this many epochs without a better validation accuracy.
        device: torch device (None = pick automatically).
        verbose: Print one line per epoch.
        pool: 'flatten' or 'max' head.
        blocks: Number of conv blocks.

    Returns:
        (model, history): the network with its best-validation weights, and one dict per
        epoch.
    """
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    set_seed(seed)
    device = device or pick_device()
    X, y = prepare_inputs(data)
    train_idx = torch.as_tensor(data["train_idx"], dtype=torch.long)
    val_idx = torch.as_tensor(data["val_idx"], dtype=torch.long)
    model = build_model(X, len(data["sequences"]), pool, blocks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    shuffler = torch.Generator().manual_seed(seed)

    best_acc, best_state, stale, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), generator=shuffler)]
        total = 0.0
        for i in range(0, len(order), batch_size):
            batch = order[i:i + batch_size]
            xb, yb = X[batch].to(device), y[batch].to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        train_acc = accuracy(model, X[train_idx], y[train_idx], device)
        val_acc = accuracy(model, X[val_idx], y[val_idx], device)
        history.append({"epoch": epoch, "train_loss": total / len(order),
                        "train_acc": train_acc, "val_acc": val_acc})
        if verbose:
            print(f"epoch {epoch:3d}  train loss {total / len(order):.4f}  "
                  f"train acc {train_acc:.3f}  val acc {val_acc:.3f}")
        if val_acc > best_acc:
            best_acc, stale = val_acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                if verbose:
                    print(f"no improvement for {patience} epochs, stopping")
                break
    model.load_state_dict(best_state)
    return model, history


def evaluate(model, data, device=None):
    """Accuracy and confusion matrix on the test split.

    Args:
        model: Trained network.
        data: Dataset dict.
        device: torch device (None = pick automatically).

    Returns:
        Dict with 'accuracy' and 'confusion' on the test split.
    """
    device = device or pick_device()
    X, y = prepare_inputs(data)
    test = torch.as_tensor(data["test_idx"], dtype=torch.long)
    predicted = predict(model, X[test], device)
    truth = y[test].numpy()
    return {"accuracy": float(np.mean(predicted == truth)),
            "confusion": confusion_matrix(truth, predicted, len(data["sequences"]))}


def main(argv=None):
    """Command-line entry point: train the CNN on a dataset.

    Args:
        argv: Command-line arguments (None = use sys.argv).

    Returns:
        None. Trains, then prints test accuracy and the confusion matrix.
    """
    p = argparse.ArgumentParser(description="Train the 1D CNN.")
    p.add_argument("--data", required=True, help="dataset .csv from data_generator.py")
    p.add_argument("--pool", choices=POOLS, default="flatten",
                   help="max = find the pattern anywhere in the read (use for barcode data)")
    p.add_argument("--blocks", type=int, default=3, help="number of convolution blocks")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patience", type=int, default=8, help="epochs without improvement before stopping")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="save the trained weights here (e.g. cnn1d.pt)")
    a = p.parse_args(argv)

    data = load_dataset(a.data)
    device = pick_device()
    print(f"model: 1D CNN, pooling: {a.pool}, conv blocks: {a.blocks}")
    print(f"device: {device}, train/val/test: {len(data['train_idx'])}/"
          f"{len(data['val_idx'])}/{len(data['test_idx'])}")
    model, _history = train_model(data, a.epochs, a.lr, a.batch_size, a.seed, a.patience, device,
                                True, a.pool, a.blocks)
    result = evaluate(model, data, device)
    n_classes = len(data["sequences"])
    print(f"\ntest accuracy: {result['accuracy']:.3f}  (chance {1 / n_classes:.2f})")
    print("confusion matrix (rows true, columns predicted):")
    print(result["confusion"])
    if a.out:
        torch.save(model.state_dict(), a.out)
        print(f"saved weights to {a.out}")


if __name__ == "__main__":
    main()
