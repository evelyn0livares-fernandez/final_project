"""preprocessing.py - normalization performed on each read before it is fed to a classifier."""
import numpy as np


def normalize_read(signal):
    """Z-score one read on its own: (x - mean) / std, so it has mean 0 and spread 1.
    Raises ValueError for a constant signal.

    Args:
        signal: 1D array of current samples for one read

    Returns:
        A new array with mean 0 and standard deviation 1

    Raises:
        ValueError: if the signal is constant (zero spread)
    """
    x = np.asarray(signal, dtype=float)
    scale = x.std()
    if scale == 0:
        raise ValueError("cannot normalize a constant signal")
    return (x - x.mean()) / scale
