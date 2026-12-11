#!/usr/bin/env python3
"""
dtw_algorithm.py - template-matching baseline to classify synthetic nanopore reads.

For every class the sequence is known, so its ideal trace can be built without any
training: the expected level of each k-mer, held for a typical dwell, z-scored and
resampled exactly like the simulated reads. A read is assigned to a class with the closest
matching template. The distance is DTW (dynamic time warping), which lets the time axis stretch
locally, so a level that was held longer or shorter than the template can still line up.
No learning is involved, so this is the baseline algorithm a CNN is tested against.

Usage:
    python dtw_algorithm.py --data data/plain.csv --model 9mer_levels_v1.txt
"""
import argparse

import numpy as np

import sequence_to_current as nd
from data_generator import load_dataset, resample
from preprocessing import normalize_read

DEFAULT_BAND = 25      # max shift between the two time axes


def dtw_distance(a, b, band=None):
    """DTW distance between two 1D signals: the square root of the smallest total squared
    difference over all monotone alignments. `band` limits how far apart matched points may
    be (|i - j| <= band); None allows any alignment. Distance 0 means identical up to
    stretching.

    Args:
        a: First 1D signal.
        b: Second 1D signal.
        band: Largest allowed index offset |i - j| (None = unlimited).

    Returns:
        The DTW distance (0 means identical up to warping).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("signals must not be empty")
    if band is not None:
        if band < 0:
            raise ValueError("band must not be negative")
        band = max(band, abs(n - m))                 # otherwise no path would exist
    inf = np.inf
    two_back = np.full(n + 1, inf)                   # anti-diagonal k-2 (indexed by i)
    two_back[0] = 0.0
    one_back = np.full(n + 1, inf)                   # anti-diagonal k-1
    for k in range(2, n + m + 1):                    # walk the anti-diagonals i + j = k
        lo, hi = max(1, k - m), min(n, k - 1)
        if band is not None:                         # keep |i - j| = |2i - k| <= band
            lo = max(lo, int(np.ceil((k - band) / 2)))
            hi = min(hi, int(np.floor((k + band) / 2)))
        current = np.full(n + 1, inf)
        if lo <= hi:
            i = np.arange(lo, hi + 1)
            cost = (a[i - 1] - b[k - i - 1]) ** 2
            best = np.minimum(np.minimum(two_back[i - 1], one_back[i - 1]), one_back[i])
            current[i] = cost + best
        two_back, one_back = one_back, current
    return float(np.sqrt(one_back[n]))


def subsequence_dtw_distance(template, read):
    """Distance from `template` to the best-matching stretch anywhere inside `read`: DTW in
    which the template must be matched in full but may start and end at any point of the
    read.

    Args:
        template: The pattern to find
        read: Longer signal to search in

    Returns:
        Distance from the template to its best-matching stretch of the read
    """
    a, b = np.asarray(template, dtype=float), np.asarray(read, dtype=float)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("signals must not be empty")
    inf = np.inf
    two_back = np.full(n + 1, inf)
    two_back[0] = 0.0
    one_back = np.full(n + 1, inf)
    one_back[0] = 0.0
    best = inf
    for k in range(2, n + m + 1):
        lo, hi = max(1, k - m), min(n, k - 1)
        current = np.full(n + 1, inf)
        current[0] = 0.0 if k <= m else inf
        if lo <= hi:
            i = np.arange(lo, hi + 1)
            cost = (a[i - 1] - b[k - i - 1]) ** 2
            bests = np.minimum(np.minimum(two_back[i - 1], one_back[i - 1]), one_back[i])
            current[i] = cost + bests
            if hi == n:
                best = min(best, current[n])
        two_back, one_back = one_back, current
    return float(np.sqrt(best))


def barcode_template(barcode, model, k, read_bases, length=256):
    """Ideal signal of a barcode inside a read of `read_bases` bases that was resampled to
    `length` points: the barcode's expected levels, each held for the number of points one
    level occupies in such a read. Not z-scored; model levels are already on the scale the
    z-scored reads use.

    Args:
        barcode: Barcode DNA string.
        model: Dict mapping k-mer to (mean, stdv).
        k: k-mer length.
        read_bases: Bases in the read the barcode sits in.
        length: Points each read is resampled to.

    Returns:
        1D array: the barcode's expected levels, each repeated for the points one level
        occupies.
    """
    means = np.array([mean for mean, _sd in nd.seq_to_levels(barcode, model, k)])
    points_per_level = max(1, int(round(length / (read_bases - k + 1))))
    return np.repeat(means, points_per_level)


def expected_template(seq, model, k, length=256, dwell=10):
    """Ideal trace of `seq`: its expected k-mer levels, each held `dwell` samples, z-scored
    and resampled to `length` points (the same processing the simulated reads get).

    Args:
        seq: DNA string.
        model: Dict mapping k-mer to (mean, stdv).
        k: k-mer length.
        length: Points to resample to.
        dwell: Samples each level is held.

    Returns:
        1D array of `length` points: the ideal, z-scored trace of seq.
    """
    means = np.array([mean for mean, _sd in nd.seq_to_levels(seq, model, k)])
    return resample(normalize_read(np.repeat(means, int(round(dwell)))), length)


def classify(reads, templates, method="dtw", band=DEFAULT_BAND):
    """Index of the closest template for each read. Also returns the distance matrix
    (reads x templates). method is "dtw" or "subsequence" (find the template
    anywhere inside the read, for barcode data).

    Args:
        reads: 2D array, one read per row.
        templates: List of 1D template arrays, one per class.
        method: 'dtw' or 'subsequence'.
        band: DTW band width.

    Returns:
        (predicted, dist): the closest template index per read, and the reads x templates
        distance matrix.
    """
    if method not in ("dtw", "subsequence"):
        raise ValueError('method must be "dtw" or "subsequence"')
    reads = np.asarray(reads, dtype=float)
    dist = np.zeros((len(reads), len(templates)))
    for i, read in enumerate(reads):
        for j, template in enumerate(templates):
            if method == "dtw":
                dist[i, j] = dtw_distance(read, template, band)
            else:
                dist[i, j] = subsequence_dtw_distance(template, read)
    return dist.argmin(axis=1), dist


def confusion_matrix(true, predicted, n_classes):
    """Rows are the true class, columns the predicted class.

    Args:
        true: True class of each read.
        predicted: Predicted class of each read.
        n_classes: Number of classes.

    Returns:
        n_classes x n_classes integer array (rows true, columns predicted).
    """
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(true, predicted):
        matrix[t, p] += 1
    return matrix


def evaluate(data, model, band=DEFAULT_BAND):
    """Run DTW on the test split. Returns {"dtw": {"accuracy": ..., "confusion": ...}}. For
    barcode datasets it is subsequence DTW of each barcode against the read.

    Args:
        data: Dataset dict.
        model: Dict mapping k-mer to (mean, stdv).
        band: DTW band width.

    Returns:
        Dict {'dtw': {'accuracy': ..., 'confusion': ...}} measured on the test split.
    """
    k, cfg = data["k"], data["config"]
    test = data["test_idx"]
    reads, truth = data["X"][test], data["y"][test]
    barcode_mode = bool(cfg.get("barcode_length"))
    if barcode_mode:
        templates = [barcode_template(s, model, k, cfg["read_bases"], cfg["length"])
                     for s in data["sequences"]]
        methods = [("dtw", "subsequence")]
    else:
        templates = [expected_template(s, model, k, cfg["length"], cfg["dwell_mean"])
                     for s in data["sequences"]]
        methods = [("dtw", "dtw")]
    results = {}
    for name, method in methods:
        predicted, _ = classify(reads, templates, method, band)
        results[name] = {"accuracy": float(np.mean(predicted == truth)),
                         "confusion": confusion_matrix(truth, predicted, len(templates))}
    return results


def main(argv=None):
    """Command-line entry point: run the DTW baseline on a dataset.

    Args:
        argv: Command-line arguments (None = use sys.argv).

    Returns:
        None. Prints DTW test accuracy and the confusion matrix.
    """
    p = argparse.ArgumentParser(description="DTW template-matching baseline.")
    p.add_argument("--data", required=True, help="dataset .csv from data_generator.py")
    p.add_argument("--model", required=True, help="the k-mer level table used to make it")
    p.add_argument("--band", type=int, default=DEFAULT_BAND, help="DTW band width in points")
    a = p.parse_args(argv)

    model, k = nd.load_model(a.model)
    data = load_dataset(a.data)
    if k != data["k"]:
        raise SystemExit(f"model has k={k} but the dataset was made with k={data['k']}")
    n_classes = len(data["sequences"])
    results = evaluate(data, model, a.band)
    print(f"test reads: {len(data['test_idx'])}, classes: {n_classes}, "
          f"chance: {1 / n_classes:.2f}")
    barcode_mode = bool(data["config"].get("barcode_length"))
    label = ("Subsequence DTW (barcode found anywhere in the read)" if barcode_mode
             else f"DTW template (band {a.band})")
    print(f"\n{label}: accuracy {results['dtw']['accuracy']:.3f}")
    print("confusion matrix (rows true, columns predicted):")
    print(results["dtw"]["confusion"])


if __name__ == "__main__":
    main()
