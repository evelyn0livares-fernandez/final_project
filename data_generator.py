#!/usr/bin/env python3
"""
data_generator.py - build a labelled synthetic dataset of nanopore reads for the classifiers.

For every class (one DNA sequence per class) it simulates many reads:
  expected levels -> simulated read (dwell + noise) -> per-read z-score -> resample to a
  fixed length.
The class sequences are assumed to be exactly as designed (no sequence errors).
The result is saved as plain text: a .csv with one row per read (label, split, then the
resampled signal) and a .json with the class sequences and the settings used.

All noise and dwell settings are ASSUMPTIONS (there is no real data in this
project); the sweep options exist so results can be reported as a function of them.

Usage:
    python data_generator.py --model 9mer_levels_v1.txt --out data/plain.csv
    python data_generator.py --model 9mer_levels_v1.txt --sequences my_seqs.txt --reads 200
    python data_generator.py --model 9mer_levels_v1.txt --dwell-mean 5 --noise 0.4 --out data/hard.csv

--barcode-length B puts each class's B-base barcode at a random position between fresh random
flanks in every read (--read-bases total), so a classifier must find the barcode first.

--similar N builds the hard version: all classes are variants of one sequence, N single-base
changes each, so the classifier must resolve very small differences.

--sequences takes a text or FASTA file (one sequence per line, or FASTA records). Without
it, --n-classes random sequences of the same length (--seq-length) are used; equal lengths
stop read length from giving the answer away.
"""
import argparse
import csv
import json
import os
import zlib
from dataclasses import asdict, dataclass

import numpy as np

import sequence_to_current as nd
from preprocessing import normalize_read
from time_simulator import DWELLS, simulate_read


@dataclass
class DatasetConfig:
    """Every possible adjustable parameter in the data generator."""
    reads_per_class: int = 200
    length: int = 256                # every read is resampled to this many points
    noise: float = 0.25              # median noise sd of a level, in model units
    noise_kmer_spread: float = 0.3   # how much the sd differs between k-mers
    noise_read_spread: float = 0.2   # how much the noise differs between reads
    dwell: str = "geometric"         # constant (baseline) or geometric
    dwell_mean: float = 10.0         # mean samples points per level
    dwell_max: int = 60
    n_transition: tuple = (0, 3)     # samples placed on each step between levels
    barcode_length: int = 0          # 0 = every read is its class sequence; > 0 = barcode mode:
    read_bases: int = 60             # each read is random flank + barcode + random flank,
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 0

    def validate(self):
        """Raise ValueError for settings that cannot work.

        Returns:
            None.

        Raises:
            ValueError: for settings that cannot work (e.g. too few reads, a read
                shorter than its barcode).
        """
        if self.reads_per_class < 4:
            raise ValueError("reads_per_class must be at least 4")
        if self.length < 8:
            raise ValueError("length must be at least 8")
        if self.dwell not in DWELLS:
            raise ValueError(f"dwell must be one of {DWELLS}")
        if self.barcode_length < 0:
            raise ValueError("barcode_length must not be negative")
        if self.barcode_length and self.read_bases < self.barcode_length:
            raise ValueError("read_bases must be at least as long as the barcode")
        if self.noise <= 0:
            raise ValueError("noise must be positive")
        if self.noise_kmer_spread < 0 or self.noise_read_spread < 0:
            raise ValueError("noise spreads must not be negative")
        if not (0 < self.val_fraction and 0 < self.test_fraction
                and self.val_fraction + self.test_fraction < 1):
            raise ValueError("val_fraction and test_fraction must be positive and sum to < 1")


def random_sequences(n, length, rng=None, min_differences=3):
    """n distinct random DNA sequences of equal length, each differing from every other in
    at least `min_differences` positions.

    Args:
        n: number of sequences.
        length: Bases per sequence.
        rng: numpy random Generator
        min_differences: Minimum number of differing positions between any two sequences.

    Returns:
        List of n distinct DNA strings of equal length.
    """
    rng = np.random.default_rng(rng)
    if n < 1 or length < 1:
        raise ValueError("n and length must be positive")
    seqs = []
    for _ in range(10_000):
        if len(seqs) == n:
            break
        cand = "".join(rng.choice(list(nd.BASES), length))
        if all(sum(a != b for a, b in zip(cand, s)) >= min_differences for s in seqs):
            seqs.append(cand)
    if len(seqs) < n:
        raise ValueError("could not find enough sufficiently different sequences")
    return seqs


def similar_sequences(n, length, n_changes, k, rng=None):
    """n distinct sequences that are all variants of one random base sequence: each has
    `n_changes` single-base substitutions at random positions. Two classes therefore differ
    in at most 2*n_changes positions e.g. with n_changes=1, a pair differs by one or two bases.

    Args:
        n: number of user-requested sequences
        length: Bases per sequence
        n_changes: Single-base substitutions in each variant
        k: k-mer length (keeps changes away from the ends)
        rng: numpy random Generator

    Returns:
        List of n distinct variants of one random base sequence.
    """
    rng = np.random.default_rng(rng)
    if n < 2 or n_changes < 1:
        raise ValueError("need at least 2 sequences and 1 change")
    if length < 2 * k - 1 or n_changes > length - 2 * (k - 1):
        raise ValueError("sequence too short for that many changes away from the ends")
    base = [str(b) for b in rng.choice(list(nd.BASES), length)]
    variants = []
    for _ in range(10_000):
        if len(variants) == n:
            break
        seq = list(base)
        for pos in rng.choice(np.arange(k - 1, length - k + 1), n_changes, replace=False):
            seq[pos] = str(rng.choice([b for b in nd.BASES if b != base[pos]]))
        seq = "".join(seq)
        if seq not in variants:
            variants.append(seq)
    if len(variants) < n:
        raise ValueError("could not make that many different variants")
    return variants


def hamming(a, b):
    """Used to check how different two sequences are by
    calculating the number of positions where two equal-length sequences differ.

    Args:
        a: First DNA string
        b: Second DNA string, same length as a

    Returns:
        Number of positions where a and b differ
    """
    return sum(x != y for x, y in zip(a, b))


def read_sequences(path, k):
    """Read sequences from a data file (text or FASTA file supported). File is
    cleaned and checked with sequence_to_current.clean_sequence.

    Args:
        path: Text (or FASTA file) with one sequence per line or per record.
        k: k-mer length for the length check.

    Returns:
        List of cleaned DNA strings.
    """
    with open(path) as handle:
        lines = [line.strip() for line in handle if line.strip()]
    if any(line.startswith(">") for line in lines):          # FASTA: join lines per record
        seqs, current = [], None
        for line in lines:
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                current = []
            elif current is not None:
                current.append(line)
        if current:
            seqs.append("".join(current))
    else:                                                    # plain list: one per line
        seqs = lines
    cleaned = [nd.clean_sequence(s, k) for s in seqs]
    if len(cleaned) < 2:
        raise ValueError("need at least two sequences to classify")
    return cleaned


def resample(signal, length):
    """Linearly interpolate a read onto `length` evenly spaced points.

    Args:
        signal: 1D array of samples of any length.
        length: Number of output points.

    Returns:
        Array of `length` values, linearly interpolated at evenly spaced positions.
    """
    x = np.asarray(signal, dtype=float)
    if x.size < 2:
        raise ValueError("signal needs at least two samples")
    return np.interp(np.linspace(0, x.size - 1, length), np.arange(x.size), x)


def kmer_noise_sd(kmer, cfg, sd_table):
    """Noise sd of one k-mer: cfg.noise times a log-normal factor that is fixed for that
    k-mer (the same k-mer always gets the same sd for a given seed), as in real pore models
    where every k-mer has its own spread. Cached in sd_table.

    Args:
        kmer: The k-mer string.
        cfg: DatasetConfig (noise and noise_kmer_spread).
        sd_table: Dict used as a cache so a k-mer keeps the same sd for the whole dataset.

    Returns:
        The noise sd for that k-mer.
    """
    if kmer not in sd_table:
        z = np.random.default_rng([cfg.seed, zlib.crc32(kmer.encode())]).normal()
        sd_table[kmer] = cfg.noise * float(np.exp(cfg.noise_kmer_spread * z))
    return sd_table[kmer]


def noisy_levels(seq, model, k, cfg, rng, sd_table):
    """Expected levels of `seq` with a varying noise sd: each k-mer has its own sd
    (kmer_noise_sd), and the whole read's noise is scaled by one random factor, so some
    reads are noisier than others.

    Args:
        seq: DNA string.
        model: Dict mapping k-mer to (mean, stdv).
        k: k-mer length.
        cfg: DatasetConfig.
        rng: numpy random Generator.
        sd_table: Cache of per-k-mer sds.

    Returns:
        List of (mean, sd) per level, with the read-level noise factor applied.
    """
    read_scale = float(np.exp(cfg.noise_read_spread * rng.normal()))
    means = nd.seq_to_levels(seq, model, k)
    return [(mean, read_scale * kmer_noise_sd(seq[i:i + k], cfg, sd_table))
            for i, (mean, _model_sd) in enumerate(means)]


def generate_read(seq, model, k, cfg, rng, sd_table=None):
    """Simulate one read of `seq`. Returns (fixed-length array, raw length before resampling).

    Args:
        seq: DNA string to simulate.
        model: Dict mapping k-mer to (mean, stdv).
        k: k-mer length.
        cfg: DatasetConfig.
        rng: numpy random Generator.
        sd_table: Optional cache of per-k-mer sds.

    Returns:
        (trace, raw_length): the z-scored trace resampled to cfg.length points, and the
        sample count before resampling.
    """
    sd_table = {} if sd_table is None else sd_table
    levels = noisy_levels(seq.upper(), model, k, cfg, rng, sd_table)
    signal, _labels = simulate_read(
        levels, n_transition=tuple(cfg.n_transition), rng=rng, dwell=cfg.dwell,
        dwell_mean=cfg.dwell_mean, dwell_max=cfg.dwell_max)
    raw_length = len(signal)
    signal = normalize_read(signal)
    return resample(signal, cfg.length), raw_length


def compose_read_sequence(barcode, total, rng):
    """Random flank + barcode + random flank, `total` bases long, with the barcode at a
    uniformly random position (so no flanks at all if `total` equals the barcode length).
    Returns (sequence, start index of the barcode).

    Args:
        barcode: The barcode DNA string.
        total: Total bases in the read.
        rng: numpy random Generator.

    Returns:
        (sequence, start): the full read sequence and the barcode's start index.
    """
    if total < len(barcode):
        raise ValueError("total must be at least as long as the barcode")
    start = int(rng.integers(0, total - len(barcode) + 1))

    def flank(n):
        return "".join(str(b) for b in rng.choice(list(nd.BASES), n))
    return flank(start) + barcode + flank(total - len(barcode) - start), start


def split_indices(labels, val_fraction, test_fraction, rng):
    """Stratified split: every class contributes the same fractions. Returns (train, val, test)
    index arrays.

    Args:
        labels: Array of class labels
        val_fraction: Fraction of each class for validation
        test_fraction: Fraction of each class for testing
        rng: numpy random Generator

    Returns:
        (train, val, test): shuffled index arrays.
    """
    rng = np.random.default_rng(rng)
    train, val, test = [], [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_val = max(1, int(round(len(idx) * val_fraction)))
        n_test = max(1, int(round(len(idx) * test_fraction)))
        val.extend(idx[:n_val])
        test.extend(idx[n_val:n_val + n_test])
        train.extend(idx[n_val + n_test:])
    return tuple(rng.permutation(np.array(part, dtype=int)) for part in (train, val, test))


def build_dataset(sequences, model, k, cfg):
    """Simulate cfg.reads_per_class reads for every sequence (or, in barcode mode, for every
    barcode inside random flanks). Returns a dict with X (n, length) float32, y (n,) int,
    raw_length (n,) int, start (n,) int (barcode position in bases, -1 if not barcode
    mode), split index arrays and the sequences/config used.

    Args:
        sequences: Class sequences (plain mode) or barcodes (barcode mode)
        model: Dict mapping k-mer to (mean, stdv)
        k: k-mer length
        cfg: DatasetConfig

    Returns:
        Dict with X, y, raw_length, start, the three split index arrays, the sequences and
        the config.
    """
    cfg.validate()
    if len(sequences) < 2:
        raise ValueError("need at least two sequences")
    if len(set(sequences)) != len(sequences):
        raise ValueError("sequences must all be different")
    if cfg.barcode_length:
        if {len(s) for s in sequences} != {cfg.barcode_length}:
            raise ValueError("in barcode mode every sequence must be barcode_length long")
        if cfg.read_bases < k:
            raise ValueError("read_bases must be at least k")
    rng = np.random.default_rng(cfg.seed)
    xs, ys, raw, starts = [], [], [], []
    sd_table = {}                                 # per-k-mer noise sds, shared by all reads
    for label, seq in enumerate(sequences):
        for _ in range(cfg.reads_per_class):
            if cfg.barcode_length:
                read_seq, start = compose_read_sequence(seq, cfg.read_bases, rng)
            else:
                read_seq, start = seq, -1
            x, n = generate_read(read_seq, model, k, cfg, rng, sd_table)
            xs.append(x)
            ys.append(label)
            raw.append(n)
            starts.append(start)
    y = np.array(ys, dtype=int)
    train, val, test = split_indices(y, cfg.val_fraction, cfg.test_fraction, rng)
    return {"X": np.array(xs, dtype=np.float32), "y": y, "raw_length": np.array(raw, dtype=int),
            "start": np.array(starts, dtype=int),
            "train_idx": train, "val_idx": val, "test_idx": test,
            "sequences": list(sequences), "config": asdict(cfg), "k": k}


def length_baseline_accuracy(data):
    """How well does the raw read length alone predict the class? Nearest class median,
    fitted on the training split and scored on the test split. Near chance (1/classes) means
    length is not a shortcut; much higher means the CNNs could cheat on length.

    Args:
        data: Dataset dict from build_dataset or load_dataset

    Returns:
        Test accuracy (0 to 1) of guessing the class from the raw read length alone
    """
    y, length = data["y"], data["raw_length"]
    train, test = data["train_idx"], data["test_idx"]
    classes = np.unique(y)
    medians = np.array([np.median(length[train][y[train] == c]) for c in classes])
    guess = classes[np.argmin(np.abs(length[test][:, None] - medians[None, :]), axis=1)]
    return float(np.mean(guess == y[test]))


SPLITS = (("train", "train_idx"), ("val", "val_idx"), ("test", "test_idx"))
FORMAT = "nanopore-dataset-csv-1"
META_COLUMNS = ("read", "label", "split", "order", "raw_length", "start")


def dataset_paths(path):
    """The two text files a dataset is stored in: (reads .csv, info .json). `path` may be
    given with a .csv or .json ending, or with no ending at all.

    Args:
        path: Dataset name with a .csv or .json ending, or none

    Returns:
        (csv_path, json_path)
    """
    base, ext = os.path.splitext(str(path))
    if ext.lower() not in ("", ".csv", ".json"):
        raise ValueError(f"datasets are saved as .csv and .json files, not {ext}")
    return base + ".csv", base + ".json"


def save_dataset(path, data):
    """Write the dataset as two text files, creating the folder if needed.

    <name>.csv   one row per read: read number, class label, split (train/val/test), order
                 (the read's position inside its split, which keeps the shuffled order),
                 raw read length, barcode start (-1 if none), then the resampled signal.
    <name>.json  the class sequences, k and the settings used to simulate the reads.
    Signal values are written with 9 significant digits, enough to read float32 back exactly.

    Args:
        path: Where to save (.csv ending or none)
        data: Dataset dict from build_dataset

    Returns:
        None. Writes the .csv and .json files
    """
    csv_path, json_path = dataset_paths(path)
    folder = os.path.dirname(csv_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    n = len(data["y"])
    split_of, order_of = [""] * n, [0] * n
    for name, key in SPLITS:
        for position, read in enumerate(data[key]):
            split_of[int(read)], order_of[int(read)] = name, position
    start = data.get("start", np.full(n, -1))
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(META_COLUMNS) + [f"x{i}" for i in range(data["X"].shape[1])])
        for i in range(n):
            writer.writerow([i, int(data["y"][i]), split_of[i], order_of[i],
                             int(data["raw_length"][i]), int(start[i])]
                            + [f"{v:.9g}" for v in data["X"][i]])
    with open(json_path, "w") as fh:
        json.dump({"format": FORMAT, "k": data["k"], "sequences": data["sequences"],
                   "config": data["config"]}, fh, indent=2)
        fh.write("\n")


def load_dataset(path):
    """Read a dataset saved by save_dataset back into the same dict.

    Args:
        path: Path to a saved dataset (.csv/.json)

    Returns:
        The dataset dict, as returned by build_dataset
    """
    csv_path, json_path = dataset_paths(path)
    rows = []
    with open(csv_path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if tuple(header[:len(META_COLUMNS)]) != META_COLUMNS:
            raise ValueError(f"{csv_path} is not a dataset file written by data_generator.py")
        rows = list(reader)
    meta = np.array([r[:len(META_COLUMNS)] for r in rows], dtype=object)
    data = {"X": np.array([r[len(META_COLUMNS):] for r in rows], dtype=np.float32),
            "y": meta[:, 1].astype(int), "raw_length": meta[:, 4].astype(int),
            "start": meta[:, 5].astype(int)}
    order = meta[:, 3].astype(int)
    for name, key in SPLITS:
        members = np.flatnonzero(meta[:, 2] == name)
        data[key] = members[np.argsort(order[members], kind="stable")]
    with open(json_path) as fh:
        info = json.load(fh)
    data.update({"sequences": info["sequences"], "config": info["config"], "k": info["k"]})
    return data


def summarize(data):
    """A short text report: sizes, splits and the length-shortcut check.

    Args:
        data: Dataset dict

    Returns:
        A multi-line text report of sizes, splits and the length-shortcut check
    """
    n_classes = len(data["sequences"])
    cfg = data["config"]
    lines = [f"{len(data['y'])} reads, {n_classes} classes, "
             f"{data['X'].shape[1]} points each (k={data['k']})"]
    if cfg.get("barcode_length"):
        lines.append(f"barcode mode: {cfg['barcode_length']}-base barcode at a random position "
                     f"in a {cfg['read_bases']}-base read "
                     f"(start {data['start'].min()} to {data['start'].max()})")
    lines += [
             f"split: train {len(data['train_idx'])}, val {len(data['val_idx'])}, "
             f"test {len(data['test_idx'])}",
             f"raw read length: mean {data['raw_length'].mean():.0f}, "
             f"min {data['raw_length'].min()}, max {data['raw_length'].max()}",
             f"length-only classifier accuracy: {length_baseline_accuracy(data):.2f} "
             f"(chance {1 / n_classes:.2f})"]
    return "\n".join(lines)


def main(argv=None):
    """Command-line entry point: build a synthetic dataset and save it

    Args:
        argv: Command-line arguments (None = use sys.argv)

    Returns:
        None. Builds and saves a dataset
    """
    p = argparse.ArgumentParser(description="Build a synthetic nanopore dataset.")
    p.add_argument("--model", required=True, help="k-mer level table (txt/tsv/csv)")
    p.add_argument("--sequences", help="text or FASTA file with one sequence per class")
    p.add_argument("--n-classes", type=int, default=5)
    p.add_argument("--seq-length", type=int, default=60)
    p.add_argument("--similar", type=int, metavar="N", default=0,
                   help="make every class a variant of one base sequence with N single-base "
                        "changes (e.g. 1), instead of unrelated random sequences")
    p.add_argument("--barcode-length", type=int, default=0,
                   help="barcode mode: classes are barcodes of this many bases hidden at a random "
                        "position between random flanks (0 = off)")
    p.add_argument("--read-bases", type=int, default=60,
                   help="barcode mode: total bases per read (barcode plus flanks)")
    p.add_argument("--out", default="dataset.csv",
                   help="where to save the dataset (a .csv of reads and a .json of settings)")
    d = DatasetConfig()
    p.add_argument("--reads", type=int, default=d.reads_per_class, help="reads per class")
    p.add_argument("--length", type=int, default=d.length)
    p.add_argument("--noise", type=float, default=d.noise, help="median noise sd of a level")
    p.add_argument("--noise-kmer-spread", type=float, default=d.noise_kmer_spread,
                   help="log-sd of the noise between k-mers (0 = same for all)")
    p.add_argument("--noise-read-spread", type=float, default=d.noise_read_spread,
                   help="log-sd of the noise between reads (0 = same for all)")
    p.add_argument("--dwell", choices=DWELLS, default=d.dwell)
    p.add_argument("--dwell-mean", type=float, default=d.dwell_mean)
    p.add_argument("--seed", type=int, default=d.seed)
    a = p.parse_args(argv)

    model, k = nd.load_model(a.model)
    cfg = DatasetConfig(
        reads_per_class=a.reads, length=a.length, noise=a.noise,
        noise_kmer_spread=a.noise_kmer_spread, noise_read_spread=a.noise_read_spread,
        dwell=a.dwell,
        dwell_mean=a.dwell_mean,
        barcode_length=a.barcode_length, read_bases=a.read_bases, seed=a.seed)
    if a.sequences:
        sequences = read_sequences(a.sequences, k)
    else:
        length = a.barcode_length or a.seq_length         # barcode mode: the class is the barcode
        if a.similar:
            sequences = similar_sequences(a.n_classes, length, a.similar, k, rng=a.seed)
        else:
            sequences = random_sequences(a.n_classes, length, rng=a.seed)
    data = build_dataset(sequences, model, k, cfg)
    save_dataset(a.out, data)
    csv_path, json_path = dataset_paths(a.out)
    print(summarize(data))
    for i, s in enumerate(sequences):
        print(f"  class {i}: {s}")
    gaps = [hamming(x, y) for i, x in enumerate(sequences) for y in sequences[i + 1:]
            if len(x) == len(y)]
    if gaps:
        print(f"bases differing between classes: min {min(gaps)}, max {max(gaps)}")
    print(f"saved {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
