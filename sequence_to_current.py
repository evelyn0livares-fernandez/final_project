#!/usr/bin/env python3
"""
sequence_to_current.py - simple DNA sequence -> expected nanopore current levels,
plus a basic scorer and hill-climbing designer. Pure Python, no dependencies.

Usage:
  python sequence_to_current.py MODEL.txt SEQUENCE            # show levels + score
  python sequence_to_current.py MODEL.txt --design 80         # design an 80-nt sequence
  python sequence_to_current.py --demo --design 60            # use a synthetic model (testing only)

MODEL.txt: whitespace/comma/tab separated table with a header row containing a
k-mer column and a mean-level column (and optionally a stdv column). Header
names are matched loosely: kmer/sequence, level_mean/mean/current, level_stdv/stdv/sd.
If there is no header, columns are assumed to be: kmer, mean, [stdv].
"""
import argparse
import itertools
import math
import random
import re
import sys

BASES = "ACGT"

def load_model(path, default_sd=0.25):
    """Return (model, k) where model[kmer] = (mean, stdv).
    If the file has no stdv column, default_sd (in the model's level units) is used
    for every k-mer; this is an assumed noise level, not a measured one.

    Args:
        path: Path to the k-mer table (.txt/.csv/.tsv with or without a header).
        default_sd: Noise sd used for every k-mer when the file has no stdv column.

    Returns:
        (model, k): model maps each k-mer string to (mean, stdv); k is the k-mer length.

    Raises:
        ValueError: if the file is empty or its columns cannot be identified.
    """
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append(re.split(r"[\s,]+", line))
    if not rows:
        raise ValueError("model file is empty")

    def is_kmer(s):
        return bool(re.fullmatch(r"[ACGTacgt]+", s))

    if is_kmer(rows[0][0]):                      # headerless
        ik, im, isd, data = 0, 1, (2 if len(rows[0]) > 2 else None), rows
        if isd is None:
            print(f"warning: no stdv column; assuming constant stdv={default_sd}", file=sys.stderr)
    else:
        hdr = [h.lower() for h in rows[0]]
        def find(names):
            for i, h in enumerate(hdr):
                if any(n in h for n in names):
                    return i
            return None
        ik = find(["kmer", "sequence", "seq"])
        im = find(["mean", "current", "level"])
        isd = find(["stdv", "std", "sd"])
        if ik is None or im is None:
            raise ValueError(f"could not find kmer/mean columns in header: {rows[0]}")
        data = rows[1:]

    model = {}
    for r in data:
        kmer = r[ik].upper().replace("U", "T")
        mean = float(r[im])
        sd = float(r[isd]) if isd is not None else default_sd
        model[kmer] = (mean, sd)
    k = len(next(iter(model)))
    missing = 4 ** k - len(model)
    if missing:
        print(f"warning: model has {len(model)} k-mers, expected {4 ** k}", file=sys.stderr)
    return model, k


def synthetic_model(k=9, seed=0):
    """Random stand-in model so the code can be tested. NOT real physics.

    Args:
        k: k-mer length.
        seed: Seed for the random generator.

    Returns:
        (model, k) in the same format as load_model.
    """
    rng = random.Random(seed)
    return {"".join(p): (rng.gauss(0, 1), rng.uniform(0.1, 0.3))
            for p in itertools.product(BASES, repeat=k)}, k


# ---------- the mapping ----------
def rescale_model(model):
    """Min-max rescale all level means to the range 0-1 (for display).
    Stdvs are divided by the same span so noise stays proportionally correct.
    Returns (new_model, lo, span) where original = new * span + lo.

    Args:
        model: Dict mapping k-mer to (mean, stdv).

    Returns:
        (new_model, lo, span): the rescaled model, the original minimum level and the
        original range.

    Raises:
        ValueError: if all levels are identical.
    """
    means = [mean for mean, _ in model.values()]
    lo, span = min(means), max(means) - min(means)
    if span == 0:
        raise ValueError("cannot rescale: all levels are identical")
    return ({kmer: ((mean - lo) / span, sd / span) for kmer, (mean, sd) in model.items()},
            lo, span)


def clean_sequence(text, k=9):
    """Normalize user text into a DNA string, or raise ValueError with a clear message.
    Ignores FASTA header lines (starting with '>') and whitespace; U is read as T.

    Args:
        text: Raw text typed or pasted by the user (may contain FASTA headers, spaces,
            newlines).
        k: Minimum number of bases required (the k-mer length).

    Returns:
        The cleaned, upper-case DNA string made of A, C, G and T.

    Raises:
        ValueError: for characters other than A/C/G/T/U, or a sequence shorter than k.
    """
    lines = [ln for ln in text.splitlines() if not ln.startswith(">")]
    cleaned = "".join("".join(lines).split()).upper().replace("U", "T")
    bad = sorted(set(cleaned) - set(BASES))
    if bad:
        raise ValueError(f"Invalid character(s): {', '.join(bad)}. Use only A, C, G, T.")
    if len(cleaned) < k:
        raise ValueError(f"Sequence needs at least {k} bases (got {len(cleaned)}).")
    return cleaned


DIRECTIONS = ("5'-3'", "3'-5'")


def gc_content(seq):
    """Fraction of G and C among the A/C/G/T(U) letters in seq (case and other characters
    ignored). Returns None when there are no such letters.

    Args:
        seq: DNA string; case and non-ACGTU characters are ignored.

    Returns:
        Fraction of G and C (0 to 1), or None if seq has no A/C/G/T/U letters.
    """
    bases = [c for c in seq.upper() if c in "ACGTU"]
    if not bases:
        return None
    return sum(c in "GC" for c in bases) / len(bases)


def substitute_base(seq, pos, base):
    """Return `seq` with the base at index `pos` replaced by `base` (A, C, G or T).

    Args:
        seq: DNA string.
        pos: 0-based index of the base to replace.
        base: Replacement base: A, C, G or T.

    Returns:
        A new string identical to seq except at index pos.

    Raises:
        ValueError: if base is not A/C/G/T or pos is outside the sequence.
    """
    base = str(base).upper()
    if base not in BASES or len(base) != 1:
        raise ValueError(f"base must be one of {', '.join(BASES)}")
    if not 0 <= pos < len(seq):
        raise ValueError(f"position {pos} is outside the sequence (length {len(seq)})")
    return seq[:pos] + base + seq[pos + 1:]


def orient_sequence(seq, direction=DIRECTIONS[0]):
    """Return `seq` in 5'->3' order, given the direction it was written in.

    A sequence typed 3'-5' is reversed (not complemented), because the k-mer model
    expects bases in 5'->3' order. Raises ValueError for an unknown direction.

    Args:
        seq: DNA string as typed by the user.
        direction: The direction seq is written in; one of DIRECTIONS (5'-3' or 3'-5').

    Returns:
        seq in 5'->3' order (unchanged for 5'-3', reversed for 3'-5').

    Raises:
        ValueError: if direction is not one of DIRECTIONS.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    return seq if direction == DIRECTIONS[0] else seq[::-1]


def seq_to_levels(seq, model, k, noise=None):
    """Sliding window: one (mean, stdv) per k-mer; len(seq)-k+1 levels.
    If noise is given it replaces every k-mer's stdv (use for models without stdv).

    Args:
        seq: DNA string, at least k bases long.
        model: Dict mapping k-mer to (mean, stdv).
        k: k-mer length.
        noise: Optional stdv that replaces every k-mer's stdv.

    Returns:
        List of (mean, stdv) tuples, one per k-mer window, in sequence order (len(seq) - k +
        1 of them).

    Raises:
        ValueError: if seq is shorter than k.
    """
    seq = seq.upper().replace("U", "T")
    if len(seq) < k:
        raise ValueError(f"sequence shorter than k={k}")
    levels = [model[seq[i:i + k]] for i in range(len(seq) - k + 1)]
    if noise is not None:
        levels = [(mean, noise) for mean, _ in levels]
    return levels


def score(seq, model, k, cap=3.0, weak_z=1.0, noise=None):
    """Judge how easily consecutive levels can be told apart.
    step z = |difference in means| / sqrt(sd1^2 + sd2^2)
    Returns dict: score (mean of capped z, higher is better),
    weak_frac (fraction of steps with z < weak_z), min_z, n_levels.

    Args:
        seq: DNA string.
        model: Dict mapping k-mer to (mean, stdv).
        k: k-mer length.
        cap: Largest z value counted when averaging (stops a few huge steps dominating).
        weak_z: Steps with z below this count as hard to distinguish.
        noise: Optional stdv that replaces every k-mer's stdv.

    Returns:
        Dict with score (higher is better), weak_frac, min_z and n_levels.
    """
    lv = seq_to_levels(seq, model, k, noise)
    zs = []
    for (m1, s1), (m2, s2) in zip(lv, lv[1:]):
        denom = math.sqrt(s1 * s1 + s2 * s2) or 1e-9
        zs.append(abs(m2 - m1) / denom)
    if not zs:
        return {"score": 0.0, "weak_frac": 1.0, "min_z": 0.0, "n_levels": len(lv)}
    return {
        "score": sum(min(z, cap) for z in zs) / len(zs),
        "weak_frac": sum(z < weak_z for z in zs) / len(zs),
        "min_z": min(zs),
        "n_levels": len(lv),
    }


def design(length, model, k, iters=20000, seed=None, fixed_prefix="", fixed_suffix=""):
    """Hill-climb with point mutations to maximize score()['score'].
    Optional fixed flanks (e.g. adapters) are kept constant.

    Args:
        length: Total number of bases wanted.
        model: Dict mapping k-mer to (mean, stdv).
        k: k-mer length.
        iters: Number of random point mutations to try.
        seed: Seed for reproducible designs (None = different each time).
        fixed_prefix: Bases always kept at the 5' end (for example an adapter).
        fixed_suffix: Bases always kept at the 3' end.

    Returns:
        The best DNA string found (fixed flanks included).

    Raises:
        ValueError: if length leaves no free bases between the fixed flanks.
    """
    rng = random.Random(seed)
    free = length - len(fixed_prefix) - len(fixed_suffix)
    if free <= 0:
        raise ValueError("length too short for the fixed flanks")
    body = [rng.choice(BASES) for _ in range(free)]
    build = lambda b: fixed_prefix + "".join(b) + fixed_suffix
    best = score(build(body), model, k)["score"]
    for _ in range(iters):
        i = rng.randrange(free)
        old = body[i]
        body[i] = rng.choice([b for b in BASES if b != old])
        s = score(build(body), model, k)["score"]
        if s >= best:
            best = s
        else:
            body[i] = old
    return build(body)


def main():
    """
    Returns:
        None. Reads command-line options, prints the levels and score (or a designed
        sequence).
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="k-mer model table")
    ap.add_argument("sequence", nargs="?", help="DNA sequence to evaluate")
    ap.add_argument("--noise", type=float, default=0.25,
                    help="assumed per-level stdv if the model file has none (default 0.25)")
    ap.add_argument("--demo", action="store_true", help="use a synthetic random model (testing only)")
    ap.add_argument("--design", type=int, metavar="LEN", help="design a sequence of this length")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--prefix", default="", help="fixed 5' flank")
    ap.add_argument("--suffix", default="", help="fixed 3' flank")
    a = ap.parse_intermixed_args()

    if a.demo:
        if a.model and not a.sequence:      # with --demo the lone positional is the sequence
            a.sequence, a.model = a.model, None
        model, k = synthetic_model()
        print("NOTE: using a synthetic model; levels are meaningless.", file=sys.stderr)
    elif a.model:
        model, k = load_model(a.model, a.noise)
    else:
        ap.error("provide a model file or --demo")

    seq = a.sequence
    if a.design:
        seq = design(a.design, model, k, a.iters, a.seed, a.prefix.upper(), a.suffix.upper())
        print(f"designed sequence:\n{seq}\n")
    if not seq:
        ap.error("provide a sequence or --design LEN")

    print("pos\tkmer\tmean\tstdv")
    for i, (m, s) in enumerate(seq_to_levels(seq, model, k)):
        print(f"{i}\t{seq[i:i + k].upper()}\t{m:.3f}\t{s:.3f}")
    print("\n" + "  ".join(f"{key}={val:.3f}" if isinstance(val, float) else f"{key}={val}"
                           for key, val in score(seq, model, k).items()))


if __name__ == "__main__":
    main()