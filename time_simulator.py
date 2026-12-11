"""
time_simulator.py - turn expected k-mer levels into a synthetic nanopore-like trace.

Model:
  * every level contributes a number of samples (constant, or geometric dwell) drawn from
    Normal(mean, stdv)
  * between consecutive levels, a few "transition" samples are placed at random positions
    on the step between them (the amplifier cannot jump instantly), plus noise.

Input is the list of (mean, stdv) pairs returned by sequence_to_current.seq_to_levels().
"""
import numpy as np

TRANSITION = -1            # label given to samples that sit on a step between levels
DWELLS = ("constant", "geometric")
MAX_TRIES = 10_000          # safety cap for the resampling loop in draw_dwell_geometric


def draw_dwell_geometric(rng, mean, maximum=None):
    """Draw one dwell in whole samples from a geometric distribution (mean >= 1).

    This is the discrete form of a single rate-limiting step: at every sample the
    level ends with probability p = 1/mean, so P(n) = (1-p)**(n-1) * p for n >= 1.
    On a log y-axis its histogram is a straight line. maximum=None means no cap;
    otherwise values above it are redrawn.

    Args:
        rng: numpy random Generator.
        mean: Mean dwell in samples (>= 1).
        maximum: Largest allowed dwell; larger draws are redrawn (None = no cap).

    Returns:
        One dwell length as an int number of samples (>= 1).

    Raises:
        ValueError: if the cap is practically unreachable for this mean.
    """
    for _ in range(MAX_TRIES):
        n = int(rng.geometric(1.0 / mean))
        if maximum is None or n <= maximum:
            return n
    raise ValueError("dwell parameters make dwell_max practically unreachable")


def simulate_read(levels, n_per_level=20, n_transition=(0, 3), rng=None,
                  dwell="constant", dwell_mean=8.0, dwell_max=30):
    """Generate one synthetic read.

    Args:
        levels: list of (mean, stdv), one per k-mer, in sequence order.
        n_per_level: samples per level when dwell="constant".
        n_transition: samples placed on each step; an int, or a (min, max) range
            from which each step draws its own count (inclusive). They sit at random
            positions between the two level means.
        rng: None, an int seed, or a numpy Generator (use a seed for reproducibility).
        dwell: "constant" gives every level n_per_level samples; "geometric" draws each
            level's sample count from a geometric distribution (see draw_dwell_geometric).
        dwell_mean: mean samples per level for "geometric" (>= 1).
        dwell_max: maximum dwell in samples for "geometric"; None removes the cap.
        All dwell settings are placeholders until fit to real data.

    Returns:
        (signal, labels): float array of samples, and an int array giving each
        sample's level index, or TRANSITION (-1) for samples on a step.
    """
    if not levels:
        raise ValueError("levels must not be empty")
    if n_per_level < 1:
        raise ValueError("n_per_level must be at least 1")
    if dwell not in DWELLS:
        raise ValueError(f"dwell must be one of {DWELLS}")
    if dwell_mean <= 0:
        raise ValueError("dwell_mean must be positive")
    if dwell_max is not None and dwell_max < 1:
        raise ValueError("dwell_max must be at least 1 (or None for no cap)")
    if dwell == "geometric" and dwell_mean < 1:
        raise ValueError('dwell="geometric" needs dwell_mean >= 1')
    lo, hi = (n_transition, n_transition) if isinstance(n_transition, int) else n_transition
    if lo < 0 or hi < lo:
        raise ValueError("n_transition must satisfy 0 <= min <= max")
    rng = np.random.default_rng(rng)

    signal, labels = [], []
    for i, (mean, sd) in enumerate(levels):
        if dwell == "constant":
            n_samples = n_per_level
        else:
            n_samples = draw_dwell_geometric(rng, dwell_mean, dwell_max)
        signal.append(rng.normal(mean, sd, n_samples))
        labels.append(np.full(n_samples, i))
        if i == len(levels) - 1:
            break
        count = int(rng.integers(lo, hi + 1))
        if count == 0:
            continue
        next_mean, next_sd = levels[i + 1]
        frac = np.sort(rng.uniform(0, 1, count))
        step_sd = (sd + next_sd) / 2
        signal.append(mean + frac * (next_mean - mean) + rng.normal(0, step_sd, count))
        labels.append(np.full(count, TRANSITION))
    return np.concatenate(signal), np.concatenate(labels)
