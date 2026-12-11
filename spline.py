"""
spline.py - the smooth signal behind the sampled k-mer levels, and the voltage-dependent
shift of where that signal is sampled.

Idea: if the DNA were pulled through the pore very slowly, the current would trace a
smooth curve. The device only samples that curve at discrete points, one per k-mer.
At the baseline voltage the samples sit exactly on the k-mer levels. Changing the
voltage makes the strand more or less stretchy, which slides every sample point along
the curve. A shift of +1 moves each sample one nucleotide to the right (so it reads the
next k-mer's level) and -1 one nucleotide to the left.

The curve is a PCHIP interpolant (a monotone piecewise cubic) through the level means.
Unlike an ordinary cubic spline it cannot invent currents more extreme than the measured
level.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

MAX_SHIFT = 1.0        # slider range is -MAX_SHIFT .. +MAX_SHIFT nucleotides
SHIFT_STEP = 0.1       # one decimal place
_TOLERANCE = 1e-9      # slack when testing whether a position is inside the curve


def snap_shift(value, max_shift=MAX_SHIFT):
    """Round a slider value to the nearest tenth and keep it within +/- max_shift.

    Args:
        value: Raw slider value.
        max_shift: Largest allowed shift in nucleotides.

    Returns:
        The value rounded to 0.1 and clipped to [-max_shift, max_shift].
    """
    rounded = round(float(value), 1)
    return max(-max_shift, min(max_shift, rounded)) + 0.0


def format_shift(shift):
    """Text for the slider readout: '0.0', '+0.4', '-1.0'.

    Args:
        shift: Shift in nucleotides.

    Returns:
        Text such as '0.0', '+0.4' or '-1.0'.
    """
    return "0.0" if shift == 0 else f"{shift:+.1f}"


def build_spline(means):
    """Return a callable curve f(x) through the level means, where x is the k-mer
    index (0 for the first k-mer). Needs at least two levels.

    Args:
        means: Sequence of level means, one per k-mer

    Returns:
        A callable f(x) giving the smooth curve through the levels (x = k-mer index)

    Raises:
        ValueError: if fewer than two levels are given
    """
    y = np.asarray(means, dtype=float)
    if len(y) < 2:
        raise ValueError("a spline needs at least 2 levels")
    return PchipInterpolator(np.arange(len(y)), y)


def sample_shifted(means, shift=0.0):
    """Sample the curve at every k-mer position moved by `shift` nucleotides.

    Returns (indices, values): the k-mer slots whose shifted position still lies
    inside the sequence, and the curve's value there. Slots shifted past either end
    have no curve to read, so they are left out (for any non-zero shift in
    (-1, 1] that is one slot, at the end the samples move toward).
    With shift=0 the values equal `means` exactly.

    Args:
        means: Level means, one per k-mer
        shift: Sampling shift in nucleotides (0 = exact levels)

    Returns:
        (indices, values): the k-mer slots still inside the sequence and the curve values
        there

    Raises:
        ValueError: if means is empty
    """
    y = np.asarray(means, dtype=float)
    if len(y) == 0:
        raise ValueError("means must not be empty")
    slots = np.arange(len(y))
    positions = slots + shift
    inside = (positions >= -_TOLERANCE) & (positions <= len(y) - 1 + _TOLERANCE)
    slots, positions = slots[inside], np.clip(positions[inside], 0, len(y) - 1)
    if len(y) == 1:                       # nothing to interpolate: the single level
        return slots, y[slots]
    return slots, build_spline(y)(positions)


def level_at(x, shift, slots):
    """Which k-mer level a click at plot position `x` landed on, or None.

    The plateau of slot s covers x from s + shift to s + 1 + shift (the plateaus travel
    with the sampling shift), and `slots` are the slots that are drawn.

    Args:
        x: Click position on the plot's x-axis
        shift: Current sampling shift
        slots: Slots that are currently drawn

    Returns:
        The k-mer slot number under x, or None if the click missed every drawn plateau
    """
    slot = int(np.floor(x - shift))
    return slot if slot in set(int(s) for s in slots) else None


def curve_points(means, per_level=20):
    """Dense (x, y) points along the whole curve (used to plot it). x is the k-mer index.

    Args:
        means: Level means, one per k-mer
        per_level: Points to draw per level

    Returns:
        (x, y) arrays of dense points along the whole curve
    """
    y = np.asarray(means, dtype=float)
    x = np.linspace(0, len(y) - 1, max(2, per_level * len(y)))
    return x, build_spline(y)(x)
