"""plotting.py - draw expected nanopore traces with matplotlib"""
import os

import numpy as np

import sequence_to_current as nd
import spline

DEFAULT_YLABEL = "expected level (normalized units)"
MAX_LABELLED_KMERS = 30   # only label the x axis with k-mers for sequences with <30 bases
TITLE_SIZE, LABEL_SIZE, TICK_SIZE, KMER_SIZE = 18, 16, 14, 13   # font sizes
LINEWIDTH = 3.5
SPLINE_LINEWIDTH = 2.0
DOT_SIZE = 70            # marker area
GHOST_ALPHA = 0.4        # faded alternative traces overlayed on original trace
CHOSEN_ALPHA = 0.7       # the one alternative picked for comparison, drawn over the original
BASE_COLORS = {"A": "#81c784", "C": "#4fc3f7", "G": "#ff8a65", "T": "#f06292"}
THEMES = {
    "light": {"bg": "white", "fg": "black", "line": "#1f77b4", "grid": "#e0e0e0",
              "spline": "#9467bd", "dot": "#d62728"},
    "dark": {"bg": "#2b2b2b", "fg": "#ededed", "line": "#FFFACD", "grid": "#4a4a4a",
             "spline": "#B39DDB", "dot": "#ffffff"},
}


def plot_trace(ax, seq, model, k, noise=None, ylabel=DEFAULT_YLABEL,
               theme="light", title_note="", shift=0.0, scale=1.0, selected=None,
               choice=None):
    """Draw the expected trace for `seq` on a matplotlib Axes and return score stats.

    The goal is to plot:
      * the smooth spline through the k-mer levels (the trace we would see if the
        DNA moved through the pore very slowly)
      * a staircase of the sampled levels
      * a dot at the middle of each level
    `phase shift` (nucleotides, -1 to +1) slides every sample (dot and level together)
    along the spline: 0 is the baseline voltage, where each dot sits on its own k-mer
    level, and the k-mer labels under the axis mark those baseline positions. Samples
    shifted past the end of the sequence have no spline to read and are left out.
    `scale` is used by the GUI to keep the plot text in proportion to the window
    `noise` (a stdv) affects only the returned score stats.
    `theme` is "light" or "dark"
    `title_note` is added to the title in parentheses.
    `selected` is the k-mer index of a clicked level, or None. That level is shaded, and
    the three traces you would get by changing its first base to each of the other bases
    are laid over the original, faded, in one color per base (BASE_COLORS). If `choice`
    is one of those bases, only its trace is drawn, laid over the original so the two can be compared
    (the original is always drawn at full strength and is never changed).

    Args:
        ax: matplotlib Axes to draw on
        seq: DNA sequence
        model: Dict mapping k-mer to (mean, stdv)
        k: k-mer length
        noise: Optional stdv replacing each k-mer's stdv
        ylabel: Y-axis label
        theme: 'light' or 'dark'
        title_note: Extra text for the title
        shift: Sampling shift in nucleotides
        scale: Font-size multiplier
        selected: Level numbers to highlight
        choice: Optional overlay choice

    Returns:
        The score dict from sequence_to_current.score
    """
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {tuple(THEMES)}")
    colors = THEMES[theme]
    levels = nd.seq_to_levels(seq, model, k, noise)
    means = [mean for mean, _ in levels]
    n = len(means)
    if n < 2:
        shift = 0.0                          # a single level has no spline to slide along
    slots, sampled = spline.sample_shifted(means, shift)

    ax.clear()
    ax.figure.set_facecolor(colors["bg"])
    ax.figure.set_edgecolor(colors["bg"])        # no light hairline around dark exports
    ax.set_facecolor(colors["bg"])
    if n >= 2:
        x, y = spline.curve_points(means)
        ax.plot(x + 0.5, y, color=colors["spline"], linewidth=SPLINE_LINEWIDTH * scale,
                label="spline (slow translocation)", zorder=1)
    if len(slots):
        edges = np.arange(int(slots[0]), int(slots[-1]) + 2) + shift   # plateaus travel with their dots
        ax.stairs(sampled, edges, baseline=None, color=colors["line"],
                  linewidth=LINEWIDTH * scale, label="sampled levels", zorder=2)
        ax.scatter(slots + 0.5 + shift, sampled, s=DOT_SIZE * scale ** 2, color=colors["dot"],
                   edgecolor=colors["bg"], linewidth=1.5 * scale, label="sample points", zorder=3)
    if selected is not None and 0 <= selected < n:
        ax.axvspan(selected + shift, selected + 1 + shift, color=colors["line"], alpha=0.22,
                   linewidth=0, zorder=0)
        for base in nd.BASES:
            if base != seq[selected] and choice in (None, base):
                alt = nd.substitute_base(seq, selected, base)
                _draw_ghost(ax, slots, sampled, alt, model, k, noise, shift, BASE_COLORS[base],
                            colors["bg"], scale, alpha=GHOST_ALPHA if choice is None else CHOSEN_ALPHA)
    ax.set_xlim(0, n)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(colors["fg"])
    ax.grid(axis="y", color=colors["grid"])
    ax.set_axisbelow(True)
    ax.tick_params(colors=colors["fg"], labelsize=TICK_SIZE * scale)
    ax.set_xlabel("k-mer position", fontsize=LABEL_SIZE * scale, color=colors["fg"])
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE * scale, color=colors["fg"])
    notes = [title_note] if title_note else []
    if shift != 0:
        notes.append(f"sampling shift {spline.format_shift(shift)} nt")
    title = f"Expected trace: {n} levels from {len(seq)} bases"
    if notes:
        title += f" ({'; '.join(notes)})"
    legend_font = TICK_SIZE * scale * 0.9
    ax.set_title(title, fontsize=TITLE_SIZE * scale, color=colors["fg"],
                 pad=(2.6 * legend_font) if n >= 2 else 6.0)   # leave room for the legend row
    if n <= MAX_LABELLED_KMERS:
        ax.set_xticks([i + 0.5 for i in range(n)])
        ax.set_xticklabels([seq[i:i + k] for i in range(n)],
                           rotation=45, ha="right", rotation_mode="anchor",
                           fontsize=KMER_SIZE * scale, color=colors["fg"])
    if n >= 2:                                   # one row of labels between title and plot
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
                  fontsize=legend_font, labelcolor=colors["fg"])
    return nd.score(seq, model, k, noise=noise)


def _draw_ghost(ax, slots, sampled, other_seq, model, k, noise, shift, color, background, scale,
                alpha=GHOST_ALPHA):
    """Draw, over the original, the staircase of `other_seq` where its sampled levels
    differ from the main trace's `sampled` values."""
    means = [mean for mean, _ in nd.seq_to_levels(other_seq, model, k, noise)]
    other_slots, other = spline.sample_shifted(means, shift if len(means) >= 2 else 0.0)
    if len(other_slots) != len(slots):
        return
    changed = np.where(np.abs(other - sampled) > 1e-9)[0]
    if not len(changed):
        return
    for run in np.split(changed, np.where(np.diff(changed) > 1)[0] + 1):
        lo, hi = max(0, run[0] - 1), min(len(slots) - 1, run[-1] + 1)   # one unchanged level each
        first, last = int(slots[lo]), int(slots[hi])                     # side, so the line joins
        ax.stairs(other[lo:hi + 1], np.arange(first, last + 2) + shift, baseline=None,
                  color=color, alpha=alpha, linewidth=LINEWIDTH * scale, zorder=3.5)
        ax.scatter(slots[run] + 0.5 + shift, other[run], s=DOT_SIZE * scale ** 2, color=color,
                   alpha=alpha, edgecolor=background, linewidth=1.5 * scale, zorder=3.6)


def draw_placeholder(ax, message, theme="light", scale=1.0):
    """Clear `ax` and show a centered message on the themed background, with no axes
    furniture. Used before anything has been plotted, so the panel is never blank white.

    Args:
        ax: Axes to clear
        message: Text to show
        theme: 'light' or 'dark'
        scale: Font-size multiplier

    Returns:
        None.
    """
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {tuple(THEMES)}")
    colors = THEMES[theme]
    ax.clear()
    ax.figure.set_facecolor(colors["bg"])
    ax.figure.set_edgecolor(colors["bg"])
    ax.set_facecolor(colors["bg"])
    ax.set_axis_off()
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center",
            fontsize=LABEL_SIZE * scale, color=colors["fg"])


def plot_synthetic(ax, signal, labels, levels, ylabel=DEFAULT_YLABEL, connect=True):
    """Scatter a simulated read: level samples, transition samples, and the true levels.

    `labels` holds each sample's level index, or -1 for a transition sample
    (see time_simulator.simulate_read). connect=True draws a thin line through the
    samples in time order.

    Args:
        ax: Axes to draw on
        signal: Simulated samples
        labels: Level index per sample (-1 = transition)
        levels: Expected (mean, stdv) per level
        ylabel: Y-axis label
        connect: Draw a thin line through the samples

    Returns:
        None.
    """
    x = np.arange(len(signal))
    on_step = labels == -1
    ax.clear()
    if connect:                       # thin line through the samples, in time order
        ax.plot(x, signal, color="0.55", linewidth=0.8, zorder=1)
    ax.scatter(x[~on_step], signal[~on_step], s=10, alpha=0.7, label="level samples", zorder=2)
    ax.scatter(x[on_step], signal[on_step], s=16, color="C1", label="transition samples", zorder=2)
    for i, (mean, _) in enumerate(levels):
        idx = np.where(labels == i)[0]
        ax.hlines(mean, idx[0], idx[-1] + 1, color="black", linewidth=1.2, zorder=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_xlabel("sample index")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Synthetic read: {len(signal)} samples, {len(levels)} levels (black = expected level)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)


EXPORT_EXTENSIONS = (".png", ".jpg", ".jpeg")


def save_figure(fig, path, dpi=200, facecolor=None):
    """Save a matplotlib Figure as a PNG or JPEG chosen by the file extension.

    The background defaults to the figure's own color, so a dark plot exports with
    its dark background and its light text stays readable. Raises ValueError for
    any other extension.

    Args:
        fig: matplotlib Figure
        path: Output path ending in .png or .jpg
        dpi: Resolution
        facecolor: Background colour (None = the figure's own)

    Returns:
        None

    Raises:
        ValueError: for any other file extension
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in EXPORT_EXTENSIONS:
        raise ValueError(f"Export format must be one of {', '.join(EXPORT_EXTENSIONS)}.")
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor() if facecolor is None else facecolor)
