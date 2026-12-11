#!/usr/bin/env python3
"""
sweep.py - repeat the main experiments over several seeds and collect one results table.

Each condition is built and evaluated once per seed. A seed changes everything random: the
class sequences, the simulated reads, the split and the network's start weights. The table
reports the mean and standard deviation of test accuracy across seeds, so a single lucky or
unlucky run no longer decides a conclusion.

Methods per run: the 1D CNN on the raw trace (needs PyTorch), and template matching with DTW
In barcode mode the DTW method is subsequence
DTW, and the CNN uses global max pooling with 4 convolution blocks (as in train.py).

Usage:
    python sweep.py                              # all conditions, seeds 0 1 2
    python sweep.py --quick --methods dtw        # tiny smoke test, no PyTorch needed
    python sweep.py --conditions barcode30 barcode30_similar2 --seeds 0 1 2 3 4
    python sweep.py --reads-sweep 50 100 200 500 # also: accuracy against reads per class
    python sweep.py --length-sweep 30 60 90 120  # also: accuracy against read length in bases

Results are appended to results.csv after every run, so an interrupted sweep can be resumed
(run the same command again) and nothing finished is repeated. Runs made with other settings
(reads per class, epochs) are ignored, and --quick uses its own files (results_quick.*), so
test runs never mix into real results. Use --fresh to start over. The summary table is
written to results.md.
"""
import argparse
import csv
import os
import tempfile
import time

import numpy as np

import data_generator as ds
import dtw_algorithm as dtw
import sequence_to_current as nd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "9mer_levels_v1.txt")
N_CLASSES = 5
SEQ_LENGTH = 60          # plain datasets: bases per class sequence
READ_BASES = 60          # barcode datasets: bases per read (barcode plus random flanks)
RESAMPLED_POINTS = 256   # every read is resampled to this many points (at READ_BASES bases)

# name -> what differs from the defaults. barcode_length > 0 turns barcode mode on;
# similar = N makes every class a variant of one sequence with N single-base changes.
CONDITIONS = {
    "plain": {},
    "plain_similar2": {"similar": 2},
    "barcode30": {"barcode_length": 30},
    "barcode30_similar2": {"barcode_length": 30, "similar": 2},
    # the same data as barcode30, but the plain-sequence CNN (flatten head, 3 blocks) instead of
    # global max pooling; CNN only, since DTW would repeat the barcode30 numbers
    "barcode30_flatten": {"barcode_length": 30, "cnn_head": "flatten"},
}
FIELDS = ("condition", "seed", "method", "accuracy", "chance", "seconds", "reads", "epochs")
METHOD_LABELS = {"cnn1d": "1D CNN", "dtw": "DTW"}


# ---------- one run ----------
def make_dataset(options, seed, model, k, reads, folder):
    """Build, save and reload one dataset (the reload gives exactly what the other scripts
    see). `options` holds barcode_length and similar.

    Args:
        options: Dict with barcode_length, similar and related settings.
        seed: Random seed.
        model: Dict mapping k-mer to (mean, stdv).
        k: k-mer length.
        reads: Reads per class.
        folder: Temporary folder for the files.

    Returns:
        The dataset dict, reloaded from disk.
    """
    barcode_length = options.get("barcode_length", 0)
    similar = options.get("similar", 0)
    length = barcode_length or options.get("seq_length", SEQ_LENGTH)
    if similar:
        sequences = ds.similar_sequences(N_CLASSES, length, similar, k, rng=seed)
    else:
        sequences = ds.random_sequences(N_CLASSES, length, rng=seed)
    cfg = ds.DatasetConfig(reads_per_class=reads, barcode_length=barcode_length,
                           read_bases=options.get("read_bases", READ_BASES),
                           length=options.get("length", RESAMPLED_POINTS), seed=seed)
    data = ds.build_dataset(sequences, model, k, cfg)
    path = os.path.join(folder, f"seed{seed}.csv")
    ds.save_dataset(path, data)
    return ds.load_dataset(path)


def run_methods(data, model, methods, options, seed, epochs):
    """Evaluate each requested method on one dataset. Returns {method: (accuracy, seconds)}.

    Args:
        data: Dataset dict.
        model: Pore model.
        methods: Method names to run.
        options: Condition options.
        seed: Random seed.
        epochs: Maximum training epochs.

    Returns:
        Dict {method: (accuracy, seconds)}.
    """
    out = {}
    if "dtw" in methods and not options.get("cnn_head"):
        start = time.time()
        results = dtw.evaluate(data, model)
        elapsed = time.time() - start
        out["dtw"] = (results["dtw"]["accuracy"], elapsed)
    if "cnn1d" in methods:
        import train as tr                       # PyTorch is only needed from here on
        barcode = bool(options.get("barcode_length")) and options.get("cnn_head") != "flatten"
        start = time.time()
        net, _history = tr.train_model(
            data, epochs=epochs, seed=seed, verbose=False,
            pool="max" if barcode else "flatten", blocks=4 if barcode else 3)
        result = tr.evaluate(net, data)
        out["cnn1d"] = (result["accuracy"], time.time() - start)
    return out


def result_names(method, options):
    """The result rows a method produces (none for DTW on a CNN-only condition).

    Args:
        method: 'dtw' or 'cnn1d'.
        options: Condition options.

    Returns:
        Tuple of result row names this method produces.
    """
    if method == "dtw" and options.get("cnn_head"):
        return ()                                      # CNN-only condition
    return (method,)


# ---------- results file ----------
def read_rows(path):
    """All finished runs, as a list of dicts (empty if the file does not exist yet).

    Args:
        path: results.csv path.

    Returns:
        List of dicts, one per finished run (empty if no file).
    """
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["seed"] = int(row["seed"])
        for key in ("accuracy", "chance", "seconds"):
            row[key] = float(row[key])
        for key in ("reads", "epochs"):          # absent in files from older versions
            row[key] = int(row[key]) if row.get(key) not in (None, "") else None
    return rows


def matching_rows(rows, reads_by_condition, epochs):
    """Keep only the runs made with the settings of the current sweep: the same reads per
    class for that condition, and (for the CNN) the same number of epochs. This stops runs
    from a quick test or an earlier configuration from being mixed into the results.

    Args:
        rows: All earlier results.
        reads_by_condition: Reads per class for each condition.
        epochs: Epoch setting.

    Returns:
        The subset of rows made with the current settings.
    """
    return [r for r in rows
            if r["condition"] in reads_by_condition
            and r["reads"] == reads_by_condition[r["condition"]]
            and (r["method"] != "cnn1d" or r["epochs"] == epochs)]


def retire_old_format(path):
    """If `path` was written by an older version (different columns), move it aside to
    `<path>.old` so new rows are not mixed into it. Returns True if it did.

    Args:
        path: results.csv path.

    Returns:
        True if an old-format file was moved aside, else False.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path, newline="") as fh:
        header = fh.readline().strip().split(",")
    if tuple(header) == FIELDS:
        return False
    os.replace(path, path + ".old")
    return True


def append_row(path, row):
    """Add one finished run to the file (writing the header the first time).

    Args:
        path: results.csv path.
        row: Dict for one finished run.

    Returns:
        None.
    """
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def summarize(rows):
    """Group runs by (condition, method). Returns a list of dicts with n, mean, sd (sample
    standard deviation, 0 for a single run), min and max accuracy, in first-seen order.

    Args:
        rows: List of run dicts.

    Returns:
        List of dicts with n, mean, sd, min, max and chance for each (condition, method).
    """
    groups = {}
    for row in rows:
        groups.setdefault((row["condition"], row["method"]), []).append(row)
    table = []
    for (condition, method), runs in groups.items():
        acc = np.array([r["accuracy"] for r in runs])
        table.append({"condition": condition, "method": method, "n": len(acc),
                      "mean": float(acc.mean()),
                      "sd": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
                      "min": float(acc.min()), "max": float(acc.max()),
                      "chance": runs[0]["chance"]})
    return table


def format_table(table):
    """A markdown table: accuracy as mean ± sd over seeds, in percent.

    Args:
        table: Output of summarize.

    Returns:
        Markdown table text.
    """
    lines = ["| Condition | Method | Test accuracy (mean ± sd) | Range | Seeds | Chance |",
             "|---|---|---|---|---|---|"]
    for row in table:
        lines.append(
            f"| {row['condition']} | {METHOD_LABELS.get(row['method'], row['method'])} "
            f"| {100 * row['mean']:.1f} ± {100 * row['sd']:.1f} % "
            f"| {100 * row['min']:.1f} to {100 * row['max']:.1f} % "
            f"| {row['n']} | {100 * row['chance']:.0f} % |")
    return "\n".join(lines)


# ---------- command line ----------
def length_options(condition, bases, keep_resolution=False):
    """Options for `condition` with the DNA length set to `bases`: the whole read in barcode
    conditions (the barcode stays the same size, so the flanks grow), the class sequence in
    plain ones. Every read is resampled to a fixed number of points, so longer DNA means fewer
    points per base; keep_resolution scales the number of points with the length instead.

    Args:
        condition: Condition name.
        bases: DNA length to use.
        keep_resolution: Scale points with length.

    Returns:
        Dict of options with the length applied.
    """
    options = dict(CONDITIONS[condition])
    options["read_bases" if options.get("barcode_length") else "seq_length"] = bases
    if keep_resolution:
        options["length"] = max(64, round(RESAMPLED_POINTS * bases / READ_BASES))
    return options


def build_plan(conditions, reads, reads_sweep, sweep_condition, length_sweep=(),
               length_condition="barcode30", keep_resolution=False):
    """The list of (name, options, reads per class) to run.

    Args:
        conditions: Condition names.
        reads: Default reads per class.
        reads_sweep: Run the reads-per-class sweep.
        sweep_condition: Condition used by that sweep.
        length_sweep: DNA lengths to try.
        length_condition: Condition used by the length sweep.
        keep_resolution: Scale points with length.

    Returns:
        List of (name, options, reads per class) to run.
    """
    wanted = list(conditions) + ([sweep_condition] if reads_sweep else []) \
        + ([length_condition] if length_sweep else [])
    unknown = [c for c in wanted if c not in CONDITIONS]
    if unknown:
        raise ValueError(f"unknown condition(s): {', '.join(unknown)}; "
                         f"choose from {', '.join(CONDITIONS)}")
    plan = [(name, CONDITIONS[name], reads) for name in conditions]
    for n in reads_sweep:
        plan.append((f"{sweep_condition}@{n}reads", CONDITIONS[sweep_condition], n))
    suffix = "-fullres" if keep_resolution else ""
    for bases in length_sweep:
        plan.append((f"{length_condition}@{bases}bases{suffix}",
                     length_options(length_condition, bases, keep_resolution), reads))
    return plan


def main(argv=None):
    """Command-line entry point: run the sweep of conditions and seeds.

    Args:
        argv: Command-line arguments (None = use sys.argv).

    Returns:
        None. Runs the sweep and prints a markdown table.
    """
    p = argparse.ArgumentParser(description="Repeat the experiments over several seeds.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="k-mer level table")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                   help=f"any of: {', '.join(CONDITIONS)}")
    p.add_argument("--methods", nargs="+", choices=("cnn1d", "dtw"), default=["cnn1d", "dtw"])
    p.add_argument("--reads", type=int, default=200, help="reads per class")
    p.add_argument("--reads-sweep", type=int, nargs="*", default=[], metavar="N",
                   help="also run one condition at each of these reads-per-class values")
    p.add_argument("--sweep-condition", default="barcode30",
                   help="the condition used by --reads-sweep")
    p.add_argument("--length-sweep", type=int, nargs="*", default=[], metavar="BASES",
                   help="also run one condition with each of these DNA lengths (bases per read; "
                        "bases per sequence for plain conditions)")
    p.add_argument("--length-condition", default="barcode30",
                   help="the condition used by --length-sweep")
    p.add_argument("--keep-resolution", action="store_true",
                   help="with --length-sweep: scale the resampled length with the DNA length, so "
                        "the points per base stay the same (names get a -fullres suffix)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--out", help="per-run results file (default results.csv; results_quick.csv "
                   "with --quick)")
    p.add_argument("--md", help="summary table file (default results.md; results_quick.md "
                   "with --quick)")
    p.add_argument("--fresh", action="store_true", help="ignore and replace an old results file")
    p.add_argument("--quick", action="store_true",
                   help="smoke test: 20 reads per class, 2 epochs, seed 0 only")
    a = p.parse_args(argv)
    if a.quick:
        a.reads, a.epochs, a.seeds = 20, 2, [0]
    a.out = a.out or ("results_quick.csv" if a.quick else "results.csv")
    a.md = a.md or ("results_quick.md" if a.quick else "results.md")

    model, k = nd.load_model(a.model)
    plan = build_plan(a.conditions, a.reads, a.reads_sweep, a.sweep_condition, a.length_sweep,
                      a.length_condition, a.keep_resolution)
    if a.fresh and os.path.exists(a.out):
        os.remove(a.out)
    if retire_old_format(a.out):
        print(f"note: {a.out} was from an older version; moved to {a.out}.old and starting fresh.")
    reads_by_condition = {name: reads for name, _options, reads in plan}
    previous = read_rows(a.out)
    usable = matching_rows(previous, reads_by_condition, a.epochs)
    if len(usable) < len(previous):
        print(f"note: {len(previous) - len(usable)} earlier row(s) in {a.out} used other "
              f"settings (reads per class or epochs); they are kept in the file but ignored.")
    done = {(r["condition"], r["seed"], r["method"]) for r in usable}

    total = len(plan) * len(a.seeds)
    count = 0
    start = time.time()
    with tempfile.TemporaryDirectory() as folder:
        for name, options, reads in plan:
            for seed in a.seeds:
                count += 1
                wanted = [m for m in a.methods if not all(
                    (name, seed, r) in done for r in result_names(m, options))]
                if not wanted:
                    print(f"[{count}/{total}] {name} seed {seed}: already done, skipped", flush=True)
                    continue
                data = make_dataset(options, seed, model, k, reads, folder)
                chance = 1 / len(data["sequences"])
                results = run_methods(data, model, wanted, options, seed, a.epochs)
                for method, (accuracy, seconds) in results.items():
                    append_row(a.out, {"condition": name, "seed": seed, "method": method,
                                       "accuracy": round(accuracy, 6), "chance": chance,
                                       "seconds": round(seconds, 1), "reads": reads,
                                       "epochs": a.epochs})
                shown = ", ".join(f"{m} {100 * v[0]:.1f}%" for m, v in results.items())
                print(f"[{count}/{total}] {name} seed {seed}: {shown}  "
                      f"(elapsed {(time.time() - start) / 60:.1f} min)", flush=True)

    current = [r for r in matching_rows(read_rows(a.out), reads_by_condition, a.epochs)
               if r["method"] in METHOD_LABELS]          # rows of methods that were dropped are ignored
    table = format_table(summarize(current))
    with open(a.md, "w") as fh:
        fh.write(table + "\n")
    print("\n" + table)
    print(f"\nper-run results: {a.out}\nsummary table: {a.md}")


if __name__ == "__main__":
    main()
