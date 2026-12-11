"""Unit tests for sequence cleaning, level mapping, scoring and plotting.
Run with:  python -m unittest -v
"""
import itertools
import unittest

import matplotlib
matplotlib.use("Agg")                      # headless backend for tests
from matplotlib.figure import Figure

import sequence_to_current as nd
from plotting import plot_trace

K = 3


def tiny_model(k=K):
    """Deterministic fake model: level = index of k-mer, stdv = 0.5."""
    kmers = ["".join(p) for p in itertools.product(nd.BASES, repeat=k)]
    return {km: (float(i), 0.5) for i, km in enumerate(kmers)}


class TestCleanSequence(unittest.TestCase):
    def test_normalizes_case_whitespace_and_u(self):
        self.assertEqual(nd.clean_sequence(" acg\nuAc ", K), "ACGTAC")

    def test_ignores_fasta_header(self):
        self.assertEqual(nd.clean_sequence(">seq1\nACGT\nAC", K), "ACGTAC")

    def test_rejects_invalid_characters(self):
        with self.assertRaises(ValueError) as ctx:
            nd.clean_sequence("ACGNX", K)
        self.assertIn("N", str(ctx.exception))

    def test_rejects_short_sequence(self):
        with self.assertRaises(ValueError):
            nd.clean_sequence("AC", K)


class TestOrientSequence(unittest.TestCase):
    def test_five_to_three_unchanged(self):
        self.assertEqual(nd.orient_sequence("AACGT", "5'-3'"), "AACGT")

    def test_three_to_five_is_reversed_not_complemented(self):
        self.assertEqual(nd.orient_sequence("AACGT", "3'-5'"), "TGCAA")

    def test_default_and_invalid(self):
        self.assertEqual(nd.orient_sequence("ACG"), "ACG")
        with self.assertRaises(ValueError):
            nd.orient_sequence("ACG", "5'-5'")


class TestMapping(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()

    def test_number_of_levels(self):
        self.assertEqual(len(nd.seq_to_levels("ACGTAC", self.model, K)), 4)

    def test_known_levels(self):
        levels = nd.seq_to_levels("AAAC", self.model, K)
        self.assertEqual([m for m, _ in levels], [0.0, 1.0])   # AAA=0, AAC=1

    def test_noise_override(self):
        levels = nd.seq_to_levels("AAAC", self.model, K, noise=0.1)
        self.assertTrue(all(sd == 0.1 for _, sd in levels))

    def test_score_of_homopolymer_has_no_steps(self):
        result = nd.score("AAAAAA", self.model, K)
        self.assertEqual(result["min_z"], 0.0)       # identical consecutive levels


class TestRescale(unittest.TestCase):
    def test_range_is_zero_to_one(self):
        scaled, lo, span = nd.rescale_model(tiny_model())
        means = [m for m, _ in scaled.values()]
        self.assertAlmostEqual(min(means), 0.0)
        self.assertAlmostEqual(max(means), 1.0)

    def test_stdv_scaled_by_same_span(self):
        scaled, lo, span = nd.rescale_model(tiny_model())
        self.assertAlmostEqual(scaled["AAA"][1], 0.5 / span)

    def test_score_unchanged_by_rescaling(self):
        model = tiny_model()
        scaled, _, _ = nd.rescale_model(model)
        a = nd.score("ACGTACGTAC", model, K)
        b = nd.score("ACGTACGTAC", scaled, K)
        self.assertAlmostEqual(a["score"], b["score"])

    def test_identical_levels_rejected(self):
        with self.assertRaises(ValueError):
            nd.rescale_model({"AAA": (1.0, 0.1), "AAC": (1.0, 0.1)})


class TestPlot(unittest.TestCase):
    def test_plot_runs_and_reports_stats(self):
        fig = Figure()
        ax = fig.add_subplot(111)
        stats = plot_trace(ax, "ACGTACGTAC", tiny_model(), K)
        self.assertEqual(stats["n_levels"], 8)
        self.assertEqual(ax.get_xlabel(), "k-mer position")


class TestGcContent(unittest.TestCase):
    def test_values(self):
        self.assertAlmostEqual(nd.gc_content("GGCC"), 1.0)
        self.assertAlmostEqual(nd.gc_content("ATAT"), 0.0)
        self.assertAlmostEqual(nd.gc_content("ACGT"), 0.5)

    def test_ignores_case_whitespace_and_other_characters(self):
        self.assertAlmostEqual(nd.gc_content("ac gt\n>x"), 0.5)

    def test_uracil_counts_as_at(self):
        self.assertAlmostEqual(nd.gc_content("GCAU"), 0.5)

    def test_empty_is_none(self):
        self.assertIsNone(nd.gc_content(""))
        self.assertIsNone(nd.gc_content("  "))


class TestSubstituteBase(unittest.TestCase):
    def test_replaces_one_base(self):
        self.assertEqual(nd.substitute_base("ACGT", 0, "T"), "TCGT")
        self.assertEqual(nd.substitute_base("ACGT", 3, "a"), "ACGA")

    def test_only_that_k_mer_window_levels_change(self):
        model = tiny_model()
        k = len(next(iter(model)))
        seq = "ACGTACGTACGTACGT"
        edited = nd.substitute_base(seq, 8, "C")
        before = [m for m, _ in nd.seq_to_levels(seq, model, k)]
        after = [m for m, _ in nd.seq_to_levels(edited, model, k)]
        changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
        self.assertTrue(all(8 - k + 1 <= i <= 8 for i in changed))

    def test_bad_arguments(self):
        for pos, base in ((4, "A"), (-1, "A"), (0, "N"), (0, "AC")):
            with self.assertRaises(ValueError):
                nd.substitute_base("ACGT", pos, base)

    def test_round_trip_through_three_to_five(self):
        seq = "AACCGGTT"
        typed = nd.orient_sequence(seq, nd.DIRECTIONS[1])
        self.assertEqual(nd.orient_sequence(typed, nd.DIRECTIONS[1]), seq)


if __name__ == "__main__":
    unittest.main()
