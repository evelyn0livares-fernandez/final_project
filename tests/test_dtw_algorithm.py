"""Tests for dtw_algorithm.py."""
import itertools
import unittest

import numpy as np

import data_generator as ds
import dtw_algorithm as dtw
import sequence_to_current as nd

K = 3


def naive_dtw(a, b):
    n, m = len(a), len(b)
    d = np.full((n + 1, m + 1), np.inf)
    d[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = (a[i - 1] - b[j - 1]) ** 2 + min(d[i - 1, j], d[i, j - 1], d[i - 1, j - 1])
    return float(np.sqrt(d[n, m]))


class TestDtwDistance(unittest.TestCase):
    def test_matches_straightforward_implementation(self):
        rng = np.random.default_rng(0)
        for n, m in ((10, 10), (12, 7), (5, 20), (1, 6)):
            a, b = rng.normal(size=n), rng.normal(size=m)
            self.assertAlmostEqual(dtw.dtw_distance(a, b), naive_dtw(a, b), places=9)

    def test_identical_is_zero_and_symmetric(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=30), rng.normal(size=30)
        self.assertEqual(dtw.dtw_distance(a, a), 0.0)
        self.assertAlmostEqual(dtw.dtw_distance(a, b), dtw.dtw_distance(b, a), places=9)

    def test_stretching_costs_nothing(self):
        self.assertEqual(dtw.dtw_distance([0, 1, 2], [0, 1, 1, 1, 2, 2]), 0.0)

    def test_warping_beats_a_point_by_point_difference_on_a_shift(self):
        t = np.linspace(0, 6, 100)
        a, b = np.sin(t), np.sin(t - 0.5)
        self.assertLess(dtw.dtw_distance(a, b), np.linalg.norm(a - b))

    def test_wide_band_equals_no_band_and_narrow_band_is_not_smaller(self):
        rng = np.random.default_rng(2)
        a, b = rng.normal(size=40), rng.normal(size=40)
        full = dtw.dtw_distance(a, b)
        self.assertAlmostEqual(dtw.dtw_distance(a, b, band=100), full, places=9)
        self.assertGreaterEqual(dtw.dtw_distance(a, b, band=2), full - 1e-9)

    def test_band_zero_allows_no_warping_for_equal_lengths(self):
        rng = np.random.default_rng(3)
        a, b = rng.normal(size=25), rng.normal(size=25)
        self.assertAlmostEqual(dtw.dtw_distance(a, b, band=0), np.linalg.norm(a - b), places=9)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            dtw.dtw_distance([], [1.0])
        with self.assertRaises(ValueError):
            dtw.dtw_distance([1.0], [1.0], band=-1)


class TestSubsequenceDtw(unittest.TestCase):
    def test_embedded_template_matches_exactly(self):
        rng = np.random.default_rng(0)
        template = rng.normal(size=20)
        read = np.concatenate([rng.normal(size=30), template, rng.normal(size=25)])
        self.assertAlmostEqual(dtw.subsequence_dtw_distance(template, read), 0.0, places=9)

    def test_stretched_embedded_template_still_matches(self):
        template = np.array([0.0, 2.0, -1.0, 3.0])
        read = np.concatenate([[5.0, 5.0], np.repeat(template, 3), [7.0]])
        self.assertAlmostEqual(dtw.subsequence_dtw_distance(template, read), 0.0, places=9)

    def test_matches_straightforward_implementation(self):
        rng = np.random.default_rng(1)
        for n, m in ((4, 10), (6, 6), (3, 15)):
            a, b = rng.normal(size=n), rng.normal(size=m)
            d = np.full((n + 1, m + 1), np.inf)
            d[0, :] = 0.0
            for i in range(1, n + 1):
                for j in range(1, m + 1):
                    d[i, j] = (a[i - 1] - b[j - 1]) ** 2 + min(d[i - 1, j], d[i, j - 1], d[i - 1, j - 1])
            self.assertAlmostEqual(dtw.subsequence_dtw_distance(a, b), float(np.sqrt(d[n, 1:].min())), places=9)

    def test_wrong_template_is_farther(self):
        rng = np.random.default_rng(2)
        t1, t2 = rng.normal(size=15), rng.normal(size=15)
        read = np.concatenate([rng.normal(size=10), t1, rng.normal(size=10)])
        self.assertLess(dtw.subsequence_dtw_distance(t1, read), dtw.subsequence_dtw_distance(t2, read))

    def test_never_larger_than_full_dtw(self):
        rng = np.random.default_rng(3)
        a, b = rng.normal(size=12), rng.normal(size=30)
        self.assertLessEqual(dtw.subsequence_dtw_distance(a, b), dtw.dtw_distance(a, b) + 1e-9)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            dtw.subsequence_dtw_distance([], [1.0])


class TestBarcodeTemplate(unittest.TestCase):
    def test_length_and_levels(self):
        rng = np.random.default_rng(0)
        model = {"".join(p): (float(rng.normal()), 0.25) for p in itertools.product(nd.BASES, repeat=K)}
        t = dtw.barcode_template("ACGTACGTAC", model, K, read_bases=30, length=120)
        n_levels = 10 - K + 1
        self.assertEqual(len(t), n_levels * round(120 / (30 - K + 1)))


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.model = {"".join(p): (float(rng.normal()), 0.25)
                     for p in itertools.product(nd.BASES, repeat=K)}
        cls.seqs = ["ACGTACGTACGTAC", "TTGACCATGGCATA", "GGGATCCATTACGA"]
        cfg = ds.DatasetConfig(reads_per_class=20, length=64, seed=1, noise=0.15)
        cls.data = ds.build_dataset(cls.seqs, cls.model, K, cfg)

    def test_template_shape_and_normalization(self):
        t = dtw.expected_template(self.seqs[0], self.model, K, length=64)
        self.assertEqual(len(t), 64)
        self.assertAlmostEqual(float(t.mean()), 0.0, delta=0.05)

    def test_classify_picks_nearest(self):
        templates = [np.zeros(20), np.ones(20) * 5]
        pred, dist = dtw.classify([np.ones(20) * 4.5, np.ones(20) * 0.2], templates)
        self.assertEqual(pred.tolist(), [1, 0])
        self.assertEqual(dist.shape, (2, 2))

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            dtw.classify([np.zeros(5)], [np.zeros(5)], method="cosine")

    def test_easy_data_beats_chance_clearly(self):
        result = dtw.evaluate(self.data, self.model, band=8)
        self.assertGreater(result["dtw"]["accuracy"], 0.8)    # chance is 0.33
        self.assertEqual(int(result["dtw"]["confusion"].sum()), len(self.data["test_idx"]))

    def test_barcode_mode_finds_the_barcode(self):
        seqs = ["ACGTACGTACGT", "TTGACCATGGCA", "GGGATCCATTAC"]
        cfg = ds.DatasetConfig(reads_per_class=20, length=128, seed=1, noise=0.15,
                               barcode_length=12, read_bases=30)
        data = ds.build_dataset(seqs, self.model, K, cfg)
        result = dtw.evaluate(data, self.model)
        self.assertEqual(list(result), ["dtw"])
        self.assertGreater(result["dtw"]["accuracy"], 0.6)     # chance is 0.33

    def test_confusion_matrix_counts(self):
        m = dtw.confusion_matrix([0, 0, 1, 2], [0, 1, 1, 2], 3)
        self.assertEqual(m.tolist(), [[1, 1, 0], [0, 1, 0], [0, 0, 1]])


if __name__ == "__main__":
    unittest.main()
