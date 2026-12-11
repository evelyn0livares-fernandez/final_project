"""Tests for preprocessing.py."""
import unittest

import numpy as np

from preprocessing import normalize_read


class TestNormalize(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).normal(size=300)

    def test_zscore_stats(self):
        z = normalize_read(self.x)
        self.assertAlmostEqual(float(z.mean()), 0.0, places=9)
        self.assertAlmostEqual(float(z.std()), 1.0, places=9)

    def test_gain_and_offset_removed(self):
        np.testing.assert_allclose(normalize_read(3.0 * self.x + 5.0),
                                   normalize_read(self.x), atol=1e-9)

    def test_constant_signal_rejected(self):
        with self.assertRaises(ValueError):
            normalize_read(np.ones(10))


if __name__ == "__main__":
    unittest.main()
