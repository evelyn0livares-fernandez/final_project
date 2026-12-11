"""Unit tests for spline.py. Run with:  python -m unittest -v"""
import unittest

import numpy as np

import spline

MEANS = [0.0, 1.0, 3.0, 2.0, -1.0]


class TestSnapAndFormat(unittest.TestCase):
    def test_rounds_to_tenths(self):
        self.assertEqual(spline.snap_shift(0.26), 0.3)
        self.assertEqual(spline.snap_shift(-0.74), -0.7)

    def test_clips_to_range(self):
        self.assertEqual(spline.snap_shift(1.7), 1.0)
        self.assertEqual(spline.snap_shift(-2), -1.0)

    def test_no_negative_zero(self):
        self.assertEqual(str(spline.snap_shift(-0.04)), "0.0")

    def test_format(self):
        self.assertEqual(spline.format_shift(0.0), "0.0")
        self.assertEqual(spline.format_shift(0.4), "+0.4")
        self.assertEqual(spline.format_shift(-1.0), "-1.0")


class TestSampleShifted(unittest.TestCase):
    def test_zero_shift_reproduces_levels(self):
        slots, values = spline.sample_shifted(MEANS, 0.0)
        np.testing.assert_array_equal(slots, np.arange(5))
        np.testing.assert_allclose(values, MEANS, atol=1e-12)

    def test_plus_one_reads_the_next_level(self):
        slots, values = spline.sample_shifted(MEANS, 1.0)
        np.testing.assert_array_equal(slots, [0, 1, 2, 3])
        np.testing.assert_allclose(values, MEANS[1:], atol=1e-12)

    def test_minus_one_reads_the_previous_level(self):
        slots, values = spline.sample_shifted(MEANS, -1.0)
        np.testing.assert_array_equal(slots, [1, 2, 3, 4])
        np.testing.assert_allclose(values, MEANS[:-1], atol=1e-12)

    def test_fractional_shift_lies_between_neighbours(self):
        _, values = spline.sample_shifted(MEANS, 0.4)
        for i, v in enumerate(values):
            lo, hi = sorted((MEANS[i], MEANS[i + 1]))
            self.assertTrue(lo - 1e-12 <= v <= hi + 1e-12)

    def test_continuous_and_monotone_between_levels(self):
        shifts = np.arange(0.0, 1.01, 0.1)
        first = [spline.sample_shifted(MEANS, s)[1][0] for s in shifts]   # rises 0 -> 1
        self.assertTrue(np.all(np.diff(first) >= -1e-12))
        self.assertLess(float(np.max(np.abs(np.diff(first)))), 0.3)       # no jumps

    def test_one_slot_dropped_for_nonzero_shift(self):
        for s in (-0.9, -0.1, 0.1, 0.9):
            self.assertEqual(len(spline.sample_shifted(MEANS, s)[0]), len(MEANS) - 1)

    def test_single_level(self):
        self.assertEqual(len(spline.sample_shifted([1.5], 0.0)[0]), 1)
        self.assertEqual(len(spline.sample_shifted([1.5], 0.1)[0]), 0)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            spline.sample_shifted([], 0.0)


class TestCurve(unittest.TestCase):
    def test_no_overshoot(self):
        _, y = spline.curve_points(MEANS)
        self.assertGreaterEqual(float(y.min()), min(MEANS) - 1e-9)
        self.assertLessEqual(float(y.max()), max(MEANS) + 1e-9)

    def test_passes_through_levels(self):
        x, y = spline.curve_points(MEANS, per_level=20)
        for i, m in enumerate(MEANS):
            j = int(np.argmin(np.abs(x - i)))
            self.assertAlmostEqual(float(y[j]), m, delta=0.05)

    def test_needs_two_levels(self):
        with self.assertRaises(ValueError):
            spline.build_spline([1.0])


class TestLevelAt(unittest.TestCase):
    SLOTS = [0, 1, 2, 3]

    def test_click_inside_a_plateau(self):
        self.assertEqual(spline.level_at(0.2, 0.0, self.SLOTS), 0)
        self.assertEqual(spline.level_at(2.9, 0.0, self.SLOTS), 2)

    def test_plateaus_move_with_the_shift(self):
        self.assertEqual(spline.level_at(1.2, 0.5, self.SLOTS), 0)
        self.assertEqual(spline.level_at(1.6, 0.5, self.SLOTS), 1)

    def test_outside_or_undrawn_slot_is_none(self):
        self.assertIsNone(spline.level_at(-0.3, 0.0, self.SLOTS))
        self.assertIsNone(spline.level_at(4.5, 0.0, self.SLOTS))
        self.assertIsNone(spline.level_at(0.2, 0.0, [1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
