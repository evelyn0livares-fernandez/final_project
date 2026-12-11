"""Unit tests for time_simulator.py. Run with:  python -m unittest -v"""
import unittest

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

import time_simulator as sim
from plotting import plot_synthetic

LEVELS = [(0.0, 0.01), (4.0, 0.01), (1.0, 0.01)]     # tiny noise so values are predictable


class TestSimulateRead(unittest.TestCase):
    def test_length_and_label_counts(self):
        signal, labels = sim.simulate_read(LEVELS, n_per_level=20, n_transition=2, rng=0)
        self.assertEqual(len(signal), 3 * 20 + 2 * 2)
        for i in range(3):
            self.assertEqual(int(np.sum(labels == i)), 20)
        self.assertEqual(int(np.sum(labels == sim.TRANSITION)), 4)

    def test_level_samples_center_on_expected_mean(self):
        signal, labels = sim.simulate_read(LEVELS, rng=1)
        for i, (mean, _) in enumerate(LEVELS):
            self.assertAlmostEqual(float(signal[labels == i].mean()), mean, delta=0.05)

    def test_random_transitions_stay_between_levels(self):
        signal, labels = sim.simulate_read([(0.0, 1e-6), (4.0, 1e-6)], n_transition=5, rng=0)
        steps = signal[labels == sim.TRANSITION]
        self.assertTrue(np.all((steps >= 0) & (steps <= 4)))

    def test_transition_count_within_range(self):
        _, labels = sim.simulate_read(LEVELS * 20, n_transition=(0, 3), rng=2)
        self.assertLessEqual(int(np.sum(labels == sim.TRANSITION)), 3 * (len(LEVELS * 20) - 1))

    def test_same_seed_reproduces_and_different_seed_differs(self):
        a, _ = sim.simulate_read(LEVELS, rng=5)
        b, _ = sim.simulate_read(LEVELS, rng=5)
        c, _ = sim.simulate_read(LEVELS, rng=6)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_single_level_has_no_transitions(self):
        _, labels = sim.simulate_read([(1.0, 0.1)], n_per_level=5, rng=0)
        self.assertEqual(len(labels), 5)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            sim.simulate_read([])
        with self.assertRaises(ValueError):
            sim.simulate_read(LEVELS, n_per_level=0)
        with self.assertRaises(ValueError):
            sim.simulate_read(LEVELS, n_transition=(3, 1))


class TestDwellOption(unittest.TestCase):
    def test_unknown_dwell_rejected(self):
        for name in ("normal", "gamma", "beta"):
            with self.assertRaises(ValueError):
                sim.simulate_read(LEVELS, dwell=name)

    def test_invalid_dwell_max(self):
        with self.assertRaises(ValueError):
            sim.simulate_read(LEVELS, dwell="geometric", dwell_max=0)


class TestGeometricDwell(unittest.TestCase):
    def test_mean_and_minimum(self):
        rng = np.random.default_rng(0)
        d = np.array([sim.draw_dwell_geometric(rng, 8.0) for _ in range(20000)])
        self.assertAlmostEqual(float(d.mean()), 8.0, delta=0.3)
        self.assertGreaterEqual(int(d.min()), 1)

    def test_straight_line_on_log_axis(self):
        rng = np.random.default_rng(1)
        d = np.array([sim.draw_dwell_geometric(rng, 8.0) for _ in range(200000)])
        counts = np.bincount(d)[1:21]
        slope = np.polyfit(np.arange(1, 21), np.log(counts), 1)[0]
        self.assertAlmostEqual(float(slope), float(np.log(1 - 1 / 8.0)), delta=0.01)

    def test_cap_and_no_cap(self):
        levels = [(float(i), 0.01) for i in range(3000)]
        _, capped = sim.simulate_read(levels, n_transition=0, dwell="geometric", dwell_max=30, rng=2)
        _, free = sim.simulate_read(levels, n_transition=0, dwell="geometric", dwell_max=None, rng=2)
        self.assertLessEqual(int(np.bincount(capped).max()), 30)
        self.assertGreater(int(np.bincount(free).max()), 30)

    def test_invalid_args(self):
        with self.assertRaises(ValueError):
            sim.simulate_read(LEVELS, dwell="geometric", dwell_mean=0.5)


class TestPlotSynthetic(unittest.TestCase):
    def test_plot_runs(self):
        signal, labels = sim.simulate_read(LEVELS, rng=0)
        ax = Figure().add_subplot(111)
        plot_synthetic(ax, signal, labels, LEVELS)
        self.assertEqual(ax.get_xlabel(), "sample index")


if __name__ == "__main__":
    unittest.main()
