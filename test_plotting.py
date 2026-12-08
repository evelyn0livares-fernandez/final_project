"""Unit tests for plotting.py (tick labels and figure export). Run: python -m unittest -v"""
import os
import tempfile
import unittest

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

import nanodesign as nd
import plotting
import spline
from plotting import draw_placeholder, plot_trace, save_figure
from test_nanodesign import K, tiny_model


def make_figure():
    fig = Figure(figsize=(4, 3))
    plot_trace(fig.add_subplot(111), "ACGTACGTAC", tiny_model(), K)
    return fig


class TestTickLabels(unittest.TestCase):
    def test_kmer_labels_are_angled(self):
        ax = make_figure().axes[0]
        labels = ax.get_xticklabels()
        self.assertEqual(len(labels), 8)
        self.assertTrue(all(lab.get_rotation() == 45 for lab in labels))


class TestStyle(unittest.TestCase):
    def test_line_is_thick_and_fonts_large(self):
        ax = make_figure().axes[0]
        self.assertEqual(ax.patches[0].get_linewidth(), plotting.LINEWIDTH)
        self.assertGreaterEqual(ax.title.get_fontsize(), 16)
        self.assertGreaterEqual(ax.xaxis.label.get_fontsize(), 14)

    def test_dark_theme_colors(self):
        fig = Figure(figsize=(4, 3))
        ax = fig.add_subplot(111)
        plot_trace(ax, "ACGTACGTAC", tiny_model(), K, theme="dark")
        self.assertEqual(matplotlib.colors.to_hex(fig.get_facecolor()), plotting.THEMES["dark"]["bg"])
        self.assertEqual(matplotlib.colors.to_hex(ax.title.get_color()), plotting.THEMES["dark"]["fg"])

    def test_unknown_theme_rejected(self):
        with self.assertRaises(ValueError):
            plot_trace(Figure().add_subplot(111), "ACGTACGTAC", tiny_model(), K, theme="neon")

    def test_title_note(self):
        ax = Figure().add_subplot(111)
        plot_trace(ax, "ACGTACGTAC", tiny_model(), K, title_note="reversed")
        self.assertIn("(reversed)", ax.get_title())


def plot_with(**kwargs):
    fig = Figure(figsize=(5, 3))
    ax = fig.add_subplot(111)
    plot_trace(ax, "ACGTACGTAC", tiny_model(), K, **kwargs)
    return ax


class TestSplineAndShift(unittest.TestCase):
    def points(self, ax):
        return ax.collections[0].get_offsets()

    def test_one_dot_per_level_at_baseline(self):
        self.assertEqual(len(self.points(plot_with())), 8)

    def test_dots_sit_at_slot_centers_on_the_levels_at_zero_shift(self):
        pts = self.points(plot_with())
        means = [m for m, _ in nd.seq_to_levels("ACGTACGTAC", tiny_model(), K)]
        np.testing.assert_allclose(pts[:, 0], np.arange(8) + 0.5)
        np.testing.assert_allclose(pts[:, 1], means, atol=1e-9)

    def test_shift_moves_dots_along_the_spline_and_drops_one(self):
        pts = self.points(plot_with(shift=0.4))
        means = [m for m, _ in nd.seq_to_levels("ACGTACGTAC", tiny_model(), K)]
        slots, values = spline.sample_shifted(means, 0.4)
        self.assertEqual(len(pts), 7)
        np.testing.assert_allclose(pts[:, 0], slots + 0.5 + 0.4)
        np.testing.assert_allclose(pts[:, 1], values)

    def test_plateaus_travel_with_their_dots(self):
        values, edges, _ = plot_with(shift=0.4).patches[0].get_data()
        self.assertEqual(len(values), 7)
        np.testing.assert_allclose(edges[0], 0.4)
        np.testing.assert_allclose(edges[-1], 7.4)

    def test_title_mentions_shift_only_when_nonzero(self):
        self.assertIn("sampling shift +0.4 nt", plot_with(shift=0.4).get_title())
        self.assertNotIn("sampling shift", plot_with().get_title())

    def test_single_level_ignores_shift(self):
        ax = Figure().add_subplot(111)
        plot_trace(ax, "ACG", tiny_model(), K, shift=0.4)       # one level only
        self.assertEqual(len(ax.collections[0].get_offsets()), 1)


class TestScale(unittest.TestCase):
    def test_scale_multiplies_fonts_and_line_widths(self):
        ax = plot_with(scale=2.0)
        self.assertAlmostEqual(ax.title.get_fontsize(), 2 * plotting.TITLE_SIZE)
        self.assertAlmostEqual(ax.xaxis.label.get_fontsize(), 2 * plotting.LABEL_SIZE)
        self.assertAlmostEqual(ax.patches[0].get_linewidth(), 2 * plotting.LINEWIDTH)


class TestPlaceholder(unittest.TestCase):
    def test_dark_placeholder_is_themed_and_has_message(self):
        fig = Figure()
        ax = fig.add_subplot(111)
        draw_placeholder(ax, "Press Plot", theme="dark")
        self.assertEqual(matplotlib.colors.to_hex(fig.get_facecolor()), plotting.THEMES["dark"]["bg"])
        self.assertEqual([t.get_text() for t in ax.texts], ["Press Plot"])
        self.assertFalse(ax.axison)

    def test_unknown_theme_rejected(self):
        with self.assertRaises(ValueError):
            draw_placeholder(Figure().add_subplot(111), "x", theme="neon")


class TestSaveFigure(unittest.TestCase):
    def test_dark_figure_exports_with_dark_background(self):
        from PIL import Image
        fig = Figure(figsize=(8, 5))
        plot_trace(fig.add_subplot(111), "ACGTACGTAC", tiny_model(), K, theme="dark")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "dark.png")
            save_figure(fig, path, dpi=50)
            image = Image.open(path).convert("RGB")
            for corner in ((image.width - 3, image.height - 3), (image.width - 3, 3)):
                self.assertLess(max(image.getpixel(corner)), 80)

    def check_signature(self, name, signature):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, name)
            save_figure(make_figure(), path, dpi=50)
            with open(path, "rb") as fh:
                self.assertTrue(fh.read(len(signature)).startswith(signature))

    def test_png(self):
        self.check_signature("plot.png", b"\x89PNG")

    def test_jpg_and_uppercase_extension(self):
        self.check_signature("plot.jpg", b"\xff\xd8")
        self.check_signature("PLOT.JPEG", b"\xff\xd8")

    def test_unsupported_extension_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                save_figure(make_figure(), os.path.join(folder, "plot.gif"))


if __name__ == "__main__":
    unittest.main()
