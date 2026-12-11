"""Tests for plot_training.py (the plot only; no PyTorch needed)."""
import os
import tempfile
import unittest

import plot_training as pt


def fake_history(n=12):
    return [{"epoch": i + 1, "train_loss": 1.0 / (i + 1), "train_acc": min(1.0, 0.4 + 0.05 * i),
             "val_acc": min(0.9, 0.3 + 0.04 * i)} for i in range(n)]


class TestPlotHistory(unittest.TestCase):
    def test_writes_a_png(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "curve.png")
            pt.plot_history(fake_history(), path)
            with open(path, "rb") as fh:
                self.assertEqual(fh.read(8), b"\x89PNG\r\n\x1a\n")

    def test_single_epoch_is_fine(self):
        with tempfile.TemporaryDirectory() as folder:
            pt.plot_history(fake_history(1), os.path.join(folder, "one.png"))

    def test_empty_history_rejected(self):
        with self.assertRaises(ValueError):
            pt.plot_history([], "unused.png")


if __name__ == "__main__":
    unittest.main()
