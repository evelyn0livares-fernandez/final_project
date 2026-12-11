"""Tests for cnn_models.py and train.py. They need PyTorch and are skipped without it."""
import itertools
import unittest

import numpy as np

try:
    import torch
except ImportError:                      # pragma: no cover
    torch = None

import data_generator as ds
import sequence_to_current as nd

if torch is not None:
    from cnn_models import CNN1D
    import train as train

K = 3


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestCNN1D(unittest.TestCase):
    def test_output_shape(self):
        out = CNN1D(64, 5)(torch.zeros(4, 1, 64))
        self.assertEqual(tuple(out.shape), (4, 5))

    def test_length_not_divisible_by_pooling(self):
        out = CNN1D(70, 3)(torch.zeros(2, 1, 70))
        self.assertEqual(tuple(out.shape), (2, 3))

    def test_max_pooling_head_works_for_any_length(self):
        net = CNN1D(64, 3, pool="max")
        self.assertEqual(tuple(net(torch.zeros(2, 1, 64)).shape), (2, 3))
        self.assertEqual(tuple(net(torch.zeros(2, 1, 200)).shape), (2, 3))

    def test_max_pooling_head_is_nearly_shift_invariant(self):
        torch.manual_seed(0)
        net = CNN1D(128, 4, pool="max").eval()
        bump = torch.zeros(1, 1, 128)
        bump[..., 20:40] = torch.randn(20)
        shifted = torch.roll(bump, 48, dims=-1)         # same pattern, 48 samples later
        flat = CNN1D(128, 4, pool="flatten").eval()
        gap_max = (net(bump) - net(shifted)).abs().max().item()
        gap_flat = (flat(bump) - flat(shifted)).abs().max().item()
        self.assertLess(gap_max, gap_flat)

    def test_bad_pool(self):
        with self.assertRaises(ValueError):
            CNN1D(64, 3, pool="mean")

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            CNN1D(4, 3)
        with self.assertRaises(ValueError):
            CNN1D(64, 3, kernel=4)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        model = {"".join(p): (float(rng.normal()), 0.25)
                 for p in itertools.product(nd.BASES, repeat=K)}
        seqs = ["ACGTACGTACGTAC", "TTGACCATGGCATA", "GGGATCCATTACGA"]
        cfg = ds.DatasetConfig(reads_per_class=60, length=64, seed=1, noise=0.15)
        cls.data = ds.build_dataset(seqs, model, K, cfg)

    def test_learns_easy_task(self):
        model, history = train.train_model(self.data, epochs=15, seed=0, verbose=False,
                                           device=torch.device("cpu"))
        result = train.evaluate(model, self.data, torch.device("cpu"))
        self.assertGreater(result["accuracy"], 0.6)          # chance is 0.33
        self.assertEqual(int(result["confusion"].sum()), len(self.data["test_idx"]))
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
        self.assertTrue(all(0.0 <= h["train_acc"] <= 1.0 and 0.0 <= h["val_acc"] <= 1.0 for h in history))

    def test_same_seed_same_result(self):
        cpu = torch.device("cpu")
        a, _ = train.train_model(self.data, epochs=3, seed=2, verbose=False, device=cpu)
        b, _ = train.train_model(self.data, epochs=3, seed=2, verbose=False, device=cpu)
        for (_, wa), (_, wb) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertTrue(torch.allclose(wa, wb))

    def test_prepare_inputs_shapes(self):
        X, y = train.prepare_inputs(self.data)
        self.assertEqual(tuple(X.shape), (180, 1, 64))
        self.assertEqual(tuple(y.shape), (180,))

    def test_bad_epochs(self):
        with self.assertRaises(ValueError):
            train.train_model(self.data, epochs=0)


if __name__ == "__main__":
    unittest.main()
