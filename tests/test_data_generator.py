"""Tests for data_generator.py (small models and few reads, so they run fast)."""
import itertools
import json
import os
import tempfile
import unittest

import numpy as np

import data_generator as ds
import sequence_to_current as nd

K = 3


def write(path, text):
    with open(path, "w") as handle:
        handle.write(text)


def toy_model(seed=0):
    rng = np.random.default_rng(seed)
    return {"".join(p): (float(rng.normal()), 0.25) for p in itertools.product(nd.BASES, repeat=K)}


MODEL = toy_model()
SEQS = ["ACGTACGTACGTAC", "TTGACCATGGCATA", "GGGATCCATTACGA"]


def small_cfg(**changes):
    values = dict(reads_per_class=20, length=64, seed=1)
    values.update(changes)
    return ds.DatasetConfig(**values)


class TestSequences(unittest.TestCase):
    def test_random_sequences_distinct_and_equal_length(self):
        seqs = ds.random_sequences(5, 30, rng=0)
        self.assertEqual(len(set(seqs)), 5)
        self.assertEqual({len(s) for s in seqs}, {30})

    def test_random_sequences_reproducible(self):
        self.assertEqual(ds.random_sequences(4, 20, rng=3), ds.random_sequences(4, 20, rng=3))

    def test_read_sequences_plain_and_fasta(self):
        with tempfile.TemporaryDirectory() as d:
            plain, fasta = os.path.join(d, "a.txt"), os.path.join(d, "b.fa")
            write(plain, "acgtacgt\n\nTTTTGGGG\n")
            write(fasta, ">one\nACGT\nACGT\n>two\nTTTT\nGGGG\n")
            self.assertEqual(ds.read_sequences(plain, K), ["ACGTACGT", "TTTTGGGG"])
            self.assertEqual(ds.read_sequences(fasta, K), ["ACGTACGT", "TTTTGGGG"])

    def test_read_sequences_needs_two(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.txt")
            write(path, "ACGTACGT\n")
            with self.assertRaises(ValueError):
                ds.read_sequences(path, K)


class TestNoise(unittest.TestCase):
    def sds(self, cfg, seed=0, table=None):
        rng = np.random.default_rng(seed)
        levels = ds.noisy_levels("ACGTACGTTGCAAC", MODEL, K, cfg, rng, {} if table is None else table)
        return np.array([sd for _m, sd in levels])

    def test_constant_when_spreads_are_zero(self):
        cfg = small_cfg(noise_kmer_spread=0.0, noise_read_spread=0.0)
        np.testing.assert_allclose(self.sds(cfg), cfg.noise)

    def test_varies_between_kmers(self):
        cfg = small_cfg(noise_kmer_spread=0.3, noise_read_spread=0.0)
        sds = self.sds(cfg)
        self.assertGreater(sds.std(), 0.01)
        self.assertTrue((sds > 0).all())

    def test_same_kmer_same_sd(self):
        cfg = small_cfg(noise_read_spread=0.0)
        a = self.sds(cfg, seed=1)
        b = self.sds(cfg, seed=2, table={})        # fresh table: still the same per-k-mer sds
        np.testing.assert_allclose(a, b)

    def test_varies_between_reads(self):
        cfg = small_cfg(noise_kmer_spread=0.0, noise_read_spread=0.3)
        rng = np.random.default_rng(0)
        scales = [ds.noisy_levels("ACGTACGT", MODEL, K, cfg, rng, {})[0][1] for _ in range(20)]
        self.assertGreater(np.std(scales), 0.01)

    def test_negative_spread_rejected(self):
        with self.assertRaises(ValueError):
            ds.build_dataset(SEQS, MODEL, K, small_cfg(noise_kmer_spread=-0.1))


class TestSimilarSequences(unittest.TestCase):
    def test_distinct_and_close(self):
        seqs = ds.similar_sequences(5, 40, 1, K, rng=0)
        self.assertEqual(len(set(seqs)), 5)
        self.assertEqual({len(s) for s in seqs}, {40})
        gaps = [ds.hamming(a, b) for i, a in enumerate(seqs) for b in seqs[i + 1:]]
        self.assertTrue(all(1 <= g <= 2 for g in gaps))

    def test_changes_stay_away_from_the_ends(self):
        for seed in range(20):
            seqs = ds.similar_sequences(4, 30, 2, K, rng=seed)
            for s in seqs:
                for other in seqs:
                    for i, (x, y) in enumerate(zip(s, other)):
                        if x != y:
                            self.assertTrue(K - 1 <= i <= 30 - K)

    def test_reproducible(self):
        self.assertEqual(ds.similar_sequences(3, 30, 2, K, rng=4),
                         ds.similar_sequences(3, 30, 2, K, rng=4))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            ds.similar_sequences(1, 30, 1, K)
        with self.assertRaises(ValueError):
            ds.similar_sequences(3, 30, 0, K)
        with self.assertRaises(ValueError):
            ds.similar_sequences(3, 4, 1, K)

    def test_hamming(self):
        self.assertEqual(ds.hamming("ACGT", "ACCT"), 1)


class TestBarcodeMode(unittest.TestCase):
    BARCODES = ["ACGTACGTAC", "TTGACCATGG", "GGGATCCATT"]

    def cfg(self, **changes):
        values = dict(reads_per_class=30, length=64, seed=1, barcode_length=10, read_bases=30)
        values.update(changes)
        return ds.DatasetConfig(**values)

    def test_compose_read_sequence(self):
        rng = np.random.default_rng(0)
        starts = set()
        for _ in range(100):
            seq, start = ds.compose_read_sequence("ACGTACGTAC", 30, rng)
            self.assertEqual(len(seq), 30)
            self.assertEqual(seq[start:start + 10], "ACGTACGTAC")
            self.assertTrue(0 <= start <= 20)
            starts.add(start)
        self.assertGreater(len(starts), 10)        # the position really varies

    def test_read_as_long_as_the_barcode_has_no_flanks(self):
        rng = np.random.default_rng(0)
        seq, start = ds.compose_read_sequence("ACGTACGTAC", 10, rng)
        self.assertEqual((seq, start), ("ACGTACGTAC", 0))
        data = ds.build_dataset(self.BARCODES, MODEL, K, self.cfg(read_bases=10))
        self.assertTrue((data["start"] == 0).all())
        with self.assertRaises(ValueError):
            ds.compose_read_sequence("ACGTACGTAC", 9, rng)

    def test_flanks_differ_between_reads(self):
        rng = np.random.default_rng(0)
        seqs = {ds.compose_read_sequence("ACGTACGTAC", 30, rng)[0] for _ in range(20)}
        self.assertGreater(len(seqs), 15)

    def test_dataset_has_positions_and_valid_shape(self):
        data = ds.build_dataset(self.BARCODES, MODEL, K, self.cfg())
        self.assertEqual(data["X"].shape, (90, 64))
        self.assertTrue(((data["start"] >= 0) & (data["start"] <= 20)).all())
        self.assertGreater(len(set(data["start"].tolist())), 10)
        self.assertIn("barcode mode", ds.summarize(data))

    def test_length_is_not_a_shortcut_in_barcode_mode(self):
        data = ds.build_dataset(self.BARCODES, MODEL, K, self.cfg(reads_per_class=100))
        self.assertLess(ds.length_baseline_accuracy(data), 0.6)

    def test_start_survives_save_and_load(self):
        data = ds.build_dataset(self.BARCODES, MODEL, K, self.cfg())
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.csv")
            ds.save_dataset(path, data)
            back = ds.load_dataset(path)
        np.testing.assert_array_equal(back["start"], data["start"])

    def test_old_files_without_start_still_load(self):
        data = ds.build_dataset(SEQS, MODEL, K, small_cfg())
        self.assertTrue((data["start"] == -1).all())

    def test_bad_settings(self):
        with self.assertRaises(ValueError):
            ds.build_dataset(self.BARCODES, MODEL, K, self.cfg(read_bases=9))      # shorter than barcode
        with self.assertRaises(ValueError):
            ds.build_dataset(self.BARCODES, MODEL, K, self.cfg(barcode_length=8))   # wrong length
        with self.assertRaises(ValueError):
            ds.build_dataset(self.BARCODES, MODEL, K, self.cfg(read_bases=2, barcode_length=1))


class TestResample(unittest.TestCase):
    def test_length_and_endpoints(self):
        out = ds.resample(np.arange(10.0), 25)
        self.assertEqual(len(out), 25)
        self.assertAlmostEqual(out[0], 0.0)
        self.assertAlmostEqual(out[-1], 9.0)

    def test_too_short(self):
        with self.assertRaises(ValueError):
            ds.resample([1.0], 10)


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.data = ds.build_dataset(SEQS, MODEL, K, small_cfg())

    def test_shapes_and_labels(self):
        self.assertEqual(self.data["X"].shape, (60, 64))
        self.assertEqual(self.data["X"].dtype, np.float32)
        self.assertEqual(np.bincount(self.data["y"]).tolist(), [20, 20, 20])

    def test_reads_are_normalized(self):
        # zscore is applied before resampling, so means stay close to 0
        self.assertLess(abs(self.data["X"].mean()), 0.2)

    def test_split_is_stratified_and_disjoint(self):
        d = self.data
        parts = [set(d[n].tolist()) for n in ("train_idx", "val_idx", "test_idx")]
        self.assertEqual(sum(len(p) for p in parts), 60)
        self.assertEqual(len(parts[0] | parts[1] | parts[2]), 60)
        for name in ("train_idx", "val_idx", "test_idx"):
            counts = np.bincount(d["y"][d[name]], minlength=3)
            self.assertEqual(len(set(counts.tolist())), 1)     # equal per class

    def test_same_seed_same_data(self):
        again = ds.build_dataset(SEQS, MODEL, K, small_cfg())
        np.testing.assert_array_equal(self.data["X"], again["X"])
        other = ds.build_dataset(SEQS, MODEL, K, small_cfg(seed=2))
        self.assertFalse(np.array_equal(self.data["X"], other["X"]))

    def test_classes_differ_more_than_noise_alone(self):
        d = self.data
        means = [d["X"][d["y"] == c].mean(axis=0) for c in range(3)]
        self.assertGreater(np.abs(means[0] - means[1]).mean(), 0.1)

    def test_length_is_not_a_shortcut(self):
        data = ds.build_dataset(SEQS, MODEL, K, small_cfg(reads_per_class=100))
        self.assertLess(ds.length_baseline_accuracy(data), 0.6)   # chance is 0.33

    def test_length_shortcut_detected_when_lengths_differ(self):
        seqs = ["ACGTACGTAC", "ACGTACGTACGTACGTACGTACGTACGT"]
        data = ds.build_dataset(seqs, MODEL, K, small_cfg(reads_per_class=40))
        self.assertGreater(ds.length_baseline_accuracy(data), 0.95)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            ds.build_dataset(["ACGTACGT"], MODEL, K, small_cfg())
        with self.assertRaises(ValueError):
            ds.build_dataset(["ACGTACGT", "ACGTACGT"], MODEL, K, small_cfg())
        with self.assertRaises(ValueError):
            ds.build_dataset(SEQS, MODEL, K, small_cfg(dwell="nope"))
        with self.assertRaises(ValueError):
            ds.build_dataset(SEQS, MODEL, K, small_cfg(val_fraction=0.6, test_fraction=0.5))

    def test_constant_dwell_baseline(self):
        data = ds.build_dataset(SEQS, MODEL, K, small_cfg(dwell="constant"))
        self.assertTrue(np.isfinite(data["X"]).all())


class TestSaveLoad(unittest.TestCase):
    def test_round_trip(self):
        data = ds.build_dataset(SEQS, MODEL, K, small_cfg())
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.csv")
            ds.save_dataset(path, data)
            back = ds.load_dataset(path)
        np.testing.assert_array_equal(back["X"], data["X"])
        np.testing.assert_array_equal(back["test_idx"], data["test_idx"])
        self.assertEqual(back["sequences"], SEQS)
        self.assertEqual(back["config"]["length"], 64)
        self.assertEqual(back["k"], K)

    def test_saved_as_two_readable_text_files(self):
        data = ds.build_dataset(SEQS, MODEL, K, small_cfg())
        with tempfile.TemporaryDirectory() as d:
            ds.save_dataset(os.path.join(d, "sub", "x"), data)       # no ending, new folder
            self.assertEqual(sorted(os.listdir(os.path.join(d, "sub"))), ["x.csv", "x.json"])
            with open(os.path.join(d, "sub", "x.csv")) as fh:
                header = fh.readline().strip().split(",")
                first = fh.readline().strip().split(",")
            with open(os.path.join(d, "sub", "x.json")) as fh:
                info = json.load(fh)
        self.assertEqual(header[:6], ["read", "label", "split", "order", "raw_length", "start"])
        self.assertEqual(len(header), 6 + 64)
        self.assertIn(first[2], ("train", "val", "test"))
        self.assertEqual(info["sequences"], SEQS)
        self.assertEqual(info["k"], K)

    def test_split_order_and_every_array_survive(self):
        data = ds.build_dataset(SEQS, MODEL, K, small_cfg())
        with tempfile.TemporaryDirectory() as d:
            ds.save_dataset(os.path.join(d, "x.csv"), data)
            back = ds.load_dataset(os.path.join(d, "x.json"))       # either ending finds both
        for key in ("X", "y", "raw_length", "start", "train_idx", "val_idx", "test_idx"):
            np.testing.assert_array_equal(back[key], data[key], err_msg=key)
        self.assertEqual(back["config"], json.loads(json.dumps(data["config"])))   # JSON turns tuples into lists

    def test_other_endings_and_foreign_csv_rejected(self):
        data = ds.build_dataset(SEQS, MODEL, K, small_cfg())
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                ds.save_dataset(os.path.join(d, "x.pkl"), data)
            with open(os.path.join(d, "y.csv"), "w") as fh:
                fh.write("a,b\n1,2\n")
            with self.assertRaises(ValueError):
                ds.load_dataset(os.path.join(d, "y.csv"))

    def test_summary_mentions_chance(self):
        data = ds.build_dataset(SEQS, MODEL, K, small_cfg())
        self.assertIn("chance 0.33", ds.summarize(data))


if __name__ == "__main__":
    unittest.main()
