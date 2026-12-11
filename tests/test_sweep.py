"""Tests for sweep.py (the results bookkeeping; no training is run)."""
import os
import tempfile
import unittest

import sweep


def row(condition, seed, method, accuracy, reads=200, epochs=30):
    return {"condition": condition, "seed": seed, "method": method,
            "accuracy": accuracy, "chance": 0.2, "seconds": 1.0, "reads": reads,
            "epochs": epochs}


class TestSummarize(unittest.TestCase):
    def test_mean_and_sample_sd_over_seeds(self):
        table = sweep.summarize([row("a", 0, "dtw", 0.5), row("a", 1, "dtw", 0.7),
                                 row("a", 2, "dtw", 0.6)])
        self.assertEqual(len(table), 1)
        self.assertEqual(table[0]["n"], 3)
        self.assertAlmostEqual(table[0]["mean"], 0.6)
        self.assertAlmostEqual(table[0]["sd"], 0.1)
        self.assertAlmostEqual(table[0]["min"], 0.5)
        self.assertAlmostEqual(table[0]["max"], 0.7)

    def test_groups_by_condition_and_method(self):
        table = sweep.summarize([row("a", 0, "dtw", 0.5), row("a", 0, "cnn1d", 0.9),
                                 row("b", 0, "dtw", 0.1)])
        self.assertEqual([(t["condition"], t["method"]) for t in table],
                         [("a", "dtw"), ("a", "cnn1d"), ("b", "dtw")])

    def test_single_run_has_zero_sd(self):
        self.assertEqual(sweep.summarize([row("a", 0, "dtw", 0.5)])[0]["sd"], 0.0)

    def test_table_is_markdown_in_percent(self):
        text = sweep.format_table(sweep.summarize([row("a", 0, "cnn1d", 0.95)]))
        self.assertIn("| a | 1D CNN | 95.0 ± 0.0 % |", text)
        self.assertTrue(text.startswith("| Condition"))


class TestResultsFile(unittest.TestCase):
    def test_round_trip_and_append(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "r.csv")
            self.assertEqual(sweep.read_rows(path), [])
            sweep.append_row(path, row("a", 0, "dtw", 0.5))
            sweep.append_row(path, row("a", 1, "dtw", 0.75))
            rows = sweep.read_rows(path)
            self.assertEqual([(r["seed"], r["accuracy"]) for r in rows], [(0, 0.5), (1, 0.75)])
            self.assertEqual((rows[0]["reads"], rows[0]["epochs"]), (200, 30))


class TestRetireOldFormat(unittest.TestCase):
    def test_old_file_is_moved_aside_and_current_file_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "r.csv")
            with open(path, "w") as fh:
                fh.write("condition,seed,method,accuracy,chance,seconds\nplain,0,dtw,1.0,0.2,0.3\n")
            self.assertTrue(sweep.retire_old_format(path))
            self.assertFalse(os.path.exists(path))
            self.assertTrue(os.path.exists(path + ".old"))
            sweep.append_row(path, row("a", 0, "dtw", 0.5))
            self.assertFalse(sweep.retire_old_format(path))
            self.assertEqual(len(sweep.read_rows(path)), 1)

    def test_missing_file_is_fine(self):
        self.assertFalse(sweep.retire_old_format("/nonexistent/none.csv"))


class TestMatchingRows(unittest.TestCase):
    def test_runs_with_other_settings_are_ignored(self):
        rows = [row("a", 0, "cnn1d", 0.2, reads=20, epochs=2),      # quick test
                row("a", 1, "cnn1d", 0.9), row("a", 1, "dtw", 0.8),
                row("a", 2, "cnn1d", 0.7, epochs=10),
                row("b", 1, "dtw", 0.5)]                            # not in this sweep
        kept = sweep.matching_rows(rows, {"a": 200}, 30)
        self.assertEqual([(r["seed"], r["method"]) for r in kept], [(1, "cnn1d"), (1, "dtw")])

    def test_dtw_does_not_depend_on_epochs(self):
        kept = sweep.matching_rows([row("a", 0, "dtw", 0.8, epochs=2)], {"a": 200}, 30)
        self.assertEqual(len(kept), 1)

    def test_rows_from_older_files_without_settings_are_ignored(self):
        old = row("a", 0, "dtw", 0.8, reads=None, epochs=None)
        self.assertEqual(sweep.matching_rows([old], {"a": 200}, 30), [])


class TestPlan(unittest.TestCase):
    def test_conditions_and_reads_sweep(self):
        plan = sweep.build_plan(["plain"], 200, [50, 100], "barcode30")
        self.assertEqual([(n, r) for n, _o, r in plan],
                         [("plain", 200), ("barcode30@50reads", 50), ("barcode30@100reads", 100)])

    def test_length_sweep_changes_read_bases_or_sequence_length(self):
        plan = sweep.build_plan([], 200, [], "barcode30", [30, 120], "barcode30")
        self.assertEqual([(n, o["read_bases"]) for n, o, _r in plan],
                         [("barcode30@30bases", 30), ("barcode30@120bases", 120)])
        self.assertEqual(plan[0][1]["barcode_length"], 30)         # the barcode keeps its size
        plain = sweep.build_plan([], 200, [], "barcode30", [90], "plain")
        self.assertEqual(plain[0][1], {"seq_length": 90})

    def test_keep_resolution_scales_the_resampled_length(self):
        fixed = sweep.length_options("barcode30", 120)
        scaled = sweep.length_options("barcode30", 120, keep_resolution=True)
        self.assertNotIn("length", fixed)
        self.assertEqual(scaled["length"], 512)                    # 256 points per 60 bases
        plan = sweep.build_plan([], 200, [], "barcode30", [60], "barcode30", True)
        self.assertEqual(plan[0][0], "barcode30@60bases-fullres")

    def test_flatten_condition_is_cnn_only_on_barcode_data(self):
        options = sweep.CONDITIONS["barcode30_flatten"]
        self.assertEqual(options["barcode_length"], sweep.CONDITIONS["barcode30"]["barcode_length"])
        self.assertEqual(sweep.result_names("dtw", options), ())
        self.assertEqual(sweep.result_names("cnn1d", options), ("cnn1d",))

    def test_unknown_condition_rejected(self):
        with self.assertRaises(ValueError):
            sweep.build_plan(["nope"], 200, [], "barcode30")
        with self.assertRaises(ValueError):
            sweep.build_plan(["plain"], 200, [10], "nope")

    def test_each_method_gives_one_result_row(self):
        self.assertEqual(sweep.result_names("dtw", {}), ("dtw",))
        self.assertEqual(sweep.result_names("dtw", {"barcode_length": 30}), ("dtw",))
        self.assertEqual(sweep.result_names("cnn1d", {}), ("cnn1d",))


if __name__ == "__main__":
    unittest.main()
