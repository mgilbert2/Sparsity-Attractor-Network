"""Check the training protocols and matched baseline/interference comparisons."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.abac import run, train_ab, train_epoch, train_phase
from src.conditions import METRICS, summarize_conditions, sweep_conditions
from src.sweep import sweep


class ConditionTests(unittest.TestCase):
    """Ensure conditions differ only in whether AC training follows AB."""

    def test_conditions_copy_one_ab_checkpoint_per_seed(self):
        """Reversing conditions must still train AB once and copy its complete state."""
        checkpoints = []

        def record_checkpoint(**settings):
            """Keep the source AB checkpoint to inspect after all conditions run."""
            checkpoint = train_ab(**settings)
            checkpoints.append(checkpoint)
            return checkpoint

        with patch("src.conditions.train_ab", side_effect=record_checkpoint) as ab_training:
            with patch("src.conditions.train_phase", wraps=train_phase) as continuation:
                with patch("src.abac.train_epoch", wraps=train_epoch) as epochs:
                    rows = list(sweep_conditions(
                        conditions=("interference", "baseline"), sparsities=(0.5,),
                        seeds=(2, 3), hopfield_steps=(2,), n_pairs=3, n_hidden=6,
                        epochs_ab=3, epochs_ac=2))
        self.assertEqual(ab_training.call_count, 2)
        self.assertEqual([call.args[2] for call in epochs.call_args_list].count("AB"), 6)
        self.assertEqual(continuation.call_count, 2)
        for source, call in zip(checkpoints, continuation.call_args_list):
            branch = call.args[0]
            self.assertIsNot(branch.net, source.net)
            self.assertIsNot(branch.task, source.task)
            self.assertIsNot(branch.rng, source.rng)
            self.assertEqual([entry[0] for entry in source.history], ["AB"] * 3)
            np.testing.assert_array_equal(branch.task.probe("AB"), source.task.probe("AB"))
        baselines = [row for row in rows if row["condition"] == "baseline"]
        for source, row in zip(checkpoints, baselines):
            self.assertEqual(row["ab_recall"], source.history[-1][1])
            self.assertEqual(row["mean_hidden"], float(source.net.hidden_state(
                source.task.probe("AB")).mean()))

    def test_baseline_never_trains_ac(self):
        """A baseline run must stop at the AB endpoint even when AC epochs are set."""
        with patch("src.abac.train_epoch", wraps=train_epoch) as training:
            _, task, history = run(n_pairs=2, n_hidden=4, epochs_ab=2,
                                   epochs_ac=7, condition="baseline")
        self.assertEqual([call.args[2] for call in training.call_args_list], ["AB", "AB"])
        self.assertEqual([entry[0] for entry in history], ["AB", "AB"])
        probes = task.probe("AB")
        np.testing.assert_array_equal(probes[:, task.layout.bc], 0)
        np.testing.assert_array_equal(probes[:, task.layout.a], task.A)
        np.testing.assert_array_equal(probes[:, task.layout.l],
                                      np.tile(task.L["AB"], (task.n_pairs, 1)))

    def test_interference_starts_ac_from_identical_baseline_weights(self):
        """Matched conditions must share the complete trained AB state and cues."""
        settings = dict(n_pairs=2, n_hidden=4, epochs_ab=3, epochs_ac=2,
                        sparsity=0.5, hidden_target=0.1, seed=3)
        baseline, baseline_task, baseline_history = run(condition="baseline", **settings)
        ac_entry = []

        def record_training(net, task, list_name, rng, with_probes=True):
            """Capture the weights just before the first interference epoch."""
            if list_name == "AC" and not ac_entry:
                ac_entry.extend(parameter.copy() for parameter in
                                (net.W, net.b, net.W_out, net.b_out, net.hopfield.W_R))
            train_epoch(net, task, list_name, rng, with_probes)

        with patch("src.abac.train_epoch", side_effect=record_training) as training:
            _, interference_task, history = run(condition="interference", **settings)
        self.assertEqual([call.args[2] for call in training.call_args_list],
                         ["AB", "AB", "AB", "AC", "AC"])
        self.assertEqual(history[:3], baseline_history)
        for actual, expected in zip(ac_entry, (baseline.W, baseline.b, baseline.W_out,
                                               baseline.b_out, baseline.hopfield.W_R)):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(baseline_task.probe("AB"),
                                      interference_task.probe("AB"))
        self.assertFalse(np.array_equal(interference_task.L["AB"], interference_task.L["AC"]))

    def test_named_recall_matches_existing_sweep_endpoints(self):
        """Named scores must reproduce AB-before-AC and AB-after-AC results."""
        settings = dict(targets=(None, 0.1), seeds=(2,), hopfield_steps=(0, 2),
                        n_pairs=2, n_hidden=4, epochs_ab=3, epochs_ac=2)
        for fraction in (0.5, 1.0):
            original = list(sweep(sparsity=fraction, **settings))
            named = list(sweep_conditions(sparsities=(fraction,), **settings))
            lookup = {(row["hopfield_steps"], row["hidden_target"], row["condition"]): row
                      for row in named}
            for row in original:
                key = (row["hopfield_steps"], row["hidden_target"])
                baseline = lookup[*key, "baseline"]
                interference = lookup[*key, "interference"]
                self.assertEqual(baseline["ab_recall"], row["ab_after_ab"])
                self.assertEqual(interference["ab_recall"], row["ab_after_ac"])
                self.assertEqual(interference["ab_forgetting"], row["ab_forgetting"])
                self.assertEqual(baseline["epochs_ac"], 0)
                self.assertEqual(baseline["ab_forgetting"], 0)
                self.assertEqual(interference["epochs_ac"], 2)

    def test_activity_uses_ab_probes_at_each_conditions_endpoint(self):
        """Hidden activity must be measured before AC for baseline and after for interference."""
        for condition in ("baseline", "interference"):
            rows = list(sweep_conditions(conditions=(condition,), sparsities=(0.5,),
                                         seeds=(0,), hopfield_steps=(2,), n_pairs=2,
                                         n_hidden=4, epochs_ab=2, epochs_ac=2))
            net, task, _ = run(condition=condition, sparsity=0.5, seed=0,
                               hopfield_steps=2, n_pairs=2, n_hidden=4,
                               epochs_ab=2, epochs_ac=2)
            hidden = net.hidden_state(task.probe("AB"))
            self.assertEqual(rows[0]["mean_hidden"], float(hidden.mean()))
            self.assertEqual(rows[0]["fraction_above_half"], float((hidden > 0.5).mean()))

    def test_summary_separates_conditions_fractions_and_targets(self):
        """Distinct conditions and sparsity settings must never be pooled across seeds."""
        rows = list(sweep_conditions(sparsities=(0.5, 1.0), targets=(None, 0.1),
                                     seeds=(0, 1), hopfield_steps=(0,), n_pairs=2,
                                     n_hidden=4, epochs_ab=1, epochs_ac=1))
        for row in rows:
            for metric in METRICS:
                row[metric] = 0.25 if row["seed"] == 0 else 0.75
        summary = summarize_conditions(rows)
        self.assertEqual(len(summary), 8)
        for row in summary:
            self.assertEqual(row["n_seeds"], 2)
            self.assertAlmostEqual(row["ab_recall_mean"], 0.5)
            self.assertAlmostEqual(row["ab_recall_sd"], np.sqrt(0.125))

    def test_cli_saves_condition_grid_and_actual_training_epochs(self):
        """The CLI must save labeled rows and separate summaries for the full grid."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "conditions.csv"
            completed = subprocess.run(
                [sys.executable, "-m", "src.sweep", "--conditions", "baseline", "interference",
                 "--sparsities", "0.5", "1", "--targets", "none", "--seeds", "0",
                 "--hopfield-steps", "0", "--hidden", "4", "--pairs", "2",
                 "--epochs-ab", "1", "--epochs-ac", "1", "--output", str(output)],
                capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with output.open(newline="", encoding="utf-8") as handle:
                raw = list(csv.DictReader(handle))
            with output.with_name("conditions_summary.csv").open(
                    newline="", encoding="utf-8") as handle:
                summary = list(csv.DictReader(handle))
            self.assertEqual(len(raw), 4)
            self.assertEqual(len(summary), 4)
            self.assertEqual({(row["condition"], row["sparsity"]) for row in raw},
                             {("baseline", "0.5"), ("baseline", "1.0"),
                              ("interference", "0.5"), ("interference", "1.0")})
            for row in raw:
                self.assertEqual(row["test_list"], "AB")
                self.assertEqual(row["test_context"], "context1")
                self.assertEqual(row["epochs_ac"], "0" if row["condition"] == "baseline" else "1")

    def test_invalid_conditions_and_missing_interference_training(self):
        """Reject unknown or repeated protocols and interference without AC learning."""
        with self.assertRaises(ValueError):
            run(condition="unknown")
        with self.assertRaises(ValueError):
            run(condition="interference", epochs_ac=0)
        for conditions, ac_epochs in (((), 1), (("unknown",), 1),
                                       (("baseline", "baseline"), 1), (("interference",), 0)):
            with self.subTest(conditions=conditions, ac_epochs=ac_epochs):
                with self.assertRaises(ValueError):
                    list(sweep_conditions(conditions=conditions, epochs_ac=ac_epochs))

    def test_baseline_only_cli_accepts_zero_ac_epochs(self):
        """A baseline-only sweep must run without requiring a fictitious AC phase."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "baseline.csv"
            completed = subprocess.run(
                [sys.executable, "-m", "src.sweep", "--conditions", "baseline",
                 "--targets", "none", "--seeds", "0", "--hopfield-steps", "0",
                 "--hidden", "4", "--pairs", "2", "--epochs-ab", "1",
                 "--epochs-ac", "0", "--output", str(output)],
                capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["condition"], "baseline")
            self.assertEqual(rows[0]["epochs_ac"], "0")


if __name__ == "__main__":
    unittest.main()
