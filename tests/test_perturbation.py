"""Verify damage, branch isolation, and matched retrieval experiments."""

import csv
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.abac import run, train_ab, train_epoch
from src.conditions import sweep_conditions
from src.perturbation import DAMAGE_SCOPES, damage_checkpoint


class PerturbationTests(unittest.TestCase):
    """Check the scientific controls using complete checkpoint states."""

    def setUp(self):
        """Learn a small common AB endpoint."""
        self.checkpoint = train_ab(n_pairs=2, n_hidden=5, epochs_ab=2, seed=3)

    def test_scopes_and_independent_randomness(self):
        """Only selected matrices change; biases, task, history, and RNG stay fixed."""
        source = self.checkpoint
        before = pickle.dumps(source)
        for scope in DAMAGE_SCOPES:
            branch = damage_checkpoint(source, 0.4, scope, 9, 3, 2)
            repeated = damage_checkpoint(source, 0.4, scope, 9, 3, 2)
            self.assertEqual(pickle.dumps(branch), pickle.dumps(repeated))
            for name, original, changed in (
                ("encoder", source.net.W, branch.net.W),
                ("decoder", source.net.W_out, branch.net.W_out),
                ("recurrent", source.net.hopfield.W_R, branch.net.hopfield.W_R)):
                self.assertEqual(np.array_equal(original, changed), scope not in (name, "all"))
            np.testing.assert_array_equal(branch.net.b, source.net.b)
            np.testing.assert_array_equal(branch.net.b_out, source.net.b_out)
            np.testing.assert_array_equal(branch.net.hopfield.W_R, branch.net.hopfield.W_R.T)
            np.testing.assert_array_equal(np.diag(branch.net.hopfield.W_R), 0)
            self.assertEqual(branch.rng.bit_generator.state, source.rng.bit_generator.state)
            self.assertEqual(branch.history, source.history)
            self.assertEqual(pickle.dumps(source), before)
        first = damage_checkpoint(source, replicate=0)
        second = damage_checkpoint(source, replicate=1)
        self.assertFalse(np.array_equal(first.net.W, second.net.W))

    def test_matrix_rms_scaling(self):
        """Scaling pre-damage weights scales the identical sampled damage."""
        scaled = self.checkpoint.copy()
        for weights in (scaled.net.W, scaled.net.W_out, scaled.net.hopfield.W_R):
            weights *= 7
        first = damage_checkpoint(self.checkpoint, magnitude=0.3)
        second = damage_checkpoint(scaled, magnitude=0.3)
        for actual, expected in ((second.net.W, first.net.W),
                                 (second.net.W_out, first.net.W_out),
                                 (second.net.hopfield.W_R, first.net.hopfield.W_R)):
            np.testing.assert_allclose(actual, 7 * expected, rtol=1e-14, atol=1e-14)

    def test_zero_damage_and_no_ac_training(self):
        """Zero damage is bitwise baseline and perturbation never trains AC."""
        branch = damage_checkpoint(self.checkpoint, magnitude=0)
        self.assertEqual(pickle.dumps(branch.net), pickle.dumps(self.checkpoint.net))
        with patch("src.abac.train_epoch", wraps=train_epoch) as training:
            run(n_pairs=2, n_hidden=5, epochs_ab=2, epochs_ac=9,
                condition="perturbation", damage_magnitude=0.5)
        self.assertEqual([call.args[2] for call in training.call_args_list], ["AB", "AB"])
        rows = list(sweep_conditions(conditions=("baseline", "perturbation"),
                    seeds=(3,), sparsities=(1.,), n_pairs=2, n_hidden=5,
                    epochs_ab=2, epochs_ac=0, retrieval_ks=(None, 1, 5), damage_magnitude=0))
        for baseline, damaged in zip(rows[:3], rows[3:]):
            for metric in ("ab_recall", "mean_hidden", "fraction_above_half"):
                self.assertEqual(baseline[metric], damaged[metric])
            self.assertFalse(damaged["c_learned"])
            self.assertEqual(damaged["epochs_ac"], 0)

    def test_damage_reused_across_retrieval_and_condition_order(self):
        """Retrieval never redraws damage, and condition ordering cannot change rows."""
        settings = dict(seeds=(3,), sparsities=(1.,), n_pairs=2, n_hidden=5,
                        epochs_ab=2, epochs_ac=1, retrieval_ks=(1, 5), damage_replicates=2)
        endpoints = []

        def capture(*args, **kwargs):
            """Save each damaged endpoint before retrieval to detect mutation."""
            branch = damage_checkpoint(*args, **kwargs)
            endpoints.append((branch, pickle.dumps(branch)))
            return branch

        with patch("src.conditions.damage_checkpoint", side_effect=capture) as damage:
            rows = list(sweep_conditions(conditions=("baseline", "interference", "perturbation"), **settings))
        self.assertEqual(damage.call_count, 2)
        for endpoint, before in endpoints:
            self.assertEqual(pickle.dumps(endpoint), before)
        reverse = list(sweep_conditions(conditions=("perturbation", "interference", "baseline"), **settings))
        key = lambda row: (row["condition"], row["damage_replicate"] or 0, row["retrieval_k"])
        self.assertEqual(sorted(rows, key=key), sorted(reverse, key=key))

    def test_invalid_damage(self):
        """Reject invalid scales, scopes, and random-stream identifiers."""
        for kwargs in ({"magnitude": -1}, {"magnitude": np.nan}, {"magnitude": np.inf},
                       {"scope": "bias"}, {"damage_seed": -1}, {"replicate": 0.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                damage_checkpoint(self.checkpoint, **kwargs)

    def test_cli_saves_damage_metadata(self):
        """Persist every damage replicate and retrieval test with actual C-learning status."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "protocols.csv"
            completed = subprocess.run(
                [sys.executable, "-m", "src.sweep", "--conditions", "baseline", "interference", "perturbation",
                 "--targets", "none", "--seeds", "3", "--sparsities", "1", "--hopfield-steps", "1",
                 "--hidden", "5", "--pairs", "2", "--epochs-ab", "2", "--epochs-ac", "1",
                 "--damage-seed", "42", "--damage-replicates", "2", "--retrieval-ks", "1", "5",
                 "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 8)
            for row in rows:
                self.assertEqual(row["c_learned"], str(row["condition"] == "interference"))
                self.assertEqual(row["test_context"], "context1")
                if row["condition"] == "perturbation":
                    self.assertEqual(row["damage_scope"], "all")
                    self.assertEqual(row["damage_magnitude"], "0.1")
                    self.assertEqual(row["damage_seed"], "42")
                    self.assertEqual(row["epochs_ac"], "0")
