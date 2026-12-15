"""Check weight weakening and evaluation-only hidden preactivation noise."""

import csv
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.abac import recall, train_ab, train_epoch
from src.conditions import summarize_conditions, sweep_conditions
from src.decay_noise import make_retrieval_noise, weaken_checkpoint
from src.hopfield import Hopfield, sigmoid
from src.perturbation import DAMAGE_SCOPES
from src.recall_evaluation import evaluate_ab_recall


class DecayNoiseTests(unittest.TestCase):
    """Verify update arithmetic, controls, and independence of evaluation state."""

    def test_selected_weights_and_biases(self):
        """Weakening scales only selected matrices and preserves recurrent constraints."""
        source = train_ab(n_pairs=2, n_hidden=4, epochs_ab=2)
        before = pickle.dumps(source)
        for scope in DAMAGE_SCOPES:
            branch = weaken_checkpoint(source, 0.8, scope)
            for name, original, changed in (
                ("encoder", source.net.W, branch.net.W),
                ("decoder", source.net.W_out, branch.net.W_out),
                ("recurrent", source.net.hopfield.W_R, branch.net.hopfield.W_R)):
                np.testing.assert_array_equal(changed, original * (0.8 if scope in (name, "all") else 1))
            np.testing.assert_array_equal(branch.net.b, source.net.b)
            np.testing.assert_array_equal(branch.net.b_out, source.net.b_out)
            np.testing.assert_array_equal(branch.net.hopfield.W_R, branch.net.hopfield.W_R.T)
            np.testing.assert_array_equal(np.diag(branch.net.hopfield.W_R), 0)
            self.assertEqual(branch.history, source.history)
            self.assertEqual(branch.rng.bit_generator.state, source.rng.bit_generator.state)
        self.assertEqual(pickle.dumps(source), before)

    def test_noise_locations_match_manual_async_updates(self):
        """Initialization and every asynchronous update receive their own additive field noise."""
        hopfield = Hopfield(2, steps=2)
        hopfield.W_R[:] = [[0, 0.7], [0.7, 0]]
        drive = np.array([[0.1, -0.2], [0.3, 0.4]])
        noise = np.array([[[0.2, -0.3], [0.4, 0.5], [-0.6, 0.7]],
                          [[0.8, 0.9], [-0.1, 0.2], [0.3, -0.4]]])
        expected = sigmoid(drive + noise[:, 0])
        for sweep in range(2):
            for neuron in range(2):
                expected[:, neuron] = sigmoid(drive[:, neuron] + expected @ hopfield.W_R[:, neuron]
                                               + noise[:, sweep + 1, neuron])
        np.testing.assert_array_equal(hopfield.forward(drive, retrieval_noise=noise), expected)
        # A single probe uses the corresponding slice, not a new sample.
        np.testing.assert_array_equal(hopfield.forward(drive[1], retrieval_noise=noise[1]), expected[1])

    def test_zero_sweeps_initialization_only(self):
        """A feedforward hidden layer receives one initialization sample per probe/neuron."""
        hopfield = Hopfield(3, steps=0)
        drive = np.ones((2, 3))
        noise = make_retrieval_noise(2, 3, 0, 0.2, 7)
        self.assertEqual(noise.shape, (2, 1, 3))
        np.testing.assert_array_equal(hopfield.forward(drive, retrieval_noise=noise),
                                      sigmoid(drive + noise[:, 0]))

    def test_baseline_control_is_exact(self):
        """Scale one and SD zero reproduce complete baseline outputs for both gating modes."""
        for mode in ("readout", "recurrent"):
            for steps in (0, 2):
                source = train_ab(n_pairs=2, n_hidden=4, epochs_ab=2,
                                  hopfield_steps=steps, kwta_mode=mode)
                branch = weaken_checkpoint(source, 1)
                self.assertEqual(pickle.dumps(source), pickle.dumps(branch))
                noise = make_retrieval_noise(2, 4, steps, 0)
                for k in (1, 4):
                    np.testing.assert_array_equal(
                        source.net.forward(source.task.probe("AB"), retrieval_k=k),
                        branch.net.forward(branch.task.probe("AB"), retrieval_k=k, retrieval_noise=noise))

    def test_sampling_units_seeds_and_sd(self):
        """Noise has absolute preactivation SD and reproducible independent replicate streams."""
        noise = make_retrieval_noise(10000, 4, 2, 0.2, 42, 3, 1)
        np.testing.assert_array_equal(noise, make_retrieval_noise(10000, 4, 2, 0.2, 42, 3, 1))
        np.testing.assert_array_equal(2 * noise, make_retrieval_noise(10000, 4, 2, 0.4, 42, 3, 1))
        self.assertAlmostEqual(float(noise.std()), 0.2, delta=0.002)
        self.assertFalse(np.array_equal(noise, make_retrieval_noise(10000, 4, 2, 0.2, 42, 3, 2)))

    def test_grid_reuses_noise_and_never_trains_ac(self):
        """All k and scale values share fixed samples; branches and condition order remain independent."""
        settings = dict(seeds=(3,), sparsities=(0.5,), hopfield_steps=(2,),
                        n_pairs=2, n_hidden=4, epochs_ab=2, epochs_ac=5,
                        retrieval_ks=(1, 4), noise_seed=42)
        samples = []
        endpoints = []

        def capture_noise(*args, **kwargs):
            """Keep generated noise to check both call count and later immutability."""
            noise = make_retrieval_noise(*args, **kwargs)
            samples.append((noise, noise.copy()))
            return noise

        def capture_endpoint(*args, **kwargs):
            """Keep weakened branches to ensure retrieval leaves them unchanged."""
            endpoint = weaken_checkpoint(*args, **kwargs)
            endpoints.append((endpoint, pickle.dumps(endpoint)))
            return endpoint

        with patch("src.conditions.make_retrieval_noise", side_effect=capture_noise) as sampling, \
             patch("src.conditions.weaken_checkpoint", side_effect=capture_endpoint), \
             patch("src.abac.train_epoch", wraps=train_epoch) as training:
            rows = list(sweep_conditions(conditions=("baseline", "decay_noise"), **settings))
        self.assertEqual(sampling.call_count, 2)  # One per SD, outside k and scale loops.
        self.assertEqual([call.args[2] for call in training.call_args_list], ["AB", "AB"])
        self.assertEqual(len(rows), 10)
        for sample, before in samples:
            np.testing.assert_array_equal(sample, before)
        for endpoint, before in endpoints:
            self.assertEqual(pickle.dumps(endpoint), before)
        for row in rows:
            self.assertFalse(row["c_learned"])
            self.assertFalse(row["biases_scaled"])
            self.assertEqual(row["epochs_ac"], 0)
        controls = [row for row in rows if row["condition"] == "decay_noise"
                    and row["weight_scale"] == 1 and row["noise_sd"] == 0]
        for baseline, control in zip(rows[:2], controls):
            self.assertEqual(baseline["ab_recall"], control["ab_recall"])
            self.assertEqual(baseline["mean_hidden"], control["mean_hidden"])
        reverse = list(sweep_conditions(conditions=("decay_noise", "baseline"),
                                      **dict(settings, retrieval_ks=(4, 1))))
        key = lambda row: (row["condition"], row["weight_scale"], row["noise_sd"], row["retrieval_k"])
        self.assertEqual(sorted(rows, key=key), sorted(reverse, key=key))
        self.assertEqual(len(summarize_conditions(rows)), 10)

    def test_evaluation_noise_cannot_change_training(self):
        """Noisy evaluation leaves all state intact and subsequent learning remains identical."""
        source = train_ab(n_pairs=2, n_hidden=4, epochs_ab=2)
        twin = source.copy()
        before = pickle.dumps(source)
        noise = make_retrieval_noise(2, 4, 3, 0.2)
        detailed = evaluate_ab_recall(source.net, source.task, ac_epochs=0, retrieval_noise=noise)
        self.assertEqual(np.mean([row["legacy_correct"] for row in detailed]),
                         recall(source.net, source.task, "AB", retrieval_noise=noise))
        self.assertEqual(pickle.dumps(source), before)
        with self.assertRaises(ValueError):
            source.net.hopfield.forward(source.net.encode(source.task.probe("AB")),
                                        return_cache=True, retrieval_noise=noise)
        for checkpoint in (source, twin):
            train_epoch(checkpoint.net, checkpoint.task, "AB", checkpoint.rng)
        self.assertEqual(pickle.dumps(source), pickle.dumps(twin))

    def test_cli_saves_all_settings(self):
        """CSV retains weakening, noise, scope, bias choice, seeds, and C-learning metadata."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "decay.csv"
            completed = subprocess.run(
                [sys.executable, "-m", "src.sweep", "--conditions", "decay_noise", "--targets", "none",
                 "--seeds", "3", "--sparsities", "0.5", "--hopfield-steps", "0", "--hidden", "4",
                 "--pairs", "2", "--epochs-ab", "2", "--epochs-ac", "0", "--noise-seed", "42",
                 "--damage-scope", "encoder", "--retrieval-ks", "1", "4", "--output", str(output)],
                capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 8)
            self.assertEqual({(row["weight_scale"], row["noise_sd"]) for row in rows},
                             {("1.0", "0.0"), ("0.9", "0.0"), ("1.0", "0.1"), ("0.9", "0.1")})
            for row in rows:
                self.assertEqual(row["weight_scope"], "encoder")
                self.assertEqual(row["biases_scaled"], "False")
                self.assertEqual(row["noise_seed"], "42")
                self.assertEqual(row["noise_replicate"], "0")
                self.assertEqual(row["noise_units"], "hidden_preactivation")
                self.assertEqual(row["c_learned"], "False")

    def test_invalid_inputs(self):
        """Reject invalid weakening factors, noise SDs, shapes, and seeds."""
        source = train_ab(n_pairs=2, n_hidden=4, epochs_ab=1)
        for scale in (-1, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                weaken_checkpoint(source, scale)
        for kwargs in ({"noise_sd": -1}, {"noise_sd": np.inf}, {"noise_sd": np.nan},
                       {"noise_seed": -1}, {"replicate": True}):
            with self.assertRaises(ValueError):
                make_retrieval_noise(2, 4, 3, **kwargs)
        for noise in (np.zeros((2, 4)), np.full((2, 4, 4), np.nan)):
            with self.assertRaises(ValueError):
                source.net.forward(source.task.probe("AB"), retrieval_noise=noise)
