"""Checks for hard sparsity and its integration with Hopfield settling."""

import unittest

import numpy as np

from src.autoencoder import Autoencoder
from src.sparsity import k_winners_take_all, n_active
from src.sweep import sweep


class SparsityTests(unittest.TestCase):
    """Check retained positions, input validation, and measured experiment output."""

    def test_winners_and_mask_for_vectors_and_batches(self):
        """Retain the largest activations independently in each pattern."""
        activations = np.array([[0.2, 0.9, 0.5, 0.1], [0.8, 0.2, 0.7, 0.3]])
        original = activations.copy()
        expected = np.array([[0, 0.9, 0.5, 0], [0.8, 0, 0.7, 0]])
        sparse, mask = k_winners_take_all(activations, 2, return_mask=True)
        np.testing.assert_array_equal(sparse, expected)
        np.testing.assert_array_equal(mask, expected > 0)
        np.testing.assert_array_equal(activations, original)
        for row, wanted in zip(activations, expected):
            np.testing.assert_array_equal(k_winners_take_all(row, 2), wanted)

    def test_counts_and_invalid_controls(self):
        """Retained counts must stay valid, including fractions near zero."""
        self.assertEqual(n_active(40, 0.1), 4)
        self.assertEqual(n_active(40, 0), 1)
        self.assertEqual(n_active(40, 1), 40)
        for fraction in (-0.1, 1.1, np.nan, np.inf):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                n_active(40, fraction)
        for k in (0, 5, 1.5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                k_winners_take_all(np.ones(4), k)

    def test_gate_applies_after_settling(self):
        """The decoder must receive k winners while recurrent states stay continuous."""
        inputs = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        for steps in (0, 3):
            net = Autoencoder(3, 5, sparsity=0.4, hopfield_steps=steps,
                              kwta_mode="readout")
            settled = net.hopfield.forward(net.encode(inputs))
            self.assertTrue(np.all(settled > 0))
            code = net.hidden_state(inputs)
            np.testing.assert_array_equal((code > 0).sum(axis=-1), [2, 2])
            np.testing.assert_allclose(code, k_winners_take_all(settled, 2))
            np.testing.assert_allclose(net.forward(inputs), net.decode(code))

    def test_recurrent_gate_matches_explicit_sparse_sweeps(self):
        """Gate before recurrence and after every complete asynchronous sweep."""
        from src.hopfield import sigmoid

        net = Autoencoder(3, 5, sparsity=0.4, hopfield_steps=3)
        net.hopfield.W_R *= 8
        inputs = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        drive = net.encode(inputs)
        expected = k_winners_take_all(sigmoid(drive), net.k)
        for _ in range(net.hopfield.steps):
            for neuron in range(5):
                field = drive[..., neuron] + expected @ net.hopfield.W_R[:, neuron]
                expected[..., neuron] = sigmoid(field)
            expected = k_winners_take_all(expected, net.k)
        np.testing.assert_allclose(net.hidden_state(inputs), expected, atol=1e-12)
        legacy = k_winners_take_all(net.hopfield.forward(drive), net.k)
        self.assertGreater(np.max(np.abs(expected - legacy)), 1e-5)
        state, (_, updates) = net.hopfield.forward(drive, k=net.k, return_cache=True)
        self.assertEqual(sum(neuron is None for neuron, _, _ in updates), 4)
        np.testing.assert_array_equal((state > 0).sum(axis=-1), [2, 2])
        np.testing.assert_allclose(state, np.stack([
            net.hopfield.forward(row, k=net.k) for row in drive]), atol=1e-12)

    def test_modes_share_dense_and_feedforward_controls(self):
        """Moving inhibition must preserve dense and zero-recurrence training."""
        for steps, fraction in ((0, 0.4), (3, 1.0)):
            models = [Autoencoder(3, 5, sparsity=fraction, hopfield_steps=steps,
                                  kwta_mode=mode) for mode in ("readout", "recurrent")]
            inputs = np.array([1.0, 0.0, 1.0])
            for _ in range(3):
                np.testing.assert_array_equal(models[0].forward(inputs),
                                              models[1].forward(inputs))
                for net in models:
                    net.train_step(inputs, inputs)
            for name in ("W", "b", "W_out", "b_out"):
                np.testing.assert_array_equal(getattr(models[0], name),
                                              getattr(models[1], name))
            np.testing.assert_array_equal(models[0].hopfield.W_R, models[1].hopfield.W_R)

    def test_invalid_gate_mode(self):
        """Reject misspelled modes instead of silently running another model."""
        with self.assertRaises(ValueError):
            Autoencoder(3, 5, kwta_mode="unknown")

    def test_sweep_records_hard_sparsity_and_gated_activity(self):
        """Experiment metadata and activity must describe the code used for recall."""
        rows = list(sweep(targets=(None,), seeds=(0,), hopfield_steps=(2,),
                          n_pairs=2, n_hidden=5, epochs_ab=1, epochs_ac=1,
                          sparsity=0.4))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sparsity"], 0.4)
        self.assertEqual(rows[0]["k_active"], 2)
        self.assertLessEqual(rows[0]["mean_hidden"], 0.4)
        self.assertLessEqual(rows[0]["fraction_above_half"], 0.4)


if __name__ == "__main__":
    unittest.main()
