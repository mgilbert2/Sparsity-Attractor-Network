"""Check retrieval inhibition on frozen networks without changing training state."""

import pickle
import unittest
from unittest.mock import patch

import numpy as np

from src.abac import recall, train_ab, train_phase
from src.hopfield import sigmoid
from src.sparsity import k_winners_take_all


def explicit_hidden_state(net, inputs, k):
    """Apply the model equations with gates at the requested retrieval locations."""
    drive = net.encode(inputs)
    state = sigmoid(drive)
    if net.kwta_mode == "recurrent":
        state = k_winners_take_all(state, k)
    for _ in range(net.hopfield.steps):
        for neuron in range(net.W.shape[1]):
            field = drive[..., neuron] + state @ net.hopfield.W_R[:, neuron]
            state[..., neuron] = sigmoid(field)
        if net.kwta_mode == "recurrent":
            state = k_winners_take_all(state, k)
    if net.kwta_mode == "readout":
        state = k_winners_take_all(state, k)
    return state


class RetrievalTests(unittest.TestCase):
    """Separate retrieval gates from the winner count used for learning."""

    def test_default_and_overrides_match_explicit_dynamics(self):
        """Both modes must keep their gate timing for vectors, batches, and zero sweeps."""
        for mode in ("readout", "recurrent"):
            for steps in (0, 3):
                for fraction in (0.5, 1.0):
                    with self.subTest(mode=mode, steps=steps, fraction=fraction):
                        checkpoint = train_ab(
                            n_pairs=3, n_hidden=6, epochs_ab=2, seed=4,
                            sparsity=fraction, hopfield_steps=steps, kwta_mode=mode)
                        net, task = checkpoint.net, checkpoint.task
                        for list_name in ("AB", "AC"):
                            probes = task.probe(list_name)
                            default = explicit_hidden_state(net, probes, net.k)
                            np.testing.assert_array_equal(net.hidden_state(probes), default)
                            np.testing.assert_array_equal(
                                net.hidden_state(probes, retrieval_k=None), default)
                            np.testing.assert_array_equal(net.forward(probes), net.decode(default))
                            self.assertEqual(recall(net, task, list_name),
                                             recall(net, task, list_name, retrieval_k=net.k))
                            for retrieval_k in (1, 2, np.int64(4), 6):
                                expected = explicit_hidden_state(net, probes, retrieval_k)
                                hidden = net.hidden_state(probes, retrieval_k=retrieval_k)
                                np.testing.assert_array_equal(hidden, expected)
                                np.testing.assert_array_equal(
                                    np.count_nonzero(hidden, axis=-1), retrieval_k)
                                output = net.forward(probes, retrieval_k=retrieval_k)
                                np.testing.assert_array_equal(output, net.decode(expected))
                                single_outputs = np.stack([
                                    net.forward(probe, retrieval_k=retrieval_k) for probe in probes])
                                np.testing.assert_allclose(output, single_outputs, atol=1e-12)
                                # Check that scoring uses the overridden code for either list.
                                candidates = np.vstack([task.B, task.C])
                                associates = output[:, task.layout.bc]
                                distances = ((associates[:, None] - candidates) ** 2).sum(-1)
                                correct = np.arange(task.n_pairs)
                                if list_name == "AC":
                                    correct += task.n_pairs
                                expected_score = float((distances.argmin(1) == correct).mean())
                                self.assertEqual(
                                    recall(net, task, list_name, retrieval_k=retrieval_k),
                                    expected_score)
                        self.assertEqual(net.k, round(fraction * 6))

    def test_frozen_checkpoint_is_unchanged_even_when_evaluation_fails(self):
        """Evaluation must preserve every checkpoint field and the default outputs."""
        for mode in ("readout", "recurrent"):
            with self.subTest(mode=mode):
                checkpoint = train_ab(n_pairs=3, n_hidden=6, epochs_ab=3,
                                      sparsity=0.5, kwta_mode=mode, hidden_target=0.1)
                net, task = checkpoint.net, checkpoint.task
                parameters = (net.W, net.b, net.W_out, net.b_out, net.hopfield.W_R)
                for parameter in parameters:
                    parameter.setflags(write=False)
                before = pickle.dumps(checkpoint)
                default = net.forward(task.probe("AB"))
                default_score = recall(net, task, "AB")
                # A frozen evaluation must neither update weights nor retrain for each k.
                with patch.object(net, "train_step", side_effect=AssertionError("retraining")):
                    for retrieval_k in (1, 2, 6, 3, 1):
                        for list_name in ("AB", "AC"):
                            recall(net, task, list_name, retrieval_k=retrieval_k)
                    with patch.object(net, "decode", side_effect=RuntimeError("decoder failed")):
                        with self.assertRaisesRegex(RuntimeError, "decoder failed"):
                            recall(net, task, "AB", retrieval_k=1)
                    for invalid_k in (0, -1, 7, 1.5, 6.0, np.nan, np.inf, "2"):
                        with self.subTest(k=invalid_k), self.assertRaises(ValueError):
                            recall(net, task, "AB", retrieval_k=invalid_k)
                # Serialization compares weights, all settings, task data, history, and RNG.
                self.assertEqual(pickle.dumps(checkpoint), before)
                for actual, original in zip(
                        (net.W, net.b, net.W_out, net.b_out, net.hopfield.W_R), parameters):
                    self.assertIs(actual, original)
                    self.assertFalse(actual.flags.writeable)
                np.testing.assert_array_equal(net.forward(task.probe("AB")), default)
                self.assertEqual(recall(net, task, "AB"), default_score)

    def test_retrieval_does_not_change_later_training(self):
        """AC training must use stored k and the same shuffle after retrieval overrides."""
        for mode in ("readout", "recurrent"):
            with self.subTest(mode=mode):
                checkpoint = train_ab(n_pairs=3, n_hidden=6, epochs_ab=3,
                                      sparsity=0.5, kwta_mode=mode)
                evaluated = checkpoint.copy()
                control = checkpoint.copy()
                for retrieval_k in (1, 2, 6):
                    recall(evaluated.net, evaluated.task, "AB", retrieval_k=retrieval_k)
                train_phase(evaluated, "AC", 2)
                train_phase(control, "AC", 2)
                self.assertEqual(pickle.dumps(evaluated), pickle.dumps(control))


if __name__ == "__main__":
    unittest.main()
