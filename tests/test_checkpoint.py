"""Check complete checkpoint copies and exact continuation of AB/AC training."""

import pickle
import unittest

import numpy as np

from src.abac import recall, run, train_ab, train_epoch, train_phase
from src.autoencoder import Autoencoder
from src.patterns import Layout, make_task


class CheckpointTests(unittest.TestCase):
    """Verify independent parameters, task data, configuration, and training RNG."""

    def test_copy_preserves_complete_state_without_sharing_mutable_data(self):
        """Changing any part of a branch must leave its source and sibling intact."""
        checkpoint = train_ab(n_pairs=3, n_hidden=6, lr=0.1, sparsity=0.5,
                              epochs_ab=3, with_probes=False, seed=5,
                              hopfield_steps=2, hidden_target=0.2,
                              sparsity_weight=0.7, kwta_mode="readout")
        branch = checkpoint.copy()
        sibling = checkpoint.copy()
        before = pickle.dumps(checkpoint)
        self.assertEqual(pickle.dumps(branch), before)
        self.assertIsNot(branch.net, checkpoint.net)
        self.assertIsNot(branch.net.hopfield, checkpoint.net.hopfield)
        self.assertIsNot(branch.task, checkpoint.task)
        self.assertIsNot(branch.rng.bit_generator, checkpoint.rng.bit_generator)
        original_arrays = (checkpoint.net.W, checkpoint.net.b, checkpoint.net.W_out,
                           checkpoint.net.b_out, checkpoint.net.hopfield.W_R,
                           checkpoint.task.A, checkpoint.task.B, checkpoint.task.C,
                           checkpoint.task.L["AB"], checkpoint.task.L["AC"])
        copied_arrays = (branch.net.W, branch.net.b, branch.net.W_out, branch.net.b_out,
                         branch.net.hopfield.W_R, branch.task.A, branch.task.B,
                         branch.task.C, branch.task.L["AB"], branch.task.L["AC"])
        for original, copied in zip(original_arrays, copied_arrays):
            np.testing.assert_array_equal(copied, original)
            self.assertFalse(np.shares_memory(original, copied))
            copied += 1
        branch.net.k = 1
        branch.net.lr = 0.3
        branch.net.kwta_mode = "recurrent"
        branch.net.hidden_target = None
        branch.net.sparsity_weight = 2.0
        branch.net.hopfield.steps = 0
        branch.task.layout = Layout(n_a=18)
        branch.with_probes = True
        branch.history.append(("AC", 0.0, 0.0))
        branch.rng.permutation(6)
        self.assertEqual(pickle.dumps(checkpoint), before)
        self.assertEqual(pickle.dumps(sibling), before)

    def test_checkpoint_continuation_matches_original_training_loop(self):
        """Branching at AB must exactly reproduce uninterrupted training and history."""
        for mode in ("readout", "recurrent"):
            for steps in (0, 2):
                for with_probes in (False, True):
                    with self.subTest(mode=mode, steps=steps, with_probes=with_probes):
                        settings = dict(n_pairs=3, n_hidden=6, sparsity=0.5,
                                        epochs_ab=3, seed=4, hopfield_steps=steps,
                                        kwta_mode=mode, with_probes=with_probes,
                                        hidden_target=0.1, sparsity_weight=0.7)
                        checkpoint = train_ab(**settings)
                        before = pickle.dumps(checkpoint)
                        branch = checkpoint.copy()
                        # Reproduce the pre-checkpoint run loop with one continuous RNG.
                        task = make_task(3, Layout(), seed=4)
                        net = Autoencoder(task.layout.size, 6, sparsity=0.5, seed=4,
                                          hopfield_steps=steps, kwta_mode=mode,
                                          hidden_target=0.1, sparsity_weight=0.7)
                        rng = np.random.default_rng(4)
                        history = []
                        for phase, epochs in (("AB", 3), ("AC", 2)):
                            for _ in range(epochs):
                                train_epoch(net, task, phase, rng, with_probes)
                                history.append((phase, recall(net, task, "AB"),
                                                recall(net, task, "AC")))
                            if phase == "AB":
                                self.assertEqual(pickle.dumps(checkpoint.net), pickle.dumps(net))
                                self.assertEqual(checkpoint.rng.bit_generator.state,
                                                 rng.bit_generator.state)
                                self.assertEqual(checkpoint.history, history)
                        train_phase(branch, "AC", 2)
                        self.assertEqual(pickle.dumps(branch.net), pickle.dumps(net))
                        self.assertEqual(branch.rng.bit_generator.state, rng.bit_generator.state)
                        self.assertEqual(branch.history, history)
                        self.assertEqual(pickle.dumps(checkpoint), before)
                        actual_net, actual_task, actual_history = run(epochs_ac=2, **settings)
                        self.assertEqual(pickle.dumps(actual_net), pickle.dumps(net))
                        self.assertEqual(pickle.dumps(actual_task), pickle.dumps(task))
                        self.assertEqual(actual_history, history)


if __name__ == "__main__":
    unittest.main()
