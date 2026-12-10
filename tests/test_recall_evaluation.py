"""Construct AB responses with known identities, ties, and B/C geometry."""

import json
import pickle
import unittest
from unittest.mock import Mock

import numpy as np

from src.abac import evaluate_ab_recall, recall, train_ab, train_phase
from src.patterns import Layout, Task


def constructed_task(b_items, c_items):
    """Build a small task with explicit associates and distinct cue indices."""
    b_items = np.array(b_items, dtype=float)
    c_items = np.array(c_items, dtype=float)
    n_pairs, n_bc = b_items.shape
    return Task(Layout(n_a=n_pairs, n_bc=n_bc, n_l=2, k_active=1),
                np.eye(n_pairs), b_items, c_items,
                {"AB": np.array([1., 0.]), "AC": np.array([0., 1.])})


def fixed_output_net(task, associates):
    """Supply known reconstructions so scoring can be checked without learning."""
    output = task.full("AB")
    output[:, task.layout.bc] = associates
    return Mock(forward=Mock(return_value=output))


class RecallEvaluationTests(unittest.TestCase):
    """Verify response categories and saved measurements independently of training."""

    def setUp(self):
        """Use four orthogonal candidates so each response identity is distinct."""
        items = np.eye(4)
        self.task = constructed_task(items[:2], items[2:])

    def test_each_unique_response_category(self):
        """Correct, same-cue C, other B, and other C responses remain distinct."""
        task = self.task
        for index in range(task.n_pairs):
            examples = (
                (task.B[index], 0, "correct_target", f"B_{index}"),
                (task.C[index], 0, "untrained_c_response", f"C_{index}"),
                (task.C[index], 2, "learned_same_cue_competitor_intrusion", f"C_{index}"),
                (task.B[1 - index], 2, "other_b", f"B_{1 - index}"),
                (task.C[1 - index], 2, "other_c", f"C_{1 - index}"),
            )
            for output, ac_epochs, category, nearest in examples:
                with self.subTest(probe=index, category=category):
                    associates = task.B.copy()
                    associates[index] = output
                    net = fixed_output_net(task, associates)
                    record = evaluate_ab_recall(net, task, ac_epochs=ac_epochs)[index]
                    self.assertEqual(record["probe_index"], index)
                    self.assertEqual(record["category"], category)
                    self.assertEqual(record["nearest_candidates"], [nearest])
                    self.assertEqual(record["ambiguity_reasons"], [])

    def test_training_changes_c_label_without_changing_candidates(self):
        """AB-only evaluation keeps every untrained C item in the candidate set."""
        task = self.task
        net = fixed_output_net(task, task.C)
        baseline = evaluate_ab_recall(net, task, ac_epochs=0)
        interference = evaluate_ab_recall(net, task, ac_epochs=3)
        for before, after in zip(baseline, interference):
            self.assertEqual(before["category"], "untrained_c_response")
            self.assertEqual(after["category"], "learned_same_cue_competitor_intrusion")
            self.assertEqual(before["candidate_distances"], after["candidate_distances"])
            self.assertEqual(list(before["candidate_distances"]), ["B_0", "B_1", "C_0", "C_1"])

    def test_saved_vectors_distances_ranks_and_signed_margins(self):
        """Check distances and geometry against hand-calculated values."""
        task = self.task
        associates = np.array([[0.8, 0.1, 0.2, 0.0], task.C[1]])
        net = fixed_output_net(task, associates)
        first, second = evaluate_ab_recall(net, task, ac_epochs=1, retrieval_k=2)
        np.testing.assert_array_equal(net.forward.call_args.args[0], task.probe("AB"))
        self.assertEqual(net.forward.call_args.kwargs, {"retrieval_k": 2})
        self.assertEqual(first["reconstructed_associate"], associates[0].tolist())
        np.testing.assert_allclose(list(first["candidate_distances"].values()),
                                   [0.09, 1.49, 1.29, 1.69])
        self.assertEqual((first["target_rank"], first["target_rank_max"]), (1, 1))
        self.assertAlmostEqual(first["target_vs_c_margin"], 1.2)
        self.assertAlmostEqual(first["bc_projection"], 0.2)
        self.assertAlmostEqual(first["bc_line_residual"], 0.1)
        # The target ties with two other losing items behind the unique C_1 winner.
        self.assertEqual((second["target_rank"], second["target_rank_max"]), (2, 4))
        self.assertEqual(second["target_vs_c_margin"], -2.0)

    def test_distinct_candidate_ties_and_historical_argmin(self):
        """Ties are ambiguous even when the historical scalar counts a success."""
        task = self.task
        examples = (
            ((task.B[0] + task.C[0]) / 2, ["B_0", "C_0"], (1, 2), True),
            ((task.B[1] + task.C[1]) / 2, ["B_1", "C_1"], (3, 4), False),
        )
        for output, nearest, rank_range, legacy_correct in examples:
            with self.subTest(nearest=nearest):
                net = fixed_output_net(task, [output, task.B[1]])
                records = evaluate_ab_recall(net, task, ac_epochs=1)
                first = records[0]
                self.assertEqual(first["category"], "ambiguous")
                self.assertEqual(first["ambiguity_reasons"], ["tied_distances"])
                self.assertEqual(first["nearest_candidates"], nearest)
                self.assertEqual((first["target_rank"], first["target_rank_max"]), rank_range)
                self.assertEqual(first["legacy_correct"], legacy_correct)
                self.assertEqual(recall(net, task, "AB"), (int(legacy_correct) + 1) / 2)
                self.assertEqual(recall(net, task, "AC"), 0.0)

    def test_near_ties_use_explicit_absolute_tolerance(self):
        """Roundoff-sized differences can be flagged without changing scalar recall."""
        task = self.task
        output = (task.B[0] + task.C[0]) / 2
        output[2] += 1e-14
        net = fixed_output_net(task, [output, task.B[1]])
        first = evaluate_ab_recall(net, task, ac_epochs=1)[0]
        self.assertEqual(first["category"], "ambiguous")
        self.assertEqual(first["legacy_selected_candidate"], "C_0")
        self.assertFalse(first["legacy_correct"])
        self.assertEqual(recall(net, task, "AB"), 0.5)
        exact = evaluate_ab_recall(net, task, ac_epochs=1, tie_atol=0)[0]
        self.assertEqual(exact["category"], "learned_same_cue_competitor_intrusion")

    def test_float32_distances_keep_historical_arithmetic(self):
        """Saving legacy outcomes must not promote candidate distance precision."""
        task = self.task
        task.B = task.B.astype(np.float32)
        task.C = task.C.astype(np.float32)
        output = np.zeros((task.n_pairs, task.layout.size), dtype=np.float32)
        output[:, task.layout.bc] = [[0.8, 0.1, 0.2, 0.0], task.B[1]]
        net = Mock(forward=Mock(return_value=output))
        records = evaluate_ab_recall(net, task, ac_epochs=0)
        associates = output[:, task.layout.bc]
        candidates = np.vstack([task.B, task.C])
        historical_distances = ((associates[:, None] - candidates) ** 2).sum(-1)
        for record, expected in zip(records, historical_distances):
            np.testing.assert_array_equal(list(record["candidate_distances"].values()), expected)
        self.assertEqual(np.mean([record["legacy_correct"] for record in records]),
                         recall(net, task, "AB"))

    def test_duplicate_winners_within_and_across_lists(self):
        """Duplicate identities override apparent correct or intrusion responses."""
        for duplicate in ("same_cue_c", "other_c", "other_b", "c_items"):
            with self.subTest(duplicate=duplicate):
                b_items, c_items = self.task.B.copy(), self.task.C.copy()
                if duplicate == "same_cue_c":
                    c_items[0] = b_items[0]
                elif duplicate == "other_c":
                    c_items[1] = b_items[0]
                elif duplicate == "other_b":
                    b_items[1] = b_items[0]
                else:
                    c_items[1] = c_items[0]
                task = constructed_task(b_items, c_items)
                output = c_items[0] if duplicate == "c_items" else b_items[0]
                net = fixed_output_net(task, [output, b_items[1]])
                first = evaluate_ab_recall(net, task, ac_epochs=1)[0]
                self.assertEqual(first["category"], "ambiguous")
                self.assertEqual(first["ambiguity_reasons"], ["duplicate_candidates"])
                self.assertEqual(len(first["nearest_candidates"]), 2)
                if duplicate == "same_cue_c":
                    self.assertIsNone(first["bc_projection"])
                    self.assertIsNone(first["bc_line_residual"])
                    self.assertEqual(first["target_vs_c_margin"], 0.0)
                    self.assertEqual((first["target_rank"], first["target_rank_max"]), (1, 2))
                    # The old API still favors B_0 before its duplicate C_0.
                    self.assertEqual(recall(net, task, "AB"), 1.0)
                    self.assertEqual(recall(net, task, "AC"), 0.0)
                self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)

    def test_duplicate_losers_do_not_make_unique_response_ambiguous(self):
        """Only competing nearest identities make the response ambiguous."""
        task = self.task
        task.C[1] = task.B[1]
        net = fixed_output_net(task, task.B)
        first = evaluate_ab_recall(net, task, ac_epochs=0)[0]
        self.assertEqual(first["category"], "correct_target")
        self.assertEqual(first["ambiguity_reasons"], [])

    def test_tie_can_include_both_duplicate_and_distinct_candidates(self):
        """Report both ambiguity sources when a tie includes duplicate templates."""
        task = self.task
        task.C[1] = task.B[0]
        output = (task.B[0] + task.C[0]) / 2
        net = fixed_output_net(task, [output, task.B[1]])
        first = evaluate_ab_recall(net, task, ac_epochs=1)[0]
        self.assertEqual(first["category"], "ambiguous")
        self.assertEqual(first["ambiguity_reasons"], ["tied_distances", "duplicate_candidates"])
        self.assertEqual(first["nearest_candidates"], ["B_0", "C_0", "C_1"])

    def test_projection_endpoints_intermediate_and_beyond_segment(self):
        """The coefficient describes the infinite line rather than a clipped segment."""
        task = constructed_task([[0.2, 0.2], [0.5, 1.0]], [[0.8, 0.2], [1., 0.]])
        for x_value, expected in ((0.2, 0), (0.8, 1), (0.5, 0.5), (1., 4 / 3), (0., -1 / 3)):
            with self.subTest(x=x_value):
                net = fixed_output_net(task, [[x_value, 0.2], task.B[1]])
                first = evaluate_ab_recall(net, task, ac_epochs=0)[0]
                self.assertAlmostEqual(first["bc_projection"], expected)
                self.assertAlmostEqual(first["bc_line_residual"], 0)

    def test_unrelated_output_between_templates_is_not_labeled_blend(self):
        """An exact other-B response can project halfway between B_i and C_i."""
        task = constructed_task([[0.2, 0.2], [0.5, 1.0]], [[0.8, 0.2], [1., 0.]])
        net = fixed_output_net(task, [task.B[1], task.B[1]])
        first = evaluate_ab_recall(net, task, ac_epochs=1)[0]
        self.assertEqual(first["category"], "other_b")
        self.assertAlmostEqual(first["bc_projection"], 0.5)
        self.assertAlmostEqual(first["bc_line_residual"], 0.8)

    def test_frozen_evaluation_matches_scalar_with_retrieval_overrides(self):
        """Detailed evaluations preserve complete training state in both gate modes."""
        for mode in ("readout", "recurrent"):
            checkpoint = train_ab(n_pairs=3, n_hidden=6, epochs_ab=2,
                                  sparsity=0.5, kwta_mode=mode)
            for ac_epochs in (0, 1):
                branch = checkpoint.copy()
                train_phase(branch, "AC", ac_epochs)
                completed_ac = sum(phase == "AC" for phase, _, _ in branch.history)
                for parameter in (branch.net.W, branch.net.b, branch.net.W_out,
                                  branch.net.b_out, branch.net.hopfield.W_R):
                    parameter.setflags(write=False)
                before = pickle.dumps(branch)
                for retrieval_k in (None, 1, 6):
                    records = evaluate_ab_recall(branch.net, branch.task,
                                                 ac_epochs=completed_ac, retrieval_k=retrieval_k)
                    self.assertEqual(len(records), branch.task.n_pairs)
                    legacy_mean = np.mean([record["legacy_correct"] for record in records])
                    self.assertEqual(legacy_mean, recall(branch.net, branch.task, "AB",
                                                         retrieval_k=retrieval_k))
                    self.assertTrue(all(record["ac_epochs"] == ac_epochs for record in records))
                    self.assertEqual(json.loads(json.dumps(records, allow_nan=False)), records)
                with self.assertRaises(ValueError):
                    evaluate_ab_recall(branch.net, branch.task, ac_epochs=completed_ac, retrieval_k=0)
                self.assertEqual(pickle.dumps(branch), before)

    def test_training_metadata_and_tolerance_validation(self):
        """Require actual epoch metadata and a usable absolute tolerance."""
        net = fixed_output_net(self.task, self.task.B)
        with self.assertRaises(TypeError):
            evaluate_ab_recall(net, self.task)
        for invalid in (-1, 1.0, True, None, "1", np.nan):
            with self.subTest(ac_epochs=invalid), self.assertRaises(ValueError):
                evaluate_ab_recall(net, self.task, ac_epochs=invalid)
        for invalid in (-1, np.nan, np.inf):
            with self.subTest(tie_atol=invalid), self.assertRaises(ValueError):
                evaluate_ab_recall(net, self.task, ac_epochs=0, tie_atol=invalid)


if __name__ == "__main__":
    unittest.main()
