"""Check paired retrieval exports against the underlying probe decisions."""

import csv
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

from src import retrieval


def read_table(path):
    """Read the exported values as a downstream analysis would."""
    with path.open() as table:
        return list(csv.DictReader(table))


class RetrievalSmokeTest(unittest.TestCase):
    """Exercise all branches with two training settings and two independent seeds."""

    def test_exports(self):
        """Recompute sample rates, network averages and across-seed uncertainty."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with patch.object(retrieval, "train_ab", wraps=retrieval.train_ab) as train:
                retrieval.main(["--output", str(output), "--training-sparsity", ".25", ".5",
                                "--retrieval-ks", "1", "4", "--seeds", "2", "7",
                                "--epochs-ab", "2", "--epochs-ac", "1", "--n-hidden", "4",
                                "--n-pairs", "3", "--damage-replicates", "2",
                                "--noise-replicates", "3", "--noise-sds", "0", ".4"])
                self.assertEqual(train.call_count, 4)
            probes = [json.loads(line) for line in (output / "probes.jsonl").read_text().splitlines()]
            samples = read_table(output / "samples.csv")
            networks = read_table(output / "networks.csv")
            summary = read_table(output / "summary.csv")
            metadata = json.loads((output / "run.json").read_text())

        self.assertGreater(metadata["runtime_seconds"], 0)
        self.assertIn("retrieval.py", metadata["source_sha256"])
        self.assertEqual(len(probes), 240)
        self.assertEqual(len(samples), 80)
        self.assertEqual(len(networks), 40)
        self.assertEqual(len(summary), 20)
        self.assertEqual(len({row["ab_checkpoint_id"] for row in samples}), 4)
        for index, sample in enumerate(samples):
            batch = probes[index * 3:index * 3 + 3]
            # Both retrieval counts must test the same frozen sample.
            if index % 2 == 0:
                paired = samples[index + 1]
                self.assertEqual(sample["checkpoint_id"], paired["checkpoint_id"])
                self.assertEqual([sample["retrieval_k"], paired["retrieval_k"]], ["1", "4"])
            self.assertEqual(int(sample["epochs_ac"]), int(sample["condition"] == "interference"))
            for probe in batch:
                self.assertEqual(probe["checkpoint_id"], sample["checkpoint_id"])
                self.assertEqual(len(probe["candidate_distances"]), 6)
                self.assertIn("bc_projection", probe)
                self.assertIn("bc_line_residual", probe)
            categories = [probe["category"] for probe in batch]
            self.assertAlmostEqual(float(sample["accuracy"]), categories.count("correct_target") / 3)
            self.assertAlmostEqual(float(sample["legacy_accuracy"]),
                                   sum(p["legacy_correct"] for p in batch) / 3)
            for error in retrieval.ERRORS:
                self.assertAlmostEqual(float(sample[error + "_rate"]), categories.count(error) / 3)
            self.assertAlmostEqual(float(sample["error_rate"]), 1 - float(sample["accuracy"]))

        fields = ("condition", "sparsity", "retrieval_k", "noise_sd")
        for network in networks:
            repeats = [row for row in samples if all(row[key] == network[key]
                                                     for key in (*fields, "seed"))]
            self.assertEqual(int(network["n_samples"]), len(repeats))
            for metric in retrieval.METRICS:
                expected = statistics.mean(float(row[metric]) for row in repeats)
                self.assertAlmostEqual(float(network[metric]), expected)
        for cell in summary:
            seeds = [row for row in networks if all(row[key] == cell[key] for key in fields)]
            self.assertEqual(int(cell["n_seeds"]), 2)
            self.assertEqual({row["seed"] for row in seeds}, {"2", "7"})
            for metric in retrieval.METRICS:
                values = [float(row[metric]) for row in seeds]
                self.assertAlmostEqual(float(cell[metric + "_mean"]), statistics.mean(values))
                self.assertAlmostEqual(float(cell[metric + "_sd"]), statistics.stdev(values))
