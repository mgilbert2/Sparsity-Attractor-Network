"""Verify saved summaries, core model checks, and the original-run comparison."""

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

# Match the experiment's one-thread numerical backend during reproducibility checks.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

OUTPUT = Path(__file__).resolve().parent
REPOSITORY = OUTPUT.parents[1]
sys.path.insert(0, str(REPOSITORY))

from run_sweep import METRICS, read_rows, row_key, validate
from src.sweep import sweep


def check_summaries(rows):
    """Recompute each saved mean and sample deviation from its ten raw seeds."""
    with (OUTPUT / "summary.csv").open(newline="", encoding="utf-8") as handle:
        summaries = list(csv.DictReader(handle))
    assert len(summaries) == 20
    for summary in summaries:
        key = tuple(int(summary[field]) for field in ("n_hidden", "k_active", "hopfield_steps"))
        group = [row for row in rows if row_key(row)[:3] == key]
        assert sorted(row["seed"] for row in group) == list(range(10))
        assert int(summary["n_seeds"]) == len(group)
        for metric in METRICS:
            values = np.array([row[metric] for row in group])
            assert np.isclose(float(summary[metric + "_mean"]), values.mean(), atol=1e-12, rtol=0)
            assert np.isclose(float(summary[metric + "_sd"]), values.std(ddof=1), atol=1e-12, rtol=0)
        fully_learned = sum(row["ab_after_ab"] == 1 and row["ac_after_ac"] == 1 for row in group)
        assert int(summary["seeds_learning_both_fully"]) == fully_learned
    return dict(passed=True, configurations=len(summaries), metrics_per_configuration=len(METRICS))


def check_reference():
    """Confirm unchanged model provenance and reproduce representative original runs."""
    reference = OUTPUT.parent / "high_sparsity_2026-12-02"
    old_metadata = json.loads((reference / "metadata.json").read_text(encoding="utf-8"))
    new_metadata = json.loads((OUTPUT / "metadata.json").read_text(encoding="utf-8"))
    assert old_metadata["source_sha256"] == new_metadata["source_sha256"]
    for field in ("python_version", "numpy_version"):
        assert old_metadata[field] == new_metadata[field]
    for name, digest in new_metadata["source_sha256"].items():
        assert hashlib.sha256((REPOSITORY / name).read_bytes()).hexdigest() == digest
    old_rows = read_rows(reference / "raw.csv")
    checks = []
    for count, steps in ((1, 0), (8, 0), (8, 3)):
        old = next(row for row in old_rows if row_key(row) == (40, count, steps, 0))
        fresh = next(sweep(targets=(None,), seeds=(0,), hopfield_steps=(steps,),
                           n_hidden=40, sparsity=count / 40, kwta_mode="readout"))
        difference = max(abs(old[metric] - fresh[metric]) for metric in METRICS)
        assert difference <= 1e-10, (count, steps, difference)
        checks.append(dict(n_hidden=40, k_active=count, steps=steps, seed=0,
                           max_absolute_metric_difference=difference))
    return dict(passed=True, identical_model_source=True, identical_runtime=True,
                reproduced_original_networks=checks)


def check_model():
    """Run the existing gradient, dynamics, sparsity, and sweep checks."""
    suite = unittest.TestSuite()
    for pattern in ("test_model.py", "test_sparsity.py", "test_sweep.py"):
        suite.addTests(unittest.defaultTestLoader.discover(str(REPOSITORY / "tests"), pattern=pattern))
    with (OUTPUT / "model_checks.log").open("w", encoding="utf-8") as handle:
        result = unittest.TextTestRunner(stream=handle, verbosity=2).run(suite)
    assert result.wasSuccessful(), "See model_checks.log"
    return dict(passed=True, tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                scope=["numerical gradients", "Hopfield dynamics", "feedforward equivalence",
                       "hard gate", "sweep statistics and CLI"])


def main():
    """Save a machine-readable verification receipt beside the raw results."""
    rows = read_rows(OUTPUT / "raw.csv")
    checks = dict(grid=validate(rows), summaries=check_summaries(rows),
                  reference=check_reference(), model=check_model())
    (OUTPUT / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
