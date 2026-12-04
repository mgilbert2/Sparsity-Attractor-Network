"""Independently check the full sweep and compare recurrence within matched seeds."""

import csv
import hashlib
import json
import os
from pathlib import Path
import sys

# Match the numerical backend used to train the recorded networks.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

OUTPUT = Path(__file__).resolve().parent
REPOSITORY = OUTPUT.parents[1]
sys.path.insert(0, str(REPOSITORY))

from run_sweep import COUNTS, METRICS, SEEDS, STEPS, WIDTHS, read_rows, row_key, validate, write_csv


def verify_summaries(rows):
    """Recompute all means, sample deviations, and acquisition counts from raw seeds."""
    with (OUTPUT / "summary.csv").open(newline="", encoding="utf-8") as handle:
        summaries = list(csv.DictReader(handle))
    groups = {}
    for row in rows:
        groups.setdefault(row_key(row)[:3], []).append(row)
    assert len(summaries) == len(groups) == 180
    keys = set()
    for summary in summaries:
        key = tuple(int(summary[field]) for field in ("n_hidden", "k_active", "hopfield_steps"))
        assert key not in keys
        keys.add(key)
        group = groups[key]
        assert sorted(row["seed"] for row in group) == list(SEEDS)
        assert int(summary["n_seeds"]) == len(SEEDS)
        for metric in METRICS:
            values = np.array([row[metric] for row in group])
            assert np.isclose(float(summary[metric + "_mean"]), values.mean(), atol=1e-12, rtol=0)
            assert np.isclose(float(summary[metric + "_sd"]), values.std(ddof=1), atol=1e-12, rtol=0)
        fully_learned = sum(row["ab_after_ab"] == 1 and row["ac_after_ac"] == 1 for row in group)
        assert int(summary["seeds_learning_both_fully"]) == fully_learned
    return summaries


def verify_provenance(rows):
    """Match the recorded model, runner, imported rows, and test receipt to their hashes."""
    metadata = json.loads((OUTPUT / "metadata.json").read_text(encoding="utf-8"))
    for name, digest in metadata["source_sha256"].items():
        assert hashlib.sha256((REPOSITORY / name).read_bytes()).hexdigest() == digest
    assert hashlib.sha256((OUTPUT / "run_sweep.py").read_bytes()).hexdigest() == metadata["runner_sha256"]
    reused = 0
    for receipt in metadata["imports"]:
        directory = OUTPUT.parent / receipt["experiment"]
        assert hashlib.sha256((directory / "raw.csv").read_bytes()).hexdigest() == receipt["raw_sha256"]
        reference = {row_key(row): row for row in read_rows(directory / "raw.csv")}
        selected = [row for row in rows if row["result_origin"] == receipt["experiment"]]
        assert len(selected) == receipt["imported_runs"]
        for row in selected:
            old = reference[row_key(row)]
            assert all(row[metric] == old[metric] for metric in METRICS)
        reused += len(selected)
    assert reused == 300
    assert sum(row["result_origin"] == "fresh" for row in rows) == 5100
    checks = json.loads((OUTPUT / "model_checks.json").read_text(encoding="utf-8"))
    assert checks["passed"] and checks["tests"] == 20
    assert checks["source_sha256"] == metadata["source_sha256"]
    return dict(passed=True, reused_runs=reused, fresh_runs=len(rows) - reused,
                model_source_matches=True, runner_matches=True, core_tests=checks["tests"])


def paired_recurrence(rows):
    """Compare each recurrent network with its same-width, same-k, same-seed control."""
    lookup = {row_key(row): row for row in rows}
    comparisons = []
    for width in WIDTHS:
        for count in COUNTS:
            for steps in STEPS[1:]:
                result = dict(n_hidden=width, k_active=count, hopfield_steps=steps, n_seed_pairs=len(SEEDS))
                for metric in ("ab_after_ab", "ab_after_ac", "ac_after_ac"):
                    differences = np.array([
                        lookup[width, count, steps, seed][metric] - lookup[width, count, 0, seed][metric]
                        for seed in SEEDS])
                    result[metric + "_difference_mean"] = float(differences.mean())
                    result[metric + "_difference_sd"] = float(differences.std(ddof=1))
                    if metric == "ab_after_ac":
                        result["seeds_recurrence_better"] = int((differences > 0).sum())
                        result["seeds_recurrence_worse"] = int((differences < 0).sum())
                        result["seeds_tied"] = int((differences == 0).sum())
                comparisons.append(result)
    assert len(comparisons) == 144
    return comparisons


def best_settings(summaries):
    """Preserve all settings tied for the largest mean retention within each model/width."""
    best = []
    for width in WIDTHS:
        for steps in STEPS:
            group = [row for row in summaries if int(row["n_hidden"]) == width
                     and int(row["hopfield_steps"]) == steps]
            maximum = max(float(row["ab_after_ac_mean"]) for row in group)
            best.extend(row for row in group if float(row["ab_after_ac_mean"]) == maximum)
    return best


def write_report(summaries, comparisons):
    """Add the final observed results without treating maximum selection as an inference test."""
    best = max(summaries, key=lambda row: float(row["ab_after_ac_mean"]))
    headline = (f"Completed all **5,400 networks**: 180 settings with 30 seeds each. "
                f"The highest mean AB recall after AC was **{100 * float(best['ab_after_ac_mean']):.2f}%**, "
                f"at N={best['n_hidden']}, k={best['k_active']}, and {best['hopfield_steps']} recurrent sweeps. "
                f"Initial AB learning was {100 * float(best['ab_after_ab_mean']):.2f}% and final AC learning "
                f"was {100 * float(best['ac_after_ac_mean']):.2f}% for that setting.")
    lines = ["## Final results", "", headline, "",
             "![AB retention versus active positions](retention_by_width.png)", "",
             "![All mean AB retention values](ab_retention.png)", "",
             "![Initial AB learning](ab_learning.png)", "",
             "![Final AC learning](ac_learning.png)", "",
             "Best feedforward setting within each width:", "",
             "| N | k | Zeroed | Initial AB | AB after AC | Final AC | Sample SD of AB after AC |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for width in WIDTHS:
        group = [row for row in summaries if int(row["n_hidden"]) == width and int(row["hopfield_steps"]) == 0]
        row = max(group, key=lambda row: float(row["ab_after_ac_mean"]))
        values = [f"{100 * float(row[field]):.2f}%" for field in ("ab_after_ab_mean", "ab_after_ac_mean", "ac_after_ac_mean")]
        lines.append(f"| {width} | {row['k_active']} | {float(row['zeroed_percent']):g}% | "
                     + " | ".join(values) + f" | {100 * float(row['ab_after_ac_sd']):.2f} percentage points |")
    improved = sum(row["ab_after_ac_difference_mean"] > 0 for row in comparisons)
    lines.extend(["", f"Of 144 matched comparisons against zero recurrence, {improved} had a higher mean final AB recall. "
                  "`paired_recurrence.csv` records the paired differences and the numbers of seeds helped, harmed, or tied; "
                  "these are descriptive comparisons, without significance tests.", "",
                  "`best_settings.csv` preserves all ties for best mean AB retention within each width/sweep budget. "
                  "Always inspect acquisition alongside retention, especially for one-winner settings. "
                  "The maximum is selected from this tested grid; it is not a held-out generalization estimate. "
                  "Width changes capacity as well as k/N. These findings apply to this task and training regime.", "",
                  "All 180 saved summaries were independently recomputed from their 30 raw seeds. The complete grid, "
                  "300 reused rows, 5,100 fresh rows, provenance, and 20 core model/sparsity/sweep checks passed validation. "
                  "See `analysis_checks.json` and `model_checks.log`.", ""])
    path = OUTPUT / "README.md"
    current = path.read_text(encoding="utf-8")
    current = current.split("\n## Final results\n")[0]
    path.write_text(current.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")


def main():
    """Validate the completed experiment and save descriptive matched comparisons."""
    rows = read_rows(OUTPUT / "raw.csv")
    grid = validate(rows)
    summaries = verify_summaries(rows)
    provenance = verify_provenance(rows)
    comparisons = paired_recurrence(rows)
    write_csv(OUTPUT / "paired_recurrence.csv", comparisons)
    write_csv(OUTPUT / "best_settings.csv", best_settings(summaries))
    report = dict(passed=True, grid=grid, independent_summaries=len(summaries),
                  provenance=provenance, matched_comparisons=len(comparisons))
    (OUTPUT / "analysis_checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_report(summaries, comparisons)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
