"""Compare recurrent inhibition with both archived grids using matched seeds."""

import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

from run_sweeps import (METRICS, REFERENCES, REPOSITORY, SETTINGS, configurations,
                        read_rows, reference_rows, row_key, validate, write_csv)

OUTPUT = Path(__file__).resolve().parent
GROUP_FIELDS = ("experiment", "n_hidden", "k_active", "hopfield_steps")


def group_key(row):
    """Identify a setting before averaging its ten independent seeds."""
    return tuple(row[field] for field in GROUP_FIELDS)


def summarize_group(rows):
    """Record sample variability and acquisition success for a single setting."""
    result = dict(zip(GROUP_FIELDS, group_key(rows[0])))
    result.update(kwta_mode=rows[0]["kwta_mode"], n_seeds=len(rows))
    assert sorted(row["seed"] for row in rows) == list(range(10))
    for metric in METRICS:
        values = np.array([row[metric] for row in rows])
        result[metric + "_mean"] = float(values.mean())
        result[metric + "_sd"] = float(values.std(ddof=1))
    result["seeds_learning_both_fully"] = sum(
        row["ab_after_ab"] == 1 and row["ac_after_ac"] == 1 for row in rows)
    result["seeds_with_any_ab_retained"] = sum(row["ab_after_ac"] > 0 for row in rows)
    return result


def compare_groups(old, new):
    """Keep learning, retention, and within-seed differences visible together."""
    result = dict(zip(GROUP_FIELDS, group_key(new[0])))
    summaries = {"readout": summarize_group(old), "recurrent": summarize_group(new)}
    old_lookup = {row["seed"]: row for row in old}
    for mode, summary in summaries.items():
        for field, value in summary.items():
            if field not in GROUP_FIELDS and field != "kwta_mode":
                result[mode + "_" + field] = value
    deltas = np.array([row["ab_after_ac"] - old_lookup[row["seed"]]["ab_after_ac"]
                       for row in new])
    result.update(retention_delta_mean=float(deltas.mean()),
                  retention_delta_sd=float(deltas.std(ddof=1)),
                  seeds_improved=int((deltas > 0).sum()),
                  seeds_tied=int((deltas == 0).sum()),
                  seeds_worse=int((deltas < 0).sum()))
    # Full acquisition in both modes supplies a like-for-like learning subset.
    learned = [row for row in new if row["ab_after_ab"] == row["ac_after_ac"] == 1
               and old_lookup[row["seed"]]["ab_after_ab"]
               == old_lookup[row["seed"]]["ac_after_ac"] == 1]
    result["seeds_fully_learning_both_lists_in_both_modes"] = len(learned)
    result["fully_learned_subset_retention_delta_mean"] = (
        float(np.mean([row["ab_after_ac"] - old_lookup[row["seed"]]["ab_after_ac"]
                       for row in learned])) if learned else "")
    return result


def result_table(rows):
    """Format every setting with retention and new-mode acquisition together."""
    lines = ["| Hidden | Kept | Sweeps | Old AB retained | New AB retained | Change (pp) | New AB learned | New AC learned | Fully learned seeds |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        lines.append(
            f"| {row['n_hidden']} | {row['k_active']} | {row['hopfield_steps']} | "
            f"{100 * row['readout_ab_after_ac_mean']:.2f}% | "
            f"{100 * row['recurrent_ab_after_ac_mean']:.2f}% | "
            f"{100 * row['retention_delta_mean']:+.2f} | "
            f"{100 * row['recurrent_ab_after_ab_mean']:.2f}% | "
            f"{100 * row['recurrent_ac_after_ac_mean']:.2f}% | "
            f"{row['recurrent_seeds_learning_both_fully']}/10 |")
    return "\n".join(lines)


def write_report(comparisons, checks):
    """Explain the measured outcome, implementation, and reproducible artifacts."""
    sparse = [row for row in comparisons if row["hopfield_steps"] > 0
              and row["k_active"] < row["n_hidden"]]
    improved = sum(row["retention_delta_mean"] > 0 for row in sparse)
    tied = sum(row["retention_delta_mean"] == 0 for row in sparse)
    worse = sum(row["retention_delta_mean"] < 0 for row in sparse)
    best = max(sparse, key=lambda row: row["recurrent_ab_after_ac_mean"])
    learned = [row for row in sparse if row["recurrent_seeds_learning_both_fully"] == 10]
    best_learned = max(learned, key=lambda row: row["recurrent_ab_after_ac_mean"]) if learned else None
    lines = ["# kWTA inside Hopfield settling: matched 240- and 200-network reruns",
             "", "Recurrent inhibition improved mean AB retention in "
             f"{improved} of {len(sparse)} sparse recurrent settings, tied in {tied}, and reduced it in {worse}. "
             "These are descriptive comparisons across ten matched seeds per setting.", "",
             f"The highest new recurrent mean retention was {100 * best['recurrent_ab_after_ac_mean']:.2f}% "
             f"with {best['k_active']}/{best['n_hidden']} winners and {best['hopfield_steps']} sweeps "
             f"(previously {100 * best['readout_ab_after_ac_mean']:.2f}%). "
             f"It learned {100 * best['recurrent_ab_after_ab_mean']:.2f}% of AB before AC and "
             f"{100 * best['recurrent_ac_after_ac_mean']:.2f}% of AC afterward.", ""]
    if best_learned:
        lines += [f"Among recurrent settings that learned both lists fully in every seed, the best retention was "
                  f"{100 * best_learned['recurrent_ab_after_ac_mean']:.2f}% with "
                  f"{best_learned['k_active']}/{best_learned['n_hidden']} winners and "
                  f"{best_learned['hopfield_steps']} sweeps "
                  f"(previously {100 * best_learned['readout_ab_after_ac_mean']:.2f}%).", ""]
    lines += ["| Hidden width | Best new recurrent retention | Best feedforward retention |",
              "| --- | --- | --- |"]
    for width in (40, 80, 200):
        recurrent_best = max(row["recurrent_ab_after_ac_mean"] for row in sparse
                             if row["n_hidden"] == width)
        feedforward_best = max(row["recurrent_ab_after_ac_mean"] for row in comparisons
                               if row["n_hidden"] == width and row["hopfield_steps"] == 0)
        lines.append(f"| {width} | {100 * recurrent_best:.2f}% | {100 * feedforward_best:.2f}% |")
    lines += ["", "These maxima select different winner counts and sweep settings. Consult acquisition "
              "below before interpreting a high retention score as protection of learned associations.", ""]
    lines += ["![Matched retention comparison](retention_comparison.png)", "",
              "![Paired retention changes](paired_changes.png)", "",
              "![Acquisition and retention](learning_and_retention.png)", "",
              "## What changed", "",
              "The default `recurrent` mode applies kWTA to `sigmoid(drive)` before the first sweep, "
              "then after every complete sweep of asynchronous neuron updates, during both training and recall. "
              "Every sweep visits every neuron, including previous losers, in the original index order. "
              "The next sweep therefore begins with only k nonzero positions; activity can become dense "
              "inside a sweep before the next competition. This is inhibition between full sweeps, "
              "not after each individual neuron update. The encoder drive remains present throughout.", "",
              "Backpropagation follows the actual updates and every gate, including the initial gate. "
              "Hard top-k masks pass derivatives through winning values while holding the selected winners "
              "fixed locally; winner changes remain nondifferentiable. `--kwta-mode readout` retains the "
              "previous dynamics and applies the gate only before decoding. The usual continuous Hopfield "
              "energy-descent guarantee applies to the dense asynchronous updates; the extra hard gates "
              "are not guaranteed to lower that energy. This experiment uses fixed sweep budgets.", "",
              "## Matched design", "",
              "All 440 networks were trained fresh: 240 with 40 hidden units, winner counts "
              "1/2/3/4/8/40, and 0/3/6/10 sweeps; 200 with 80 or 200 hidden units, "
              "winner counts 1/2/4/8 plus a 20%-retained control, and 0/3 sweeps. "
              "Each setting uses seeds 0–9, eight associations per list, 100 AB then 100 AC epochs, "
              "learning rate 0.2, full-pattern and probe training, and no soft penalty. "
              "Task generation, initialization, training order, and recall scoring are unchanged. "
              "AB retention is AB recall after AC training against all B and C candidates.", "",
              "Archived readout-only results are loaded directly from the original two `raw.csv` files. "
              "Three representative legacy networks reproduced all six archived metrics exactly. "
              f"All {checks['unchanged_control_runs']} dense or feedforward control networks "
              "also reproduce the archived metrics within 1e-10. Original results are preserved.", "",
              "The recorded environment matches the old grids: Blender Python 3.10.12 and NumPy 1.23.5. "
              "The project virtual environment points to a missing interpreter, so it could not be used. "
              "All 34 checks passed; two Python 3.11 starred tuple subscripts in the condition tests "
              "were converted to equivalent tuple concatenation in memory for Python 3.10. "
              "The repository test source was preserved. Figures use base R 4.3.1.", "",
              "## 240-network grid", "",
              result_table([row for row in comparisons if row["experiment"] == "high_240"]), "",
              "## 200-network grid", "",
              result_table([row for row in comparisons if row["experiment"] == "extreme_200"]), "",
              "Values are means across ten seeds. Change is new minus old AB retention in percentage "
              "points. Fully learned seeds reach 100% AB before AC and 100% AC afterward in the new mode. "
              "Sample SDs, old acquisition scores, seedwise differences, and comparisons restricted to "
              "seeds that fully learned both lists in both modes are included in the CSVs. "
              "No claim of statistical significance or generalization beyond this protocol is made.", "",
              "## Files", "",
              "- `raw.csv`: all 440 freshly trained networks, settings, seed, mode, metrics, and timing.",
              "- `summary.csv`: both gate modes for all 44 settings (88 rows), means and sample SDs.",
              "- `comparison.csv`: 44 matched comparisons, acquisition, retention changes, and seed counts.",
              "- `paired_seeds.csv`: all 440 matched old/new pairs and metric differences.",
              "- `metadata.json`, `progress.json`, `run.log`: provenance, progress, and execution history.",
              "- `validation.json`, `legacy_reproduction.json`, `model_checks.json`, `model_checks.log`: validation receipts.",
              "- `run_sweeps.py`, `analyze_results.py`, `check_model.py`, `plot_results.R`: reproducible code.",
              "- PNG and SVG figures: retention, paired changes, and acquisition alongside retention.", "",
              "## Reproduce", "",
              "From the repository root, use the recorded interpreter to match the archived baselines. "
              "The comparison validator requires the same Python and NumPy versions as those archives:", "",
              "```powershell",
              "$experimentPython = 'C:\\Program Files\\Blender Foundation\\Blender 3.6\\3.6\\python\\bin\\python.exe'",
              "& $experimentPython results/recurrent_kwta_2026-12-06/run_sweeps.py --workers 8 --output results/recurrent_kwta_rerun",
              "& $experimentPython results/recurrent_kwta_2026-12-06/check_model.py --output results/recurrent_kwta_rerun",
              "& $experimentPython results/recurrent_kwta_2026-12-06/analyze_results.py --output results/recurrent_kwta_rerun",
              "& 'C:\\Program Files\\R\\R-4.3.1\\bin\\Rscript.exe' results/recurrent_kwta_2026-12-06/plot_results.R results/recurrent_kwta_rerun",
              "```", "",
              "The interpreter path is also saved in `metadata.json`. Completed networks are flushed "
              "as they finish. Resume is allowed "
              "only with matching source, runner, references, design, Python version, and NumPy version.", ""]
    (OUTPUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    """Validate all comparisons independently and save complete report tables."""
    global OUTPUT
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    OUTPUT = parser.parse_args().output.resolve()
    rows = read_rows(OUTPUT / "raw.csv")
    validate(rows, complete=True)
    references = reference_rows()
    lookup = {row_key(row): row for row in references}
    assert set(lookup) == {row_key(row) for row in rows} == set(configurations())
    metadata = json.loads((OUTPUT / "metadata.json").read_text(encoding="utf-8"))
    for name, digest in metadata["sha256"].items():
        assert hashlib.sha256((REPOSITORY / name).read_bytes()).hexdigest() == digest, name
    for filename in ("model_checks.json", "legacy_reproduction.json"):
        receipt = json.loads((OUTPUT / filename).read_text(encoding="utf-8"))
        assert receipt["passed"], filename
        for name, digest in receipt.get("test_sha256", {}).items():
            assert hashlib.sha256((REPOSITORY / name).read_bytes()).hexdigest() == digest, name
    for folder in REFERENCES.values():
        archived = json.loads((REPOSITORY / "results" / folder / "metadata.json").read_text())
        assert all(metadata[field] == archived[field] for field in ("python_version", "numpy_version"))
    paired = []
    controls = []
    for row in rows:
        old = lookup[row_key(row)]
        assert all(old[field] == row[field] for field in
                   (*SETTINGS, "sparsity", "hidden_target", "seed"))
        result = {field: row[field] for field in (*GROUP_FIELDS, "seed")}
        for metric in METRICS:
            result["readout_" + metric] = old[metric]
            result["recurrent_" + metric] = row[metric]
            result[metric + "_delta"] = row[metric] - old[metric]
        paired.append(result)
        if row["hopfield_steps"] == 0 or row["k_active"] == row["n_hidden"]:
            assert all(abs(row[metric] - old[metric]) < 1e-10 for metric in METRICS)
            controls.append(row)
    summaries, comparisons = [], []
    keys = sorted({group_key(row) for row in rows})
    for key in keys:
        new = [row for row in rows if group_key(row) == key]
        old = [lookup[row_key(row)] for row in new]
        summaries.extend((summarize_group(old), summarize_group(new)))
        comparisons.append(compare_groups(old, new))
    assert len(comparisons) == 44 and len(summaries) == 88 and len(controls) == 190
    write_csv(OUTPUT / "summary.csv", summaries)
    write_csv(OUTPUT / "comparison.csv", comparisons)
    write_csv(OUTPUT / "paired_seeds.csv", paired)
    # Independently audit the exported tables with standard-library statistics.
    with (OUTPUT / "summary.csv").open(newline="", encoding="utf-8") as handle:
        saved_summaries = list(csv.DictReader(handle))
    assert len(saved_summaries) == 88
    for summary in saved_summaries:
        key = (summary["experiment"], *(int(summary[field]) for field in GROUP_FIELDS[1:]))
        source = references if summary["kwta_mode"] == "readout" else rows
        group = [item for item in source if group_key(item) == key]
        assert len(group) == int(summary["n_seeds"]) == 10
        for metric in METRICS:
            values = [item[metric] for item in group]
            assert np.isclose(float(summary[metric + "_mean"]), statistics.mean(values), atol=1e-12, rtol=0)
            assert np.isclose(float(summary[metric + "_sd"]), statistics.stdev(values), atol=1e-12, rtol=0)
    with (OUTPUT / "comparison.csv").open(newline="", encoding="utf-8") as handle:
        saved_comparisons = list(csv.DictReader(handle))
    assert len(saved_comparisons) == 44
    for comparison in saved_comparisons:
        key = (comparison["experiment"], *(int(comparison[field]) for field in GROUP_FIELDS[1:]))
        group = [item for item in paired if group_key(item) == key]
        differences = [item["ab_after_ac_delta"] for item in group]
        assert np.isclose(float(comparison["retention_delta_mean"]), statistics.mean(differences), atol=1e-12, rtol=0)
        assert np.isclose(float(comparison["retention_delta_sd"]), statistics.stdev(differences), atol=1e-12, rtol=0)
        assert int(comparison["seeds_improved"]) == sum(value > 0 for value in differences)
        assert int(comparison["seeds_tied"]) == sum(value == 0 for value in differences)
        assert int(comparison["seeds_worse"]) == sum(value < 0 for value in differences)
    checks = dict(passed=True, complete_fresh_networks=len(rows), settings=44,
                  seeds_per_setting=10, matched_pairs=len(paired), unchanged_control_runs=len(controls),
                  source_and_reference_hashes_verified=True, identical_reference_runtime=True,
                  checks=["complete unique grid", "fixed training protocol", "finite bounded metrics",
                          "activity bounds", "forgetting identity", "recall increments",
                          "matched seeds", "dense and feedforward controls", "summary arithmetic"])
    (OUTPUT / "validation.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    write_report(comparisons, checks)
    sparse = [row for row in comparisons if row["hopfield_steps"] > 0 and row["k_active"] < row["n_hidden"]]
    for row in sorted(sparse, key=lambda item: item["recurrent_ab_after_ac_mean"], reverse=True)[:8]:
        print(f"{row['k_active']}/{row['n_hidden']} winners, {row['hopfield_steps']} sweeps: "
              f"AB retained {100 * row['readout_ab_after_ac_mean']:.2f}% -> "
              f"{100 * row['recurrent_ab_after_ac_mean']:.2f}%; "
              f"new fully learned seeds={row['recurrent_seeds_learning_both_fully']}/10")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
