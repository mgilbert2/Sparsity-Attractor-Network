"""Reproduce matched hard and soft sparsity experiments in the Hopfield model."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from src.sweep import METRICS, summarize, sweep


SEEDS = (0, 1, 2, 3, 4)
FRACTIONS = (0.05, 0.1, 0.2, 0.4, 1.0)
TARGETS = (None, 0.05, 0.1, 0.2, 0.4)
SETTINGS = dict(hopfield_steps=(3,), n_pairs=8, n_hidden=40, lr=0.2,
                epochs_ab=100, epochs_ac=100, sparsity_weight=1.0,
                with_probes=True)


def write_csv(path, rows):
    """Save an ordered collection of experimental rows with a header."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_family(output, family):
    """Vary one sparsity control while keeping tasks and training matched."""
    raw_rows = []
    summary_rows = []
    settings = FRACTIONS if family == "hard" else TARGETS
    with (output / f"{family}_raw.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = None
        for setting in settings:
            fraction = setting if family == "hard" else 1.0
            target = None if family == "hard" else setting
            group = []
            for row in sweep(targets=(target,), seeds=SEEDS,
                             sparsity=fraction, kwta_mode="readout", **SETTINGS):
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()  # Keep completed runs if the process is interrupted.
                group.append(row)
                raw_rows.append(row)
                print(f"{family}: fraction={fraction:g} target={target} "
                      f"seed={row['seed']} AB before={row['ab_after_ab']:.3f} "
                      f"AB retained={row['ab_after_ac']:.3f} "
                      f"AC learned={row['ac_after_ac']:.3f}", flush=True)
            # Summarize each fixed hard fraction separately: src.sweep's
            # grouping key varies only the soft target and Hopfield sweep count.
            summary = summarize(group)[0]
            summary_rows.append(dict(sparsity=fraction, k_active=group[0]["k_active"],
                                     **summary))
    write_csv(output / f"{family}_summary.csv", summary_rows)
    return raw_rows


def validate_results(hard, soft):
    """Check run coverage, metric bounds, and the duplicated dense control."""
    for family, rows in (("hard", hard), ("soft", soft)):
        assert len(rows) == 25, f"Incomplete {family} sweep"
        control = "sparsity" if family == "hard" else "hidden_target"
        assert len({(row[control], row["seed"]) for row in rows}) == 25
        for row in rows:
            assert row["hopfield_steps"] == 3
            assert row["k_active"] == max(1, round(40 * row["sparsity"]))
            for metric in METRICS:
                assert np.isfinite(row[metric]), (family, metric)
                lower = -1 if metric == "ab_forgetting" else 0
                assert lower <= row[metric] <= 1, (family, metric)
            assert np.isclose(row["ab_forgetting"],
                              row["ab_after_ab"] - row["ab_after_ac"])
            assert row["mean_hidden"] <= row["k_active"] / 40 + 1e-12
    hard_controls = {row["seed"]: row for row in hard if row["sparsity"] == 1}
    soft_controls = {row["seed"]: row for row in soft if row["hidden_target"] is None}
    for seed in SEEDS:
        for metric in METRICS:
            assert hard_controls[seed][metric] == soft_controls[seed][metric]
    return dict(passed=True, hard_runs=25, soft_runs=25,
                distinct_configurations_and_seeds=45,
                matched_dense_control_seeds=5,
                checks=["complete run grid", "finite and bounded metrics",
                        "hard retained counts", "forgetting calculation",
                        "hard activity upper bound", "identical dense controls"])


def plot_results(output):
    """Use Matplotlib when available, or base R for the same summary figures."""
    try:
        import matplotlib
    except ModuleNotFoundError:
        # The bundled Python has NumPy but no plotting library. Base R is
        # an optional fallback and does not change any training computation.
        rscript = shutil.which("Rscript")
        if rscript is None:
            candidates = sorted(Path("C:/Program Files/R").glob("R-*/bin/Rscript.exe"))
            if candidates:
                rscript = str(candidates[-1])
        if rscript is None:
            raise RuntimeError("Install matplotlib, or put Rscript on PATH, to generate plots")
        subprocess.run([rscript, str(Path(__file__).with_name("plot_results.R")),
                        str(output)], check=True)
        version = subprocess.check_output([rscript, "--version"], text=True).strip()
        return dict(backend="base R", version=version)
    plot_results_matplotlib(output)
    return dict(backend="matplotlib", version=matplotlib.__version__)


def plot_results_matplotlib(output):
    """Plot recall and measured activity with sample deviations across seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (("ab_after_ab", "AB learned before AC"),
              ("ab_after_ac", "AB retained after AC"),
              ("ac_after_ac", "AC learned after AC"),
              ("mean_hidden", "Mean hidden activity on final recall probes"))
    for family in ("hard", "soft"):
        with (output / f"{family}_summary.csv").open(newline="", encoding="utf-8") as handle:
            summary = list(csv.DictReader(handle))
        if family == "hard":
            labels = [f"{float(row['sparsity']):.0%}\n(k={row['k_active']})" for row in summary]
            title = "Hard k-winner readout after 3 Hopfield sweeps"
            xlabel = "Fraction of hidden positions retained (40 hidden neurons)"
            color = "#286a9d"
        else:
            labels = [row["hidden_target"] or "none" for row in summary]
            title = "Soft activity penalty with 3 Hopfield sweeps"
            xlabel = "Requested mean activity target (none = no penalty)"
            color = "#75509a"
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        positions = np.arange(len(summary))
        for axis, (metric, panel_title) in zip(axes.flat, panels):
            means = [float(row[metric + "_mean"]) for row in summary]
            deviations = [float(row[metric + "_sd"]) for row in summary]
            axis.bar(positions, means, yerr=deviations, color=color, width=0.62,
                     capsize=4, error_kw=dict(elinewidth=1))
            axis.set_title(panel_title, fontsize=11)
            axis.set_ylim(-0.04, 1.16)
            axis.set_xticks(positions, labels)
            axis.set_ylabel("Recall fraction" if metric != "mean_hidden" else "Mean activation")
            axis.yaxis.grid(True, alpha=0.2)
            axis.set_axisbelow(True)
            for position, mean, deviation in zip(positions, means, deviations):
                axis.text(position, min(mean + deviation + 0.025, 1.13), f"{mean:.3f}",
                          ha="center", va="bottom", fontsize=8)
        for axis in axes[-1]:
            axis.set_xlabel(xlabel, fontsize=9)
        fig.suptitle(title + "\nMean +/- sample SD across 5 matched seeds", fontsize=14)
        fig.tight_layout()
        for extension in ("png", "svg"):
            fig.savefig(output / f"{family}_sparsity.{extension}", dpi=180)
        plt.close(fig)


def main():
    """Run both experiments and save results with code and environment provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.plots_only:
        version = plot_results(output)
        metadata_path = output / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["plotting"] = version
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return
    if any((output / f"{family}_raw.csv").exists() for family in ("hard", "soft")):
        parser.error("Raw results already exist; choose a new --output folder")
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    hard = run_family(output, "hard")
    soft = run_family(output, "soft")
    validation = validate_results(hard, soft)
    write_path = output / "validation.json"
    write_path.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    source_hashes = {}
    for path in sorted((REPOSITORY / "src").glob("*.py")):
        source_hashes[path.relative_to(REPOSITORY).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={REPOSITORY.as_posix()}",
         "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True).strip()
    metadata = dict(started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=time.perf_counter() - start, source_commit=commit,
                    python_version=sys.version, numpy_version=np.__version__,
                    platform=platform.platform(), seeds=SEEDS, hard_fractions=FRACTIONS,
                    soft_targets=TARGETS, settings=SETTINGS, source_sha256=source_hashes,
                    total_runs=50, distinct_configurations_and_seeds=45,
                    hard_gate_location="After recurrent settling, before decoding")
    if not args.skip_plots:
        metadata["plotting"] = plot_results(output)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Completed 50 runs in {metadata['elapsed_seconds']:.1f} seconds. Saved {output}", flush=True)


if __name__ == "__main__":
    main()
