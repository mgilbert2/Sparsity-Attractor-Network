"""Compare very sparse readouts and longer settling with matched random seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Each small network uses one BLAS thread; independent networks share CPU cores.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from src.sweep import METRICS, summarize, sweep


ACTIVE_COUNTS = (1, 2, 3, 4, 8, 40)
SETTLING_SWEEPS = (0, 3, 6, 10)
SEEDS = tuple(range(10))
SETTINGS = dict(n_hidden=40, n_pairs=8, lr=0.2, epochs_ab=100,
                epochs_ac=100, with_probes=True, sparsity_weight=1.0)


def run_one(configuration):
    """Train one fresh network and measure learning before and after interference."""
    active_count, steps, seed = configuration
    started = time.perf_counter()
    row = next(sweep(targets=(None,), seeds=(seed,), hopfield_steps=(steps,),
                     sparsity=active_count / SETTINGS["n_hidden"],
                     kwta_mode="readout", **SETTINGS))
    row["elapsed_seconds"] = time.perf_counter() - started
    return row


def write_csv(path, rows):
    """Save experimental rows with the same field order as the first row."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate(rows):
    """Check the complete design and distinguish learning failure from retention."""
    expected = {(count, steps, seed) for count in ACTIVE_COUNTS
                for steps in SETTLING_SWEEPS for seed in SEEDS}
    actual = {(row["k_active"], row["hopfield_steps"], row["seed"]) for row in rows}
    assert actual == expected and len(rows) == len(expected)
    for row in rows:
        assert row["hidden_target"] is None
        assert row["k_active"] == round(row["sparsity"] * row["n_hidden"])
        for field in METRICS:
            assert np.isfinite(row[field]), (field, row)
            lower = -1 if field == "ab_forgetting" else 0
            assert lower <= row[field] <= 1, (field, row)
        assert np.isclose(row["ab_forgetting"], row["ab_after_ab"] - row["ab_after_ac"])
        assert row["mean_hidden"] <= row["sparsity"] + 1e-12
        assert row["fraction_above_half"] <= row["sparsity"] + 1e-12
        for field in ("ab_after_ab", "ab_after_ac", "ac_after_ac"):
            assert np.isclose(row[field] * row["n_pairs"], round(row[field] * row["n_pairs"]))
    return dict(passed=True, runs=len(rows), configurations=len(rows) // len(SEEDS),
                seeds_per_configuration=len(SEEDS),
                checks=["complete unique grid", "finite bounded metrics", "retained counts",
                        "forgetting identity", "activity bounds", "recall increments"])


def summarize_grid(rows):
    """Keep each retained count separate when averaging over matched seeds."""
    summary = []
    for count in ACTIVE_COUNTS:
        for steps in SETTLING_SWEEPS:
            group = [row for row in rows if row["k_active"] == count
                     and row["hopfield_steps"] == steps]
            result = dict(sparsity=count / SETTINGS["n_hidden"], k_active=count,
                          n_hidden=SETTINGS["n_hidden"], **summarize(group)[0])
            # Retention is useful only alongside successful acquisition of both lists.
            result["seeds_with_any_ab_retained"] = sum(row["ab_after_ac"] > 0 for row in group)
            result["seeds_learning_both_at_least_75pct"] = sum(
                row["ab_after_ab"] >= 0.75 and row["ac_after_ac"] >= 0.75 for row in group)
            summary.append(result)
    return summary


def main():
    """Run or resume the grid, preserving completed rows and experiment provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "metadata.json"
    source_hashes = {path.relative_to(REPOSITORY).as_posix():
                     hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted((REPOSITORY / "src").glob("*.py"))}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata["source_sha256"] != source_hashes
                or metadata["python_version"] != sys.version
                or metadata["numpy_version"] != np.__version__
                or metadata["settings"] != SETTINGS
                or metadata["active_counts"] != list(ACTIVE_COUNTS)
                or metadata["hopfield_steps"] != list(SETTLING_SWEEPS)
                or metadata["seeds"] != list(SEEDS)):
            parser.error("Source, environment, or design changed; choose a new output directory")
    else:
        commit = subprocess.check_output(
            ["git", "-c", f"safe.directory={REPOSITORY.as_posix()}",
             "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True).strip()
        metadata = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                        source_commit=commit, source_sha256=source_hashes,
                        python_executable=sys.executable, python_version=sys.version,
                        numpy_version=np.__version__, platform=platform.platform(),
                        settings=SETTINGS, active_counts=ACTIVE_COUNTS,
                        hopfield_steps=SETTLING_SWEEPS, seeds=SEEDS,
                        hard_gate_location="After settling, before decoding", workers=args.workers)
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    # Resume only rows produced by this runner under the recorded environment.
    raw_path = output / "raw.csv"
    rows = []
    if raw_path.exists():
        with raw_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                converted = {}
                for field, value in row.items():
                    if field == "hidden_target":
                        converted[field] = None
                    elif field == "kwta_mode":
                        converted[field] = value
                    elif field == "with_probes":
                        converted[field] = value == "True"
                    elif field in ("hopfield_steps", "seed", "n_hidden", "n_pairs",
                                    "k_active", "epochs_ab", "epochs_ac"):
                        converted[field] = int(value)
                    else:
                        converted[field] = float(value)
                rows.append(converted)
    completed = {(row["k_active"], row["hopfield_steps"], row["seed"]) for row in rows}
    grid = [(count, steps, seed) for steps in SETTLING_SWEEPS
            for count in ACTIVE_COUNTS for seed in SEEDS]
    pending = [configuration for configuration in grid if configuration not in completed]
    # A finished experiment can be checked again without replacing its timestamps.
    if (not pending and metadata.get("total_runs") == len(grid)
            and (output / "summary.csv").exists() and (output / "validation.json").exists()):
        validate(rows)
        print(f"Validated all {len(rows)} existing runs; no training needed.", flush=True)
        return
    started = time.perf_counter()
    with raw_path.open("a", newline="", encoding="utf-8") as handle:
        writer = None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_one, configuration) for configuration in pending]
            for future in as_completed(futures):
                row = future.result()
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    if not rows:
                        writer.writeheader()
                writer.writerow(row)
                handle.flush()  # Preserve every completed network through interruptions.
                rows.append(row)
                message = (f"{len(rows)}/{len(grid)} k={row['k_active']} "
                           f"steps={row['hopfield_steps']} seed={row['seed']} "
                           f"AB learned={row['ab_after_ab']:.3f} "
                           f"AB retained={row['ab_after_ac']:.3f} AC learned={row['ac_after_ac']:.3f}")
                print(message, flush=True)
                with (output / "run.log").open("a", encoding="utf-8") as log:
                    log.write(message + "\n")
    validation = validate(rows)
    rows.sort(key=lambda row: (row["hopfield_steps"], row["k_active"], row["seed"]))
    write_csv(raw_path, rows)
    write_csv(output / "summary.csv", summarize_grid(rows))
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    metadata.update(finished_utc=datetime.now(timezone.utc).isoformat(), total_runs=len(rows),
                    elapsed_seconds_this_invocation=time.perf_counter() - started)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(rows)} runs. Saved {output}", flush=True)


if __name__ == "__main__":
    main()
