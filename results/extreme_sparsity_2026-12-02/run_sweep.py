"""Test readouts up to 99.5% zeroed with matched width and recurrence controls."""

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

# Independent networks share CPU cores without competing BLAS thread pools.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from src.sweep import METRICS, summarize, sweep


WIDTHS = (80, 200)
STEPS = (0, 3)
SEEDS = tuple(range(10))
SETTINGS = dict(n_pairs=8, lr=0.2, epochs_ab=100, epochs_ac=100,
                with_probes=True, sparsity_weight=1.0)


def active_counts(width):
    """Include very small readouts and a matched 20%-retained width control."""
    return (1, 2, 4, 8, round(0.2 * width))


def configurations():
    """Return each fresh-network configuration in reproducible scheduling order."""
    return [(width, count, steps, seed) for steps in STEPS for width in WIDTHS
            for count in active_counts(width) for seed in SEEDS]


def row_key(row):
    """Identify one independently trained network in the experimental grid."""
    return tuple(row[field] for field in ("n_hidden", "k_active", "hopfield_steps", "seed"))


def run_one(configuration):
    """Measure acquisition and retention for one independently trained network."""
    width, count, steps, seed = configuration
    started = time.perf_counter()
    row = next(sweep(targets=(None,), seeds=(seed,), hopfield_steps=(steps,),
                     n_hidden=width, sparsity=count / width,
                     kwta_mode="readout", **SETTINGS))
    row["elapsed_seconds"] = time.perf_counter() - started
    return row


def read_rows(path):
    """Restore saved numeric types without changing the meaning of no penalty."""
    if not path.exists():
        return []
    integers = {"n_hidden", "k_active", "hopfield_steps", "seed", "n_pairs",
                "epochs_ab", "epochs_ac"}
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for saved in csv.DictReader(handle):
            row = {}
            for field, value in saved.items():
                if field == "hidden_target":
                    if value != "":
                        raise ValueError("Saved run has an unexpected soft activity target")
                    row[field] = None
                elif field == "kwta_mode":
                    row[field] = value
                elif field == "with_probes":
                    if value not in ("True", "False"):
                        raise ValueError("Invalid saved probe-training flag")
                    row[field] = value == "True"
                else:
                    row[field] = int(value) if field in integers else float(value)
            rows.append(row)
    return rows


def write_csv(path, rows):
    """Write rows using the experiment's stable field order."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate(rows, complete=True):
    """Check provenance-independent invariants and the exact requested grid."""
    expected = set(configurations())
    keys = [row_key(row) for row in rows]
    assert len(keys) == len(set(keys)), "Duplicate networks in saved results"
    assert set(keys) <= expected, "Saved rows are outside this experiment"
    if complete:
        assert set(keys) == expected, "Incomplete experimental grid"
    for row in rows:
        assert row["hidden_target"] is None
        assert all(row[field] == value for field, value in SETTINGS.items())
        assert row["sparsity"] == row["k_active"] / row["n_hidden"]
        assert round(row["sparsity"] * row["n_hidden"]) == row["k_active"]
        assert row["elapsed_seconds"] > 0
        for field in METRICS:
            assert np.isfinite(row[field]), (field, row)
            lower = -1 if field == "ab_forgetting" else 0
            assert lower <= row[field] <= 1, (field, row)
        assert np.isclose(row["ab_forgetting"], row["ab_after_ab"] - row["ab_after_ac"])
        for field in ("mean_hidden", "fraction_above_half"):
            assert row[field] <= row["sparsity"] + 1e-12
        for field in ("ab_after_ab", "ab_after_ac", "ac_after_ac"):
            assert np.isclose(row[field] * row["n_pairs"], round(row[field] * row["n_pairs"]))
    return dict(passed=True, complete=complete, runs=len(rows),
                configurations=len(expected) // len(SEEDS), seeds_per_configuration=len(SEEDS),
                checks=["complete unique grid", "fixed training protocol", "finite bounded metrics",
                        "retained counts", "forgetting identity", "activity bounds", "recall increments"])


def summarize_grid(rows):
    """Keep width and retained count separate when averaging across seeds."""
    summary = []
    for width in WIDTHS:
        for count in active_counts(width):
            for steps in STEPS:
                group = [row for row in rows if row_key(row)[:3] == (width, count, steps)]
                result = dict(n_hidden=width, k_active=count, sparsity=count / width,
                              zeroed_percent=100 * (1 - count / width), **summarize(group)[0])
                result["seeds_with_any_ab_retained"] = sum(row["ab_after_ac"] > 0 for row in group)
                result["seeds_learning_both_at_least_75pct"] = sum(
                    row["ab_after_ab"] >= 0.75 and row["ac_after_ac"] >= 0.75 for row in group)
                result["seeds_learning_both_fully"] = sum(
                    row["ab_after_ab"] == 1 and row["ac_after_ac"] == 1 for row in group)
                summary.append(result)
    return summary


def main():
    """Run or resume fresh networks without mixing designs or source versions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_hashes = {path.relative_to(REPOSITORY).as_posix():
                     hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted((REPOSITORY / "src").glob("*.py"))}
    design = dict(widths=list(WIDTHS), steps=list(STEPS), seeds=list(SEEDS), settings=SETTINGS,
                  active_counts={str(width): list(active_counts(width)) for width in WIDTHS})
    provenance = dict(source_sha256=source_hashes, design=design,
                      runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      python_version=sys.version, numpy_version=np.__version__)
    metadata_path = output / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(metadata.get(field) != value for field, value in provenance.items()):
            parser.error("Design, source, runner, or environment changed; choose a new output folder")
    else:
        commit = subprocess.check_output(
            ["git", "-c", f"safe.directory={REPOSITORY.as_posix()}",
             "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True).strip()
        metadata = dict(**provenance, source_commit=commit,
                        started_utc=datetime.now(timezone.utc).isoformat(),
                        python_executable=sys.executable, platform=platform.platform(),
                        gate_location="After settling, before decoding", workers=args.workers,
                        reference_experiment="results/high_sparsity_2026-12-02")
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    raw_path = output / "raw.csv"
    rows = read_rows(raw_path)
    validate(rows, complete=False)
    completed = {row_key(row) for row in rows}
    pending = [configuration for configuration in configurations() if configuration not in completed]
    if not pending and metadata.get("total_runs") == len(rows):
        validate(rows)
        print(f"Validated all {len(rows)} existing networks; no training needed.", flush=True)
        return
    started = time.perf_counter()
    with raw_path.open("a", newline="", encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_one, configuration) for configuration in pending]
            for future in as_completed(futures):
                row = future.result()
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if not rows:
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                message = (f"{len(rows)}/{len(configurations())} hidden={row['n_hidden']} "
                           f"k={row['k_active']} steps={row['hopfield_steps']} seed={row['seed']} "
                           f"AB learned={row['ab_after_ab']:.3f} "
                           f"AB retained={row['ab_after_ac']:.3f} AC learned={row['ac_after_ac']:.3f}")
                print(message, flush=True)
                with (output / "run.log").open("a", encoding="utf-8") as log:
                    log.write(message + "\n")
    validation = validate(rows)
    rows.sort(key=row_key)
    write_csv(raw_path, rows)
    write_csv(output / "summary.csv", summarize_grid(rows))
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    metadata.update(finished_utc=datetime.now(timezone.utc).isoformat(), total_runs=len(rows),
                    elapsed_seconds_this_invocation=time.perf_counter() - started)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(rows)} networks. Saved {output}", flush=True)


if __name__ == "__main__":
    main()
