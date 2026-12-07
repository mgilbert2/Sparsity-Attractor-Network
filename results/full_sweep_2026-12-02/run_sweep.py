"""Run the requested 5,400-network width, winner-count, and recurrence grid."""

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


WIDTHS = (40, 80, 200)
COUNTS = (1, 2, 4, 6, 7, 8, 9, 10, 12, 16, 20, 32)
STEPS = (0, 1, 3, 5, 10)
SEEDS = tuple(range(30))
SETTINGS = dict(n_pairs=8, lr=0.2, epochs_ab=100, epochs_ac=100,
                with_probes=True, sparsity_weight=1.0)


def active_counts(width):
    """Use every requested winner count at each hidden width."""
    assert all(1 <= count <= width for count in COUNTS)
    return COUNTS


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
    row["result_origin"] = "fresh"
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
                elif field in ("result_origin", "kwta_mode"):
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
    """Replace a saved table only after its complete replacement is written."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def import_recorded(provenance):
    """Reuse only matching original networks with identical source and runtime."""
    selected = {}
    receipts = []
    expected = set(configurations())
    for name in ("high_sparsity_2026-12-02", "extreme_sparsity_2026-12-02"):
        directory = REPOSITORY / "results" / name
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        for field in ("source_sha256", "python_version", "numpy_version"):
            if metadata[field] != provenance[field]:
                raise ValueError(f"Recorded experiment {name} has different {field}")
        count = 0
        for row in read_rows(directory / "raw.csv"):
            if row_key(row) not in expected:
                continue
            assert row["hidden_target"] is None
            assert all(row[field] == value for field, value in SETTINGS.items())
            key = row_key(row)
            if key in selected:
                assert all(row[metric] == selected[key][metric] for metric in METRICS)
                continue
            row["result_origin"] = name
            selected[key] = row
            count += 1
        receipts.append(dict(experiment=name, imported_runs=count,
                             raw_sha256=hashlib.sha256((directory / "raw.csv").read_bytes()).hexdigest()))
    return list(selected.values()), receipts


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
    groups = {}
    for row in rows:
        groups.setdefault(row_key(row)[:3], []).append(row)
    summary = []
    for width in WIDTHS:
        for count in active_counts(width):
            for steps in STEPS:
                group = groups.get((width, count, steps), [])
                if not group:
                    continue
                result = dict(n_hidden=width, k_active=count, sparsity=count / width,
                              zeroed_percent=100 * (1 - count / width), **summarize(group)[0])
                result["seeds_with_any_ab_retained"] = sum(row["ab_after_ac"] > 0 for row in group)
                result["seeds_learning_both_at_least_75pct"] = sum(
                    row["ab_after_ab"] >= 0.75 and row["ac_after_ac"] >= 0.75 for row in group)
                result["seeds_learning_both_fully"] = sum(
                    row["ab_after_ab"] == 1 and row["ac_after_ac"] == 1 for row in group)
                summary.append(result)
    return summary


def checkpoint(output, rows, started, initial_count, status):
    """Publish current counts and explicitly incomplete summaries during training."""
    progress = dict(status=status, completed_runs=len(rows), expected_runs=len(configurations()),
                    completed_configurations=sum(row["n_seeds"] == len(SEEDS) for row in summarize_grid(rows)),
                    expected_configurations=len(configurations()) // len(SEEDS),
                    fresh_runs=sum(row["result_origin"] == "fresh" for row in rows),
                    reused_runs=sum(row["result_origin"] != "fresh" for row in rows),
                    new_runs_this_invocation=len(rows) - initial_count,
                    elapsed_seconds_this_invocation=time.perf_counter() - started,
                    updated_utc=datetime.now(timezone.utc).isoformat())
    temporary = output / "progress.json.tmp"
    temporary.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "progress.json")
    if rows:
        write_csv(output / "summary.csv", summarize_grid(rows))
    return progress


def main():
    """Run or resume fresh networks without mixing designs or source versions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--plan", action="store_true", help="prepare provenance and imported rows without training")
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
                        expected_runs=len(configurations()),
                        expected_configurations=len(configurations()) // len(SEEDS))
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    raw_path = output / "raw.csv"
    rows = read_rows(raw_path)
    if not rows and not metadata.get("imports_initialized"):
        rows, receipts = import_recorded(provenance)
        if rows:
            rows.sort(key=row_key)
            write_csv(raw_path, rows)
        metadata.update(imports_initialized=True, imports=receipts)
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    validate(rows, complete=False)
    completed = {row_key(row) for row in rows}
    pending = [configuration for configuration in configurations() if configuration not in completed]
    if args.plan:
        checkpoint(output, rows, time.perf_counter(), len(rows), "prepared")
        print(f"Design: {len(configurations())} networks, {len(configurations()) // len(SEEDS)} settings, "
              f"{len(SEEDS)} seeds each. Reused {len(rows)}; pending {len(pending)}.", flush=True)
        return
    if not pending and metadata.get("total_runs") == len(rows):
        validate(rows)
        print(f"Validated all {len(rows)} existing networks; no training needed.", flush=True)
        return
    started = time.perf_counter()
    initial_count = len(rows)
    checkpoint(output, rows, started, initial_count, "running")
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
                if len(rows) % 10 == 0 or len(rows) == len(configurations()):
                    print(message, flush=True)
                with (output / "run.log").open("a", encoding="utf-8") as log:
                    log.write(message + "\n")
                if len(rows) % 30 == 0:
                    checkpoint(output, rows, started, initial_count, "running")
    validation = validate(rows)
    rows.sort(key=row_key)
    write_csv(raw_path, rows)
    write_csv(output / "summary.csv", summarize_grid(rows))
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    metadata.update(finished_utc=datetime.now(timezone.utc).isoformat(), total_runs=len(rows),
                    elapsed_seconds_this_invocation=time.perf_counter() - started)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    checkpoint(output, rows, started, initial_count, "complete")
    print(f"Validated {len(rows)} networks. Saved {output}", flush=True)


if __name__ == "__main__":
    main()
