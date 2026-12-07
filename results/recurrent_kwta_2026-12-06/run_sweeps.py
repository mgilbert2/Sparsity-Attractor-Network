"""Rerun the archived 240- and 200-network grids with inhibition in recurrence."""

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

# Small independent networks each use one BLAS thread.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from src.sweep import METRICS, sweep

REFERENCES = {"high_240": "high_sparsity_2026-12-02",
              "extreme_200": "extreme_sparsity_2026-12-02"}
SETTINGS = dict(n_pairs=8, lr=0.2, epochs_ab=100, epochs_ac=100,
                with_probes=True, sparsity_weight=1.0)


def configurations():
    """Recreate both original designs with ten matched seeds per setting."""
    high = [("high_240", 40, k, steps, seed) for steps in (0, 3, 6, 10)
            for k in (1, 2, 3, 4, 8, 40) for seed in range(10)]
    extreme = [("extreme_200", width, k, steps, seed) for steps in (0, 3)
               for width in (80, 200) for k in (1, 2, 4, 8, round(0.2 * width))
               for seed in range(10)]
    return high + extreme


def row_key(row):
    """Match networks by experiment, width, winners, recurrence, and seed."""
    return tuple(row[field] for field in
                 ("experiment", "n_hidden", "k_active", "hopfield_steps", "seed"))


def read_rows(path):
    """Restore saved results, including legacy rows without a mode column."""
    if not path.exists():
        return []
    integers = {"n_hidden", "k_active", "hopfield_steps", "seed", "n_pairs",
                "epochs_ab", "epochs_ac"}
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for saved in csv.DictReader(handle):
            row = {}
            for field, value in saved.items():
                if field in ("experiment", "kwta_mode"):
                    row[field] = value
                elif field == "hidden_target":
                    assert value == "", "Unexpected activity penalty"
                    row[field] = None
                elif field == "with_probes":
                    assert value in ("True", "False")
                    row[field] = value == "True"
                else:
                    row[field] = int(value) if field in integers else float(value)
            rows.append(row)
    return rows


def reference_rows():
    """Load archived networks without changing any original results."""
    rows = []
    for experiment, folder in REFERENCES.items():
        for row in read_rows(REPOSITORY / "results" / folder / "raw.csv"):
            row.update(experiment=experiment, kwta_mode="readout")
            rows.append(row)
    return rows


def write_csv(path, rows):
    """Save rows in a stable, human-readable column order."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_one(configuration, mode="recurrent"):
    """Train a fresh network with the original task and training protocol."""
    experiment, width, count, steps, seed = configuration
    started = time.perf_counter()
    row = next(sweep(targets=(None,), seeds=(seed,), hopfield_steps=(steps,),
                     n_hidden=width, sparsity=count / width, kwta_mode=mode, **SETTINGS))
    row.update(experiment=experiment, elapsed_seconds=time.perf_counter() - started)
    return row


def validate(rows, complete=False):
    """Check design coverage, learning metrics, and sparse-state activity bounds."""
    expected = set(configurations())
    keys = [row_key(row) for row in rows]
    assert len(keys) == len(set(keys)), "Duplicate networks"
    assert set(keys) <= expected, "Unexpected configuration"
    if complete:
        assert set(keys) == expected, "Incomplete grid"
    for row in rows:
        assert row["kwta_mode"] == "recurrent"
        assert row["hidden_target"] is None
        assert all(row[field] == value for field, value in SETTINGS.items())
        assert row["sparsity"] == row["k_active"] / row["n_hidden"]
        assert row["elapsed_seconds"] > 0
        for metric in METRICS:
            assert np.isfinite(row[metric])
            assert (-1 if metric == "ab_forgetting" else 0) <= row[metric] <= 1
        assert row["ab_forgetting"] == row["ab_after_ab"] - row["ab_after_ac"]
        for metric in ("mean_hidden", "fraction_above_half"):
            assert row[metric] <= row["sparsity"] + 1e-12
        for metric in ("ab_after_ab", "ab_after_ac", "ac_after_ac"):
            assert row[metric] * 8 == round(row[metric] * 8)


def main():
    """Run or safely resume all 440 networks with source and reference hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_paths = list((REPOSITORY / "src").glob("*.py")) + [Path(__file__)]
    reference_paths = [REPOSITORY / "results" / folder / filename
                       for folder in REFERENCES.values() for filename in ("raw.csv", "metadata.json")]
    provenance = dict(
        sha256={path.relative_to(REPOSITORY).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(source_paths + reference_paths)},
        python_version=sys.version, numpy_version=np.__version__,
        design=configurations(), settings=SETTINGS, kwta_mode="recurrent",
        gate_location="At initialization and after each complete asynchronous sweep")
    # JSON normalization makes saved tuple grids comparable on resume.
    provenance = json.loads(json.dumps(provenance))
    metadata_path = output / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(metadata.get(field) != value for field, value in provenance.items()):
            parser.error("Source, references, design, or environment changed; use a new output folder")
    else:
        commit = subprocess.check_output(
            ["git", "-c", f"safe.directory={REPOSITORY.as_posix()}", "rev-parse", "HEAD"],
            cwd=REPOSITORY, text=True).strip()
        metadata = dict(**provenance, source_commit=commit,
                        started_utc=datetime.now(timezone.utc).isoformat(),
                        python_executable=sys.executable, platform=platform.platform(),
                        workers=args.workers)
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    raw_path = output / "raw.csv"
    rows = read_rows(raw_path)
    validate(rows)
    completed = {row_key(row) for row in rows}
    pending = [config for config in configurations() if config not in completed]
    references = {row_key(row): row for row in reference_rows()}
    assert set(references) == set(configurations())
    started = time.perf_counter()
    # Representative old runs verify that the retained mode reproduces the archives.
    checks_path = output / "legacy_reproduction.json"
    if not checks_path.exists():
        checks = []
        for config in (("high_240", 40, 8, 3, 0), ("high_240", 40, 1, 10, 0),
                       ("extreme_200", 200, 8, 3, 0)):
            row = run_one(config, mode="readout")
            saved = references[config]
            errors = {metric: abs(row[metric] - saved[metric]) for metric in METRICS}
            assert max(errors.values()) < 1e-10, (config, errors)
            checks.append(dict(configuration=config, absolute_errors=errors))
        checks_path.write_text(json.dumps(dict(passed=True, checks=checks), indent=2) + "\n",
                               encoding="utf-8")
        print("Three legacy networks reproduced all archived metrics.", flush=True)
    with raw_path.open("a", newline="", encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_one, config) for config in pending]
            for future in as_completed(futures):
                row = future.result()
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if not rows:
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                message = (f"{len(rows)}/440 {row['experiment']} width={row['n_hidden']} "
                           f"k={row['k_active']} steps={row['hopfield_steps']} seed={row['seed']} "
                           f"AB learned={row['ab_after_ab']:.3f} retained={row['ab_after_ac']:.3f} "
                           f"AC learned={row['ac_after_ac']:.3f}")
                print(message, flush=True)
                with (output / "run.log").open("a", encoding="utf-8") as log:
                    log.write(message + "\n")
                progress = dict(completed=len(rows), total=440,
                                elapsed_seconds=time.perf_counter() - started,
                                updated_utc=datetime.now(timezone.utc).isoformat())
                (output / "progress.json").write_text(json.dumps(progress, indent=2) + "\n",
                                                     encoding="utf-8")
    validate(rows, complete=True)
    rows.sort(key=row_key)
    write_csv(raw_path, rows)
    metadata.update(finished_utc=datetime.now(timezone.utc).isoformat(), total_runs=len(rows),
                    elapsed_seconds_this_invocation=time.perf_counter() - started)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Validated all 440 networks.", flush=True)


if __name__ == "__main__":
    main()
