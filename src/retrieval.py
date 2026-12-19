"""Run paired AB retrieval tests on frozen condition checkpoints."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import platform
import subprocess
import time

import numpy as np

from src.abac import CONDITIONS, train_ab, train_phase
from src.autoencoder import KWTA_MODES
from src.conditions import condition_endpoints
from src.perturbation import DAMAGE_SCOPES
from src.recall_evaluation import evaluate_ab_recall


ERRORS = ("learned_same_cue_competitor_intrusion", "untrained_c_response",
          "other_b", "other_c", "ambiguous")
METRICS = ("accuracy", "legacy_accuracy", "error_rate", *(name + "_rate" for name in ERRORS))
SAMPLE_FIELDS = {"damage_replicate", "noise_replicate", "checkpoint_id"}


def checkpoint_id(checkpoint):
    """Fingerprint the complete training state, including task and shuffle state."""
    return hashlib.sha256(pickle.dumps(checkpoint, protocol=5)).hexdigest()


def samples(args):
    """Yield probe batches paired across retrieval counts within each endpoint."""
    for sparsity in args.training_sparsity:
        for seed in args.seeds:
            training = dict(n_hidden=args.n_hidden, n_pairs=args.n_pairs, lr=args.lr,
                            hopfield_steps=args.hopfield_steps, kwta_mode=args.kwta_mode,
                            epochs_ab=args.epochs_ab, with_probes=not args.no_probes,
                            sparsity=sparsity, seed=seed)
            ab = train_ab(**training)
            network = dict(training, training_k=ab.net.k, ab_checkpoint_id=checkpoint_id(ab),
                           dropout_rate=0.0, dropout_mode="none", dropout_seed=None)
            for condition in args.conditions:
                branch = ab.copy()
                epochs_ac = args.epochs_ac if condition == "interference" else 0
                if epochs_ac:
                    train_phase(branch, "AC", epochs_ac)
                endpoints = condition_endpoints(
                    branch, condition, seed=seed, damage_scope=args.damage_scope,
                    damage_magnitude=args.damage_magnitude, damage_seed=args.damage_seed,
                    damage_replicates=args.damage_replicates, weight_scales=args.weight_scales,
                    noise_sds=args.noise_sds, noise_seed=args.noise_seed,
                    noise_replicates=args.noise_replicates)
                for endpoint, noise, damage in endpoints:
                    state = dict(network, **damage, condition=condition, epochs_ac=epochs_ac,
                                 checkpoint_id=checkpoint_id(endpoint))
                    for k in args.retrieval_ks:
                        probes = evaluate_ab_recall(endpoint.net, endpoint.task,
                                                    ac_epochs=epochs_ac, retrieval_k=k,
                                                    retrieval_noise=noise)
                        yield dict(state, retrieval_k=k), probes


def rates(probes):
    """Count ambiguous responses as errors while retaining first-argmin accuracy."""
    categories = [probe["category"] for probe in probes]
    correct = categories.count("correct_target")
    count = len(probes)
    result = dict(accuracy=correct / count, error_rate=(count - correct) / count,
                  legacy_accuracy=sum(p["legacy_correct"] for p in probes) / count)
    for name in ERRORS:
        result[name + "_rate"] = categories.count(name) / count
    return result


def aggregate(rows, excluded, across_seeds=False):
    """Pool only the specified replicate dimensions, retaining all model settings."""
    groups = {}
    for row in rows:
        key = tuple((field, value) for field, value in row.items()
                    if field not in excluded and field not in METRICS)
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        result = dict(key)
        if across_seeds:
            result["n_seeds"] = len(group)
            result["n_samples"] = sum(row["n_samples"] for row in group)
        else:
            result["n_samples"] = len(group)
            result["checkpoint_ids"] = json.dumps([row["checkpoint_id"] for row in group])
        for metric in METRICS:
            values = [row[metric] for row in group]
            if across_seeds:
                result[metric + "_mean"] = np.mean(values)
                result[metric + "_sd"] = np.std(values, ddof=1) if len(values) > 1 else None
            else:
                result[metric] = np.mean(values)
        yield result


def write_csv(path, rows):
    """Write one table with the same column order for every configuration."""
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def provenance():
    """Identify the actual source files even outside a Git checkout."""
    source = Path(__file__).resolve().parent
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(source.glob("*.py"))}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source,
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return dict(commit=commit, source_sha256=hashes)


def main(argv=None):
    """Run a small configurable experiment in a fresh output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-sparsity", type=float, nargs="+", required=True)
    parser.add_argument("--retrieval-ks", type=int, nargs="+", required=True)
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=list(CONDITIONS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--n-hidden", type=int, default=40)
    parser.add_argument("--n-pairs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--epochs-ab", type=int, default=100)
    parser.add_argument("--epochs-ac", type=int, default=100)
    parser.add_argument("--hopfield-steps", type=int, default=3)
    parser.add_argument("--kwta-mode", choices=KWTA_MODES, default="recurrent")
    parser.add_argument("--no-probes", action="store_true")
    parser.add_argument("--damage-scope", choices=DAMAGE_SCOPES, default="all")
    parser.add_argument("--damage-magnitude", type=float, default=0.1)
    parser.add_argument("--damage-seed", type=int, default=0)
    parser.add_argument("--damage-replicates", type=int, default=1)
    parser.add_argument("--weight-scales", type=float, nargs="+", default=[0.9])
    parser.add_argument("--noise-sds", type=float, nargs="+", default=[0.1])
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--noise-replicates", type=int, default=1)
    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if isinstance(value, list) and len(set(value)) != len(value):
            parser.error(f"Duplicate entries in {name}")
    if min(*args.seeds, args.damage_seed, args.noise_seed, args.hopfield_steps) < 0:
        parser.error("Seeds and sweep count must be nonnegative")
    if any(not 0 <= value <= 1 for value in args.training_sparsity + args.weight_scales):
        parser.error("Training fractions and weight scales must be between zero and one")
    for value in [args.lr, args.damage_magnitude, *args.noise_sds]:
        if not np.isfinite(value) or value < 0:
            parser.error("Learning rate, damage magnitude and noise SD must be finite and nonnegative")
    if any(not 1 <= k <= args.n_hidden for k in args.retrieval_ks):
        parser.error("Retrieval counts must be between 1 and hidden width")
    if min(args.damage_replicates, args.noise_replicates, args.n_pairs, args.epochs_ab) < 1:
        parser.error("Sample counts, pair count and AB epochs must be positive")
    if args.epochs_ac < 0 or ("interference" in args.conditions and not args.epochs_ac):
        parser.error("AC epochs must be nonnegative and positive for interference")

    started = time.perf_counter()
    metadata = dict(config=vars(args), started_utc=datetime.now(timezone.utc).isoformat(),
                    python=platform.python_version(), numpy=np.__version__, **provenance())
    args.output.mkdir(parents=True, exist_ok=False)
    observations = []
    with (args.output / "probes.jsonl").open("w") as output:
        for state, probes in samples(args):
            for probe in probes:
                print(json.dumps(dict(state, **probe), allow_nan=False), file=output)
            observations.append(dict(state, **rates(probes)))

    # Each trained network contributes exactly one vote per experimental cell.
    networks = list(aggregate(observations, SAMPLE_FIELDS))
    summary = list(aggregate(networks, {"seed", "ab_checkpoint_id", "checkpoint_ids",
                                        "n_samples"}, across_seeds=True))
    write_csv(args.output / "samples.csv", observations)
    write_csv(args.output / "networks.csv", networks)
    write_csv(args.output / "summary.csv", summary)
    metadata["runtime_seconds"] = time.perf_counter() - started
    (args.output / "run.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
