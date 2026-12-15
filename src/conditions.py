"""Compare isolated learning and damage branches with A + context1 recall."""

import numpy as np

from src.abac import CONDITIONS, recall, train_ab, train_phase
from src.perturbation import damage_checkpoint
from src.decay_noise import make_retrieval_noise, weaken_checkpoint


METRICS = ("ab_recall", "ab_after_ab", "ab_forgetting",
           "mean_hidden", "fraction_above_half")
GROUP_FIELDS = ("condition", "hopfield_steps", "sparsity", "k_active", "kwta_mode",
                "hidden_target", "sparsity_weight", "n_hidden", "n_pairs",
                "lr", "epochs_ab", "epochs_ac", "with_probes", "retrieval_k",
                "damage_scope", "damage_magnitude", "c_learned", "weight_scope",
                "weight_scale", "biases_scaled", "noise_sd", "noise_units")


def condition_endpoints(branch, condition, *, seed, damage_scope, damage_magnitude,
                        damage_seed, damage_replicates, weight_scales, noise_sds,
                        noise_seed, noise_replicates):
    """Prepare fixed weights and noise before any retrieval winner-count tests."""
    metadata = dict(damage_scope="none", damage_magnitude=0.0, damage_seed=None,
                    damage_replicate=None, weight_scope="none", weight_scale=1.0,
                    biases_scaled=False, noise_sd=0.0, noise_units="hidden_preactivation",
                    noise_seed=None, noise_replicate=None)
    if condition == "perturbation":
        for replicate in range(damage_replicates):
            endpoint = damage_checkpoint(branch, damage_magnitude, damage_scope,
                                         damage_seed, seed, replicate)
            yield endpoint, None, dict(metadata, damage_scope=damage_scope,
                                       damage_magnitude=damage_magnitude,
                                       damage_seed=damage_seed, damage_replicate=replicate)
    elif condition == "decay_noise":
        for replicate in range(noise_replicates):
            for noise_sd in noise_sds:
                # One probe/sweep/neuron sample is shared by all k and scale values.
                noise = make_retrieval_noise(
                    branch.task.n_pairs, branch.net.W.shape[1], branch.net.hopfield.steps,
                    noise_sd, noise_seed, seed, replicate)
                noise.setflags(write=False)
                for scale in weight_scales:
                    endpoint = weaken_checkpoint(branch, scale, damage_scope)
                    yield endpoint, noise, dict(metadata, weight_scope=damage_scope,
                                                weight_scale=scale, noise_sd=noise_sd,
                                                noise_seed=noise_seed, noise_replicate=replicate)
    else:
        yield branch, None, metadata


def sweep_conditions(conditions=("baseline", "interference"), sparsities=(0.05, 0.1, 0.2, 0.4, 1.0),
                     targets=(None,), seeds=range(5), hopfield_steps=(3,),
                     n_pairs=8, n_hidden=40, lr=0.2, epochs_ab=100, epochs_ac=100,
                     sparsity_weight=1.0, with_probes=True, kwta_mode="recurrent",
                     retrieval_ks=(None,), damage_scope="all", damage_magnitude=0.1,
                     damage_seed=0, damage_replicates=1, weight_scales=(1.0, 0.9),
                     noise_sds=(0.0, 0.1), noise_seed=0, noise_replicates=1):
    """Yield conditions branched from one AB checkpoint per setting and seed."""
    conditions = tuple(conditions)
    if not conditions or any(condition not in CONDITIONS for condition in conditions):
        raise ValueError(f"Choose conditions from {CONDITIONS}")
    if len(conditions) != len(set(conditions)):
        raise ValueError("Conditions must be unique")
    if epochs_ab < 1 or epochs_ac < 0:
        raise ValueError("AB epochs must be positive and AC epochs nonnegative")
    if "interference" in conditions and epochs_ac < 1:
        raise ValueError("Interference requires at least one AC epoch")
    retrieval_ks = tuple(retrieval_ks)
    if not retrieval_ks:
        raise ValueError("At least one retrieval_k is required")
    for k in retrieval_ks:
        if k is not None and (isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 1 <= k <= n_hidden):
            raise ValueError("retrieval_k must be between 1 and n_hidden")
    if isinstance(damage_replicates, bool) or not isinstance(damage_replicates, (int, np.integer)) or damage_replicates < 1:
        raise ValueError("damage_replicates must be a positive integer")
    weight_scales, noise_sds = tuple(weight_scales), tuple(noise_sds)
    if "decay_noise" in conditions:
        if not weight_scales or any(not np.isfinite(scale) or not 0 <= scale <= 1 for scale in weight_scales):
            raise ValueError("weight_scales must be nonempty and between 0 and 1")
        if not noise_sds or any(not np.isfinite(sd) or sd < 0 for sd in noise_sds):
            raise ValueError("noise_sds must be nonempty, finite, and nonnegative")
        if isinstance(noise_replicates, bool) or not isinstance(noise_replicates, (int, np.integer)) or noise_replicates < 1:
            raise ValueError("noise_replicates must be a positive integer")
    for steps in hopfield_steps:
        for sparsity in sparsities:
            for target in targets:
                for seed in seeds:
                    checkpoint = train_ab(
                        n_pairs=n_pairs, n_hidden=n_hidden, lr=lr,
                        sparsity=sparsity, epochs_ab=epochs_ab,
                        with_probes=with_probes, seed=seed, hopfield_steps=steps,
                        hidden_target=target, sparsity_weight=sparsity_weight,
                        kwta_mode=kwta_mode)
                    for condition in conditions:
                        # Every condition starts with the same learned AB state,
                        # task patterns, and next training shuffle.
                        branch = checkpoint.copy()
                        actual_ac_epochs = epochs_ac if condition == "interference" else 0
                        if actual_ac_epochs:
                            train_phase(branch, "AC", actual_ac_epochs)
                        endpoints = condition_endpoints(
                            branch, condition, seed=seed, damage_scope=damage_scope,
                            damage_magnitude=damage_magnitude, damage_seed=damage_seed,
                            damage_replicates=damage_replicates, weight_scales=weight_scales,
                            noise_sds=noise_sds, noise_seed=noise_seed,
                            noise_replicates=noise_replicates)
                        for endpoint, noise, metadata in endpoints:
                            for retrieval_k in retrieval_ks:
                                net, task = endpoint.net, endpoint.task
                                # Test the frozen endpoint on the original AB cues only.
                                hidden = net.hidden_state(task.probe("AB"), retrieval_k=retrieval_k,
                                                          retrieval_noise=noise)
                                ab_after_ab = recall(checkpoint.net, checkpoint.task, "AB", retrieval_k)
                                ab_recall = recall(net, task, "AB", retrieval_k, retrieval_noise=noise)
                                yield {
                                    "condition": condition, "hopfield_steps": steps,
                                    "retrieval_k": retrieval_k, "c_learned": actual_ac_epochs > 0,
                                    **metadata,
                                    "sparsity": sparsity, "k_active": net.k,
                                    "kwta_mode": kwta_mode,
                                    "hidden_target": target, "sparsity_weight": sparsity_weight,
                                    "n_hidden": n_hidden, "n_pairs": n_pairs, "lr": lr,
                                    "epochs_ab": epochs_ab, "epochs_ac": actual_ac_epochs,
                                    "with_probes": with_probes, "seed": seed,
                                    "test_list": "AB", "test_context": "context1",
                                    "ab_recall": ab_recall, "ab_after_ab": ab_after_ab,
                                    "ab_forgetting": ab_after_ab - ab_recall,
                                    "mean_hidden": float(hidden.mean()),
                                    "fraction_above_half": float((hidden > 0.5).mean()),
                                }


def summarize_conditions(rows):
    """Group identical conditions and training settings across random seeds."""
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in GROUP_FIELDS)
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group in groups.items():
        result = dict(zip(GROUP_FIELDS, key))
        result.update(n_seeds=len({row["seed"] for row in group}), n_observations=len(group), test_list="AB", test_context="context1")
        for metric in METRICS:
            values = np.array([row[metric] for row in group])
            result[metric + "_mean"] = float(values.mean())
            result[metric + "_sd"] = float(values.std(ddof=1)) if len(group) > 1 else 0.0
        summary.append(result)
    return summary
