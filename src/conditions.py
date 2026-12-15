"""Compare isolated learning and damage branches with A + context1 recall."""

import numpy as np

from src.abac import CONDITIONS, recall, train_ab, train_phase
from src.perturbation import damage_checkpoint


METRICS = ("ab_recall", "ab_after_ab", "ab_forgetting",
           "mean_hidden", "fraction_above_half")
GROUP_FIELDS = ("condition", "hopfield_steps", "sparsity", "k_active", "kwta_mode",
                "hidden_target", "sparsity_weight", "n_hidden", "n_pairs",
                "lr", "epochs_ab", "epochs_ac", "with_probes", "retrieval_k",
                "damage_scope", "damage_magnitude", "c_learned")


def sweep_conditions(conditions=("baseline", "interference"), sparsities=(0.05, 0.1, 0.2, 0.4, 1.0),
                     targets=(None,), seeds=range(5), hopfield_steps=(3,),
                     n_pairs=8, n_hidden=40, lr=0.2, epochs_ab=100, epochs_ac=100,
                     sparsity_weight=1.0, with_probes=True, kwta_mode="recurrent",
                     retrieval_ks=(None,), damage_scope="all", damage_magnitude=0.1,
                     damage_seed=0, damage_replicates=1):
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
                        replicates = range(damage_replicates) if condition == "perturbation" else (None,)
                        for replicate in replicates:
                            endpoint = (damage_checkpoint(branch, damage_magnitude, damage_scope,
                                                          damage_seed, seed, replicate)
                                        if condition == "perturbation" else branch)
                            for retrieval_k in retrieval_ks:
                                net, task = endpoint.net, endpoint.task
                                # Test the frozen endpoint on the original AB cues only.
                                hidden = net.hidden_state(task.probe("AB"), retrieval_k=retrieval_k)
                                ab_after_ab = recall(checkpoint.net, checkpoint.task, "AB", retrieval_k)
                                ab_recall = recall(net, task, "AB", retrieval_k)
                                yield {
                                    "condition": condition, "hopfield_steps": steps,
                                    "retrieval_k": retrieval_k, "c_learned": actual_ac_epochs > 0,
                                    "damage_scope": damage_scope if replicate is not None else "none",
                                    "damage_magnitude": damage_magnitude if replicate is not None else 0.0,
                                    "damage_seed": damage_seed if replicate is not None else None,
                                    "damage_replicate": replicate,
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
