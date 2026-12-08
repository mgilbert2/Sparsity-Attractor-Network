"""Compare baseline and interference with the same A + context1 recall test."""

import numpy as np

from src.abac import CONDITIONS, train_ab, train_phase


METRICS = ("ab_recall", "ab_after_ab", "ab_forgetting",
           "mean_hidden", "fraction_above_half")
GROUP_FIELDS = ("condition", "hopfield_steps", "sparsity", "k_active", "kwta_mode",
                "hidden_target", "sparsity_weight", "n_hidden", "n_pairs",
                "lr", "epochs_ab", "epochs_ac", "with_probes")


def sweep_conditions(conditions=CONDITIONS, sparsities=(0.05, 0.1, 0.2, 0.4, 1.0),
                     targets=(None,), seeds=range(5), hopfield_steps=(3,),
                     n_pairs=8, n_hidden=40, lr=0.2, epochs_ab=100, epochs_ac=100,
                     sparsity_weight=1.0, with_probes=True, kwta_mode="recurrent"):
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
                        net, task, history = branch.net, branch.task, branch.history
                        # Measure both conditions on the original AB cues only.
                        hidden = net.hidden_state(task.probe("AB"))
                        ab_after_ab = history[epochs_ab - 1][1]
                        ab_recall = history[-1][1]
                        yield {
                            "condition": condition, "hopfield_steps": steps,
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
        result.update(n_seeds=len(group), test_list="AB", test_context="context1")
        for metric in METRICS:
            values = np.array([row[metric] for row in group])
            result[metric + "_mean"] = float(values.mean())
            result[metric + "_sd"] = float(values.std(ddof=1)) if len(group) > 1 else 0.0
        summary.append(result)
    return summary
