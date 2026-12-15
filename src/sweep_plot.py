"""Plot recall and measured hidden activity from a sparsity sweep."""

import numpy as np

from src.sweep import target_label


def plot_conditions(summary, path):
    """Compare AB recall under named conditions for each sparsity and model."""
    import matplotlib.pyplot as plt

    if len({(row.get("retrieval_k"), row.get("damage_scope"), row.get("damage_magnitude"))
            for row in summary if row["condition"] == "perturbation"}) > 1 or len({row.get("retrieval_k") for row in summary}) > 1:
        raise ValueError("Plot one retrieval_k and damage setting at a time")
    if len({(row.get("weight_scope"), row.get("weight_scale"), row.get("noise_sd"))
            for row in summary if row["condition"] == "decay_noise"}) > 1:
        raise ValueError("Plot one weight weakening and retrieval noise setting at a time")
    steps = list(dict.fromkeys(row["hopfield_steps"] for row in summary))
    targets = list(dict.fromkeys(row["hidden_target"] for row in summary))
    conditions = list(dict.fromkeys(row["condition"] for row in summary))
    fractions = sorted({row["sparsity"] for row in summary})
    lookup = {(row["hopfield_steps"], row["hidden_target"], row["sparsity"],
               row["condition"]): row for row in summary}
    fig, axes = plt.subplots(len(steps), len(targets), squeeze=False, sharey=True,
                             figsize=(4.2 * len(targets), 3.8 * len(steps)))
    positions = np.arange(len(fractions))
    width = 0.8 / len(conditions)
    colors = {"baseline": "#286a9d", "interference": "#c36c28", "perturbation": "#5c9242", "decay_noise": "#8357a4"}
    for row_index, step_count in enumerate(steps):
        for column_index, target in enumerate(targets):
            axis = axes[row_index, column_index]
            for index, condition in enumerate(conditions):
                group = [lookup[step_count, target, fraction, condition] for fraction in fractions]
                means = [row["ab_recall_mean"] for row in group]
                deviations = [row["ab_recall_sd"] for row in group]
                offset = (index - (len(conditions) - 1) / 2) * width
                axis.bar(positions + offset, means, width=width, yerr=deviations,
                         capsize=3, label=condition.title(), color=colors[condition])
            model = "Feedforward" if step_count == 0 else f"Hopfield ({step_count} sweeps)"
            axis.set_title(f"{model}; soft target={target_label(target)}")
            axis.set_xticks(positions, [f"{fraction:g}" for fraction in fractions])
            axis.set_xlabel("Hard fraction retained after settling")
            axis.set_ylim(-0.1, 1.2)
            axis.set_ylabel("AB recall: A + context1")
            axis.yaxis.grid(True, alpha=0.2)
            axis.set_axisbelow(True)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Learning conditions: mean +/- sample SD across observations")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def plot_summary(summary, path):
    """Compare model settings with bars showing mean and sample SD across seeds."""
    import matplotlib.pyplot as plt

    steps = list(dict.fromkeys(row["hopfield_steps"] for row in summary))
    targets = list(dict.fromkeys(row["hidden_target"] for row in summary))
    lookup = {(row["hopfield_steps"], row["hidden_target"]): row for row in summary}
    panels = (("ab_after_ab", "AB after AB training"),
              ("ab_after_ac", "AB retained after AC training"),
              ("ac_after_ac", "AC after AC training"),
              ("mean_hidden", "Measured mean hidden activity (final probes)"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    positions = np.arange(len(targets))
    width = 0.8 / len(steps)
    for axis, (metric, title) in zip(axes.flat, panels):
        for index, step_count in enumerate(steps):
            group = [lookup[step_count, target] for target in targets]
            means = [row[metric + "_mean"] for row in group]
            deviations = [row[metric + "_sd"] for row in group]
            offset = (index - (len(steps) - 1) / 2) * width
            label = "Feedforward" if step_count == 0 else f"Hopfield ({step_count} sweeps)"
            axis.bar(positions + offset, means, width=width, yerr=deviations,
                     capsize=2, label=label)
        axis.set_title(title)
        axis.set_ylim(-0.05, 1.05)
        axis.set_xticks(positions, [target_label(target) for target in targets])
    axes[0, 0].legend(frameon=False)
    for axis in axes[-1]:
        axis.set_xlabel("Requested mean activity target (none = no penalty)")
    fig.suptitle("Hidden sparsity sweep: mean +/- sample SD across seeds")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")
