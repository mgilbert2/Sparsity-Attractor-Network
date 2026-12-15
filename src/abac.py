"""AB learning with optional AC interference or post-learning weight damage."""

import argparse
from pathlib import Path

import numpy as np

from src.autoencoder import Autoencoder, KWTA_MODES
from src.decay_noise import make_retrieval_noise, weaken_checkpoint
from src.checkpoint import TrainingCheckpoint
from src.patterns import Layout, make_task
from src.perturbation import DAMAGE_SCOPES, damage_checkpoint
from src.recall_evaluation import evaluate_ab_recall


CONDITIONS = ("baseline", "interference", "perturbation", "decay_noise")


def recall(net, task, list_name, retrieval_k=None, retrieval_noise=None):
    """Fraction of probes whose B/C output is nearest the correct item.

    Candidates are all B and C items, so a wrong-list answer counts
    as an error. retrieval_k overrides inhibition only for this evaluation;
    omitted or None uses the network's stored training k. retrieval_noise is
    an optional fixed [probe, initialization/sweep, neuron] preactivation array.
    """
    # The network's B/C output for each probe (A and L given, B/C blank).
    noise_options = {} if retrieval_noise is None else {"retrieval_noise": retrieval_noise}
    y = net.forward(task.probe(list_name), retrieval_k=retrieval_k, **noise_options)[:, task.layout.bc]

    # Squared distance from each output to each of the B and C items.
    candidates = np.vstack([task.B, task.C])
    dist = ((y[:, None, :] - candidates[None, :, :]) ** 2).sum(-1)

    # The correct answer for pair i is B_i, or C_i on the AC list.
    correct = np.arange(task.n_pairs)
    if list_name == "AC":
        correct = correct + task.n_pairs

    # Count a pair as recalled if its nearest candidate is the correct one.
    return float((dist.argmin(1) == correct).mean())


def train_epoch(net, task, list_name, rng, with_probes=True):
    """One pass through a list, one backprop step per pattern, shuffled."""
    full = task.full(list_name)
    inputs = [full]
    # Optionally also train on blank-slot probes, with the full pattern
    # as the target, so the network practices filling in B/C.
    if with_probes:
        inputs.append(task.probe(list_name))
    x = np.vstack(inputs)
    t = np.vstack([full] * len(inputs))
    for i in rng.permutation(len(x)):
        net.train_step(x[i], t[i])


def train_phase(checkpoint, list_name, epochs):
    """Continue a checkpoint in place, preserving its shuffle RNG and protocol."""
    if list_name not in ("AB", "AC"):
        raise ValueError("Training list must be AB or AC")
    if epochs < 0:
        raise ValueError("Training epochs must be nonnegative")
    net, task = checkpoint.net, checkpoint.task
    for _ in range(epochs):
        train_epoch(net, task, list_name, checkpoint.rng, checkpoint.with_probes)
        checkpoint.history.append((list_name, recall(net, task, "AB"),
                                   recall(net, task, "AC")))


def train_ab(n_pairs=8, n_hidden=40, lr=0.2, sparsity=1.0, epochs_ab=100,
             with_probes=True, seed=0, hopfield_steps=3, hidden_target=None,
             sparsity_weight=1.0, kwta_mode="recurrent"):
    """Train AB once and return a complete checkpoint for later conditions."""
    if epochs_ab < 1:
        raise ValueError("AB epochs must be positive")
    task = make_task(n_pairs, Layout(), seed)
    net = Autoencoder(task.layout.size, n_hidden, lr=lr, sparsity=sparsity,
                      seed=seed, hopfield_steps=hopfield_steps,
                      hidden_target=hidden_target, sparsity_weight=sparsity_weight,
                      kwta_mode=kwta_mode)
    checkpoint = TrainingCheckpoint(net, task, np.random.default_rng(seed), with_probes)
    train_phase(checkpoint, "AB", epochs_ab)
    return checkpoint


def run(n_pairs=8, n_hidden=40, lr=0.2, sparsity=1.0, epochs_ab=100,
        epochs_ac=100, with_probes=True, seed=0, hopfield_steps=3,
        hidden_target=None, sparsity_weight=1.0, condition="interference",
        kwta_mode="recurrent", damage_scope="all", damage_magnitude=0.1,
        damage_seed=0, damage_replicate=0, weight_scale=0.9):
    """Train AB, then optionally learn AC or damage an independent AB copy.

    Returns the network, the task, and a history of
    (phase, AB recall, AC recall), one entry per epoch.
    All conditions test AB with A and context1; only interference trains AC.
    History records learning epochs, not the post-damage endpoint.
    decay_noise returns weakened weights; supply explicit retrieval_noise to
    evaluation functions so training cannot inherit a persistent noise setting.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Condition must be one of {CONDITIONS}")
    if epochs_ab < 1 or epochs_ac < 0:
        raise ValueError("AB epochs must be positive and AC epochs nonnegative")
    if condition == "interference" and epochs_ac < 1:
        raise ValueError("Interference requires at least one AC epoch")
    checkpoint = train_ab(
        n_pairs=n_pairs, n_hidden=n_hidden, lr=lr, sparsity=sparsity,
        epochs_ab=epochs_ab, with_probes=with_probes, seed=seed,
        hopfield_steps=hopfield_steps, hidden_target=hidden_target,
        sparsity_weight=sparsity_weight, kwta_mode=kwta_mode)
    if condition == "interference":
        train_phase(checkpoint, "AC", epochs_ac)
    elif condition == "perturbation":
        checkpoint = damage_checkpoint(checkpoint, damage_magnitude, damage_scope,
                                       damage_seed, seed, damage_replicate)
    elif condition == "decay_noise":
        checkpoint = weaken_checkpoint(checkpoint, weight_scale, damage_scope)
    return checkpoint.net, checkpoint.task, checkpoint.history


def print_history(history, every):
    """Print recall for the first epoch and every Nth epoch after."""
    print("epoch  phase  AB     AC")
    for i, (phase, ab, ac) in enumerate(history, 1):
        if i % every == 0 or i == 1:
            print(f"{i:5d}  {phase:5s}  {ab:.2f}   {ac:.2f}")


def plot_history(history, path):
    """Save AB and AC recall by epoch, with a line at the list switch."""
    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(history) + 1)
    ab = [h[1] for h in history]
    ac = [h[2] for h in history]
    switch = sum(1 for h in history if h[0] == "AB")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(epochs, ab, color="black", label="AB")
    ax.plot(epochs, ac, color="black", linestyle="--", label="AC")
    if any(entry[0] == "AC" for entry in history):
        ax.axvline(switch + 0.5, color="gray", linewidth=0.8)
        ax.set_title("Interference: AB then AC")
    else:
        ax.set_title("Baseline: AB training only")
    ax.set_xlabel("epoch")
    ax.set_ylabel("recall")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


def main():
    """Command-line entry point: parse flags, run, print, and plot."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", choices=CONDITIONS, default="interference",
                   help="AB only, AC interference, weight perturbation, or weakening plus retrieval noise")
    p.add_argument("--damage-scope", choices=DAMAGE_SCOPES, default="all")
    p.add_argument("--damage-magnitude", type=float, default=0.1)
    p.add_argument("--damage-seed", type=int, default=0)
    p.add_argument("--damage-replicate", type=int, default=0)
    p.add_argument("--weight-scale", type=float, default=0.9)
    p.add_argument("--noise-sd", type=float, default=0.1)
    p.add_argument("--noise-seed", type=int, default=0)
    p.add_argument("--noise-replicate", type=int, default=0)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--hidden", type=int, default=40)
    p.add_argument("--hopfield-steps", type=int, default=3,
                   help="recurrent sweeps over hidden units (0: plain autoencoder)")
    p.add_argument("--hidden-target", type=float, default=None,
                   help="soft target for mean hidden activity per pattern (0 to 1)")
    p.add_argument("--sparsity-weight", type=float, default=1.0,
                   help="strength of the hidden activity penalty")
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--sparsity", type=float, default=1.0,
                   help="fraction of hidden positions retained by kWTA (1.0 = all)")
    p.add_argument("--kwta-mode", choices=KWTA_MODES, default="recurrent",
                   help="gate initially and after each sweep, or only at readout")
    p.add_argument("--epochs-ab", type=int, default=100)
    p.add_argument("--epochs-ac", type=int, default=100)
    p.add_argument("--no-probes", action="store_true",
                   help="train on full patterns only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--every", type=int, default=10,
                   help="print every N epochs")
    p.add_argument("--plot", type=Path, default=None,
                   help="save a recall curve to this path")
    args = p.parse_args()
    if args.epochs_ab < 1 or args.epochs_ac < 0:
        p.error("AB epochs must be positive and AC epochs nonnegative")
    if args.condition == "interference" and args.epochs_ac < 1:
        p.error("interference requires at least one AC epoch")
    if args.hopfield_steps < 0:
        p.error("--hopfield-steps must be nonnegative")
    if not 0 <= args.sparsity <= 1:
        p.error("--sparsity must be between 0 and 1")
    if args.hidden_target is not None and not 0 <= args.hidden_target <= 1:
        p.error("--hidden-target must be between 0 and 1")
    if not np.isfinite(args.sparsity_weight) or args.sparsity_weight < 0:
        p.error("--sparsity-weight must be finite and nonnegative")
    net, task, history = run(
        n_pairs=args.pairs, n_hidden=args.hidden, lr=args.lr, sparsity=args.sparsity,
        epochs_ab=args.epochs_ab, epochs_ac=args.epochs_ac,
        with_probes=not args.no_probes, seed=args.seed,
        hopfield_steps=args.hopfield_steps, hidden_target=args.hidden_target,
        sparsity_weight=args.sparsity_weight, condition=args.condition,
        kwta_mode=args.kwta_mode, damage_scope=args.damage_scope,
        damage_magnitude=args.damage_magnitude, damage_seed=args.damage_seed,
        damage_replicate=args.damage_replicate, weight_scale=args.weight_scale)
    print(f"condition={args.condition}; AB recall uses A + context1")
    print(f"{net.k} of {args.hidden} hidden positions retained; kWTA={net.kwta_mode}\n")
    print_history(history, args.every)
    noise = None
    if args.condition == "decay_noise":
        noise = make_retrieval_noise(args.pairs, args.hidden, args.hopfield_steps,
                                     args.noise_sd, args.noise_seed, args.seed, args.noise_replicate)
        print(f"weight_scale={args.weight_scale}; scope={args.damage_scope}; biases_scaled=False; "
              f"noise_sd={args.noise_sd} preactivation units; noise_seed={args.noise_seed}; "
              f"noise_replicate={args.noise_replicate}")
    print(f"endpoint AB recall={recall(net, task, 'AB', retrieval_noise=noise):.3f}; "
          f"c_learned={args.condition == 'interference'}")
    if args.condition == "perturbation":
        print(f"damage_scope={args.damage_scope}; damage_magnitude={args.damage_magnitude}; "
              f"damage_seed={args.damage_seed}; damage_replicate={args.damage_replicate}")
    if args.plot:
        plot_history(history, args.plot)


if __name__ == "__main__":
    main()
