"""Damage independent checkpoint copies without training or changing biases."""

import numpy as np

DAMAGE_SCOPES = ("encoder", "recurrent", "decoder", "all")


def damage_checkpoint(checkpoint, magnitude=0.1, scope="all", damage_seed=0,
                      checkpoint_seed=0, replicate=0):
    """Return a damaged copy with Gaussian noise scaled by pre-damage matrix RMS."""
    if scope not in DAMAGE_SCOPES:
        raise ValueError(f"Damage scope must be one of {DAMAGE_SCOPES}")
    if not np.isfinite(magnitude) or magnitude < 0:
        raise ValueError("Damage magnitude must be finite and nonnegative")
    for value in (damage_seed, checkpoint_seed, replicate):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError("Damage seeds and replicate must be nonnegative integers")
    # This generator never consumes task, initialization, or training RNG state.
    sequence = np.random.SeedSequence([damage_seed, checkpoint_seed, replicate, 0xDA6A])
    streams = sequence.spawn(3)
    branch = checkpoint.copy()
    matrices = {"encoder": branch.net.W, "recurrent": branch.net.hopfield.W_R,
                "decoder": branch.net.W_out}
    pre_damage_rms = {}
    for (name, weights), stream in zip(matrices.items(), streams):
        rms = float(np.sqrt(np.mean(weights ** 2)))
        pre_damage_rms[name] = rms
        if scope not in (name, "all") or magnitude == 0:
            continue
        rng = np.random.default_rng(stream)
        if name == "recurrent":
            # Mirror independent edges, rather than averaging away noise variance.
            upper = np.triu_indices(len(weights), 1)
            noise = np.zeros_like(weights)
            noise[upper] = rng.normal(0, magnitude * rms, len(upper[0]))
            noise += noise.T
        else:
            noise = rng.normal(0, magnitude * rms, weights.shape)
        weights += noise
    branch.damage = {"damage_scope": scope, "damage_magnitude": float(magnitude),
                     "damage_seed": int(damage_seed), "checkpoint_seed": int(checkpoint_seed),
                     "damage_replicate": int(replicate), "pre_damage_rms": pre_damage_rms}
    return branch
