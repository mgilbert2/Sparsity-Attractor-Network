"""Weight weakening and fixed evaluation noise, without an elapsed-time model."""

import numpy as np

from src.perturbation import DAMAGE_SCOPES


def weaken_checkpoint(checkpoint, weight_scale=0.9, scope="all"):
    """Copy an AB checkpoint and scale selected matrices, leaving biases unchanged."""
    if scope not in DAMAGE_SCOPES:
        raise ValueError(f"Weight scope must be one of {DAMAGE_SCOPES}")
    if not np.isfinite(weight_scale) or not 0 <= weight_scale <= 1:
        raise ValueError("weight_scale must be finite and between 0 and 1")
    branch = checkpoint.copy()
    matrices = {"encoder": branch.net.W, "recurrent": branch.net.hopfield.W_R,
                "decoder": branch.net.W_out}
    if weight_scale != 1:
        for name, weights in matrices.items():
            if scope in (name, "all"):
                weights *= weight_scale
    return branch


def make_retrieval_noise(n_probes, n_hidden, sweeps, noise_sd=0.1,
                         noise_seed=0, checkpoint_seed=0, replicate=0):
    """Sample fixed [probe, initialization/sweep, neuron] preactivation noise."""
    if not np.isfinite(noise_sd) or noise_sd < 0:
        raise ValueError("noise_sd must be finite and nonnegative")
    for value in (noise_seed, checkpoint_seed, replicate, n_probes, n_hidden, sweeps):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError("Noise seeds, dimensions, and replicate must be nonnegative integers")
    if n_probes < 1 or n_hidden < 1:
        raise ValueError("Noise requires positive probe and neuron counts")
    shape = (n_probes, sweeps + 1, n_hidden)
    if noise_sd == 0:
        return np.zeros(shape)
    # A separate stream leaves task, weight initialization, and training untouched.
    rng = np.random.default_rng(np.random.SeedSequence(
        [noise_seed, checkpoint_seed, replicate, 0xDEC]))
    return rng.normal(0, noise_sd, shape)
