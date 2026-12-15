"""Copy complete training states so conditions can share one learned AB endpoint."""

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from src.autoencoder import Autoencoder
from src.patterns import Task


@dataclass
class TrainingCheckpoint:
    """Network, task, shuffle RNG, and training protocol at a phase boundary."""

    net: Autoencoder
    task: Task
    rng: np.random.Generator
    with_probes: bool = True
    history: list = field(default_factory=list)

    damage: dict = field(default_factory=dict)

    def copy(self):
        """Return an independent branch with identical parameters and RNG state."""
        # Copy the whole state together, including nested arrays and configuration.
        return deepcopy(self)
