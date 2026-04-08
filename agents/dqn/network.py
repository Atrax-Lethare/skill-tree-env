"""Small MLP Q-network for the Skill Tree env.

We keep it tiny: 2 hidden layers of 128 ReLU units. Trains in minutes on CPU.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )
        self.obs_dim = obs_dim
        self.n_actions = n_actions

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
