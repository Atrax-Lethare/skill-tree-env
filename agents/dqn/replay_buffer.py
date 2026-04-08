"""Simple cyclic replay buffer for DQN."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool
    valid_next_mask: np.ndarray  # which next-state actions are valid (for masked target)


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000) -> None:
        self.capacity = capacity
        self.buf: List[Transition] = []
        self.idx = 0

    def push(self, t: Transition) -> None:
        if len(self.buf) < self.capacity:
            self.buf.append(t)
        else:
            self.buf[self.idx] = t
        self.idx = (self.idx + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = random.sample(self.buf, batch_size)
        obs = np.stack([t.obs for t in batch])
        actions = np.array([t.action for t in batch], dtype=np.int64)
        rewards = np.array([t.reward for t in batch], dtype=np.float32)
        next_obs = np.stack([t.next_obs for t in batch])
        dones = np.array([t.done for t in batch], dtype=np.float32)
        masks = np.stack([t.valid_next_mask for t in batch])
        return obs, actions, rewards, next_obs, dones, masks

    def __len__(self) -> int:
        return len(self.buf)
