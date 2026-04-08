"""Random baseline. Picks a random valid-looking action each step."""
from __future__ import annotations

import random
from typing import Optional

from skill_tree_env.models import Action, ActionType, Observation


class RandomAgent:
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Action:
        # Build a soft-valid action pool. We don't enforce hard validity
        # — invalid actions are penalized but not crashing.
        choices = []

        not_introduced_unlocked = [s.id for s in obs.skills if s.is_unlocked and not s.is_introduced]
        introduced = [s.id for s in obs.skills if s.is_introduced]

        if not_introduced_unlocked:
            choices.append(("INTRODUCE", self.rng.choice(not_introduced_unlocked)))
        if introduced:
            choices.append(("PRACTICE", self.rng.choice(introduced)))
            choices.append(("REVIEW",   self.rng.choice(introduced)))
        choices.append(("BREAK", None))

        t, sid = self.rng.choice(choices)
        return Action(type=ActionType(t), skill_id=sid, difficulty=None)
