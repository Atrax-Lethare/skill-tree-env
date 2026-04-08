"""Heuristic tutor: a sensible rule-based spaced-repetition strategy.

Strategy:
  1. If frustration > 0.5 → BREAK.
  2. If any introduced-but-not-mastered skill has retention < 0.6 → REVIEW it
     (this is the spaced-repetition sweet spot — review just as it starts to slip).
  3. Else if any unlocked skill has not been introduced → INTRODUCE it.
  4. Else PRACTICE the introduced-unmastered skill with the lowest proficiency.
  5. Else (everything mastered) → BREAK.
"""
from __future__ import annotations

from skill_tree_env.models import Action, ActionType, Observation


class HeuristicAgent:
    def __init__(self, frustration_break_threshold: float = 0.5, review_retention_threshold: float = 0.6) -> None:
        self.fb = frustration_break_threshold
        self.rr = review_retention_threshold

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Action:
        # 1. Break if frustration is high.
        if obs.frustration > self.fb:
            return Action(type=ActionType.BREAK, skill_id=None, difficulty=None)

        # 2. EMERGENCY review: a skill we already mastered is now decaying — protect mastery.
        decaying_mastered = [
            s for s in obs.skills
            if s.is_introduced and s.proficiency >= 0.85 and s.retention < 0.5
        ]
        if decaying_mastered:
            decaying_mastered.sort(key=lambda s: s.retention)
            return Action(type=ActionType.REVIEW, skill_id=decaying_mastered[0].id, difficulty=None)

        # 3. If a partially-learned skill exists, prefer to PRACTICE it to mastery
        #    rather than introducing more material (focus, not breadth).
        in_progress = [s for s in obs.skills if s.is_introduced and not s.is_mastered]
        if in_progress:
            # Practice the closest-to-mastery first (finishing > starting).
            in_progress.sort(key=lambda s: -s.proficiency)
            target = in_progress[0]
            # If retention has slipped quite low on the target itself, review it.
            if target.retention < self.rr:
                return Action(type=ActionType.REVIEW, skill_id=target.id, difficulty=None)
            return Action(type=ActionType.PRACTICE, skill_id=target.id, difficulty=None)

        # 4. Nothing in progress — introduce a new unlocked skill (easiest first).
        not_intro = [s for s in obs.skills if s.is_unlocked and not s.is_introduced]
        if not_intro:
            not_intro.sort(key=lambda s: s.intrinsic_difficulty)
            return Action(type=ActionType.INTRODUCE, skill_id=not_intro[0].id, difficulty=None)

        # 5. Everything mastered (or fully blocked): break.
        return Action(type=ActionType.BREAK, skill_id=None, difficulty=None)
