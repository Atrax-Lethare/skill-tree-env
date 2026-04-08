"""Lean student simulator: Ebbinghaus decay + cognitive load + frustration.

References:
  - Ebbinghaus forgetting curve: R(t) = exp(-Δt / S), where S is memory stability
    and Δt is time since the last review.
  - Stability grows with successful reviews (SuperMemo / spaced repetition family).
  - Cognitive load theory: when task difficulty exceeds the student's current
    capability, intrinsic load grows and the student frustrates.

This is a *lean* model: per-skill proficiency + stability + last-practiced step,
plus two scalars (frustration, fatigue). No mood, no time-of-day effects.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .skill_tree import SkillTree


@dataclass
class StudentParams:
    # --- learning ---
    base_learn_rate: float = 0.18      # how much proficiency goes up on a successful practice
    review_learn_rate: float = 0.08    # smaller proficiency bump on review (already known)
    introduce_init_prof: float = 0.10  # initial proficiency right after INTRODUCE
    # --- cognitive load / failure ---
    capability_buffer: float = 0.15    # how much above current proficiency the student can stretch
    fail_proficiency_penalty: float = 0.04
    # --- Ebbinghaus memory ---
    initial_stability: float = 4.0     # in "steps". Lower = decays faster.
    stability_growth: float = 1.6      # multiplicative growth per successful review
    review_stability_growth: float = 2.0  # reviews grow stability faster than practice
    # --- frustration / fatigue ---
    frustration_per_overload: float = 0.18
    frustration_per_invalid: float = 0.05
    frustration_decay_per_break: float = 0.35
    fatigue_per_step: float = 0.025
    fatigue_decay_per_break: float = 0.50
    quit_threshold: float = 0.85       # if frustration exceeds this, student quits
    # --- mastery ---
    mastery_threshold: float = 0.80    # proficiency * retention >= this → mastered
    # --- noise ---
    noise_std: float = 0.03


class StudentModel:
    """Per-task student instance. All randomness goes through self.rng."""

    def __init__(self, tree: SkillTree, params: StudentParams, seed: int = 0) -> None:
        self.tree = tree
        self.params = params
        self.rng = np.random.default_rng(seed)

        ids = tree.ids()
        self.proficiency: Dict[str, float] = {sid: 0.0 for sid in ids}
        self.stability: Dict[str, float] = {sid: params.initial_stability for sid in ids}
        self.last_practiced: Dict[str, int] = {sid: 0 for sid in ids}
        self.n_reviews: Dict[str, int] = {sid: 0 for sid in ids}
        self.introduced: Dict[str, bool] = {sid: False for sid in ids}

        self.frustration: float = 0.0
        self.fatigue: float = 0.0
        self.current_step: int = 0
        self.quit: bool = False

    # ------------------------------------------------------------------ helpers

    def retention(self, sid: str) -> float:
        """Ebbinghaus retention R(t) = exp(-Δt / S)."""
        if not self.introduced[sid]:
            return 0.0
        dt = max(0, self.current_step - self.last_practiced[sid])
        s = max(self.stability[sid], 1e-6)
        return float(math.exp(-dt / s))

    def effective_proficiency(self, sid: str) -> float:
        """Proficiency degraded by current retention. This is what 'sticks'."""
        return self.proficiency[sid] * self.retention(sid)

    def is_mastered(self, sid: str) -> bool:
        return self.effective_proficiency(sid) >= self.params.mastery_threshold

    def mastered_set(self) -> set:
        return {sid for sid in self.tree.ids() if self.is_mastered(sid)}

    def avg_mastery(self) -> float:
        return float(np.mean([self.effective_proficiency(sid) for sid in self.tree.ids()]))

    def prereq_avg_proficiency(self, sid: str) -> float:
        prereqs = self.tree.get(sid).prereqs
        if not prereqs:
            return 1.0
        return float(np.mean([self.effective_proficiency(p) for p in prereqs]))

    # ------------------------------------------------------------------ actions

    def introduce(self, sid: str) -> Tuple[bool, Optional[str]]:
        sk = self.tree.get(sid)
        if not all(self.is_mastered(p) for p in sk.prereqs):
            self._add_invalid_frustration()
            return False, f"prereqs not mastered for {sid}"
        if self.introduced[sid]:
            self._add_invalid_frustration()
            return False, f"{sid} already introduced"
        self.introduced[sid] = True
        self.proficiency[sid] = self.params.introduce_init_prof
        self.last_practiced[sid] = self.current_step
        self.stability[sid] = self.params.initial_stability
        return True, None

    def practice(self, sid: str, difficulty: Optional[float]) -> Tuple[bool, Optional[str]]:
        if not self.introduced[sid]:
            self._add_invalid_frustration()
            return False, f"{sid} not yet introduced"
        sk = self.tree.get(sid)
        diff = difficulty if difficulty is not None else sk.intrinsic_difficulty
        prereq_avg = self.prereq_avg_proficiency(sid)
        capability = self.proficiency[sid] + self.params.capability_buffer + 0.3 * (prereq_avg - 0.5)
        # cognitive load is overshoot of difficulty over capability
        overload = max(0.0, diff - capability)
        success_prob = 1.0 - min(1.0, 2.0 * overload) - 0.2 * self.fatigue
        success_prob = float(np.clip(success_prob, 0.05, 0.98))
        success = self.rng.random() < success_prob

        if success:
            gain = self.params.base_learn_rate * (1.0 - self.proficiency[sid]) * (0.5 + 0.5 * prereq_avg)
            gain += self.rng.normal(0, self.params.noise_std)
            self.proficiency[sid] = float(np.clip(self.proficiency[sid] + gain, 0.0, 1.0))
            self.stability[sid] *= 1.0 + 0.5 * (self.params.stability_growth - 1.0)
        else:
            self.proficiency[sid] = float(np.clip(
                self.proficiency[sid] - self.params.fail_proficiency_penalty, 0.0, 1.0
            ))

        # frustration from overload always grows a bit when difficulty > capability
        self.frustration = float(np.clip(
            self.frustration + self.params.frustration_per_overload * overload, 0.0, 1.0
        ))
        self.last_practiced[sid] = self.current_step
        return True, None

    def review(self, sid: str) -> Tuple[bool, Optional[str]]:
        if not self.introduced[sid]:
            self._add_invalid_frustration()
            return False, f"{sid} not yet introduced (cannot review)"
        # Review boost: scales with how much retention had decayed (spaced repetition sweet spot).
        ret = self.retention(sid)
        spaced_bonus = 0.5 + 0.5 * (1.0 - ret)  # bigger boost if retention had dropped
        gain = self.params.review_learn_rate * spaced_bonus
        gain += self.rng.normal(0, self.params.noise_std)
        self.proficiency[sid] = float(np.clip(self.proficiency[sid] + gain, 0.0, 1.0))
        self.stability[sid] *= self.params.review_stability_growth
        self.last_practiced[sid] = self.current_step
        self.n_reviews[sid] += 1
        return True, None

    def take_break(self) -> Tuple[bool, Optional[str]]:
        self.frustration = max(0.0, self.frustration - self.params.frustration_decay_per_break)
        self.fatigue = max(0.0, self.fatigue - self.params.fatigue_decay_per_break)
        return True, None

    # ------------------------------------------------------------------ tick

    def tick(self) -> None:
        """Advance simulated time by one step (called once per env.step)."""
        self.current_step += 1
        self.fatigue = float(np.clip(self.fatigue + self.params.fatigue_per_step, 0.0, 1.0))
        if self.frustration >= self.params.quit_threshold:
            self.quit = True

    # ------------------------------------------------------------------ internal

    def _add_invalid_frustration(self) -> None:
        self.frustration = float(np.clip(
            self.frustration + self.params.frustration_per_invalid, 0.0, 1.0
        ))
