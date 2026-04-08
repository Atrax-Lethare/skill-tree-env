"""Dense reward function with shaping components."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Set

from .student import StudentModel


@dataclass
class RewardWeights:
    mastery_gain: float = 5.0          # weight on Δ avg_mastery
    new_mastered_bonus: float = 1.0    # bonus per skill that crossed mastery threshold
    spaced_review_bonus: float = 0.4   # for reviewing a skill whose retention had dropped
    invalid_action_penalty: float = -0.3
    frustration_penalty: float = 2.0   # weight on Δ frustration (negative contribution)
    quit_penalty: float = -5.0
    time_cost: float = -0.01           # tiny per-step cost
    all_mastered_bonus: float = 2.0


def compute_reward(
    student: StudentModel,
    pre_mastery: float,
    pre_mastered: Set[str],
    pre_frustration: float,
    pre_retention_for_action: float,
    action_was_review: bool,
    valid: bool,
    weights: RewardWeights,
) -> float:
    """Compute a single-step reward.

    Components (all dense, all per-step):
      + Δ average mastery × mastery_gain
      + bonus for each skill that newly crossed the mastery threshold
      + spaced-review bonus when reviewing a decayed skill
      − Δ frustration × frustration_penalty
      − invalid-action penalty
      − tiny per-step time cost
      − big penalty if the student just quit
      + all-mastered terminal bonus
    """
    r = 0.0

    # 1. Mastery gain (the main signal).
    post_mastery = student.avg_mastery()
    r += weights.mastery_gain * (post_mastery - pre_mastery)

    # 2. New skills crossing mastery threshold.
    post_mastered = student.mastered_set()
    newly_mastered = post_mastered - pre_mastered
    r += weights.new_mastered_bonus * len(newly_mastered)

    # 3. Spaced-repetition reward: reviewing a skill whose retention had dropped.
    if action_was_review and valid:
        # pre_retention_for_action close to 1 → no benefit; close to 0 → big benefit
        r += weights.spaced_review_bonus * (1.0 - pre_retention_for_action)

    # 4. Frustration penalty (positive Δ frustration → negative reward).
    r -= weights.frustration_penalty * max(0.0, student.frustration - pre_frustration)

    # 5. Invalid action.
    if not valid:
        r += weights.invalid_action_penalty

    # 6. Time cost.
    r += weights.time_cost

    # 7. Quit terminal penalty.
    if student.quit:
        r += weights.quit_penalty

    # 8. All-mastered bonus.
    if len(post_mastered) == len(student.tree):
        r += weights.all_mastered_bonus

    return float(r)
