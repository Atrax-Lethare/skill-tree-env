"""Per-task graders. Each returns a score in [0.0, 1.0].

Graders are deterministic given the final student state. They simulate a
"retention check" by advancing time forward (no further practice) and re-measuring
proficiency × retention.
"""
from __future__ import annotations

import copy
from typing import Callable, Dict

from .student import StudentModel
from .tasks import TaskConfig


def _simulate_idle_decay(student: StudentModel, n_idle_steps: int) -> StudentModel:
    """Return a deep-copied student advanced n_idle_steps with no actions."""
    s = copy.deepcopy(student)
    for _ in range(n_idle_steps):
        s.tick()
    return s


def grade_linear_chain(student: StudentModel, task: TaskConfig) -> float:
    """Easy: fraction of skills that meet the mastery threshold at end of episode."""
    if student.quit:
        return 0.0
    n = len(student.tree)
    n_mastered = sum(1 for sid in student.tree.ids() if student.is_mastered(sid))
    return float(n_mastered) / float(n)


def grade_branching_tree(student: StudentModel, task: TaskConfig) -> float:
    """Medium: 60% mastery now + 40% retention after a delay (tests spaced review)."""
    if student.quit:
        return 0.0
    n = len(student.tree)
    n_mastered_now = sum(1 for sid in student.tree.ids() if student.is_mastered(sid))
    mastery_now = n_mastered_now / n

    future = _simulate_idle_decay(student, task.retention_check_delay)
    n_mastered_later = sum(1 for sid in future.tree.ids() if future.is_mastered(sid))
    retention_score = n_mastered_later / n

    return float(0.6 * mastery_now + 0.4 * retention_score)


def grade_fragile_learner(student: StudentModel, task: TaskConfig) -> float:
    """Hard: weighted mastery + retention + survival bonus.

    Components:
      - 0.45 * fraction mastered now
      - 0.35 * fraction still mastered after long idle delay
      - 0.20 * survival bonus (1.0 if didn't quit, partial credit otherwise)
    """
    n = len(student.tree)

    if student.quit:
        # Even if they quit, give some partial credit for skills already mastered.
        n_mastered = sum(1 for sid in student.tree.ids() if student.is_mastered(sid))
        return float(0.3 * (n_mastered / n))  # capped at 0.3

    n_mastered_now = sum(1 for sid in student.tree.ids() if student.is_mastered(sid))
    mastery_now = n_mastered_now / n

    future = _simulate_idle_decay(student, task.retention_check_delay)
    n_mastered_later = sum(1 for sid in future.tree.ids() if future.is_mastered(sid))
    retention_score = n_mastered_later / n

    survival = 1.0 - student.frustration  # the calmer the student, the more "survived"
    survival = max(0.0, min(1.0, survival))

    score = 0.45 * mastery_now + 0.35 * retention_score + 0.20 * survival
    return float(max(0.0, min(1.0, score)))


GRADERS: Dict[str, Callable[[StudentModel, TaskConfig], float]] = {
    "linear_chain":    grade_linear_chain,
    "branching_tree":  grade_branching_tree,
    "fragile_learner": grade_fragile_learner,
}


def grade(task_name: str, student: StudentModel, task: TaskConfig) -> float:
    if task_name not in GRADERS:
        raise ValueError(f"No grader for task '{task_name}'")
    score = GRADERS[task_name](student, task)
    return float(max(0.0, min(1.0, score)))
