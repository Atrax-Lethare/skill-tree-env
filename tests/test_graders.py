"""Tests for graders: deterministic, in [0,1], not constant."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_tree_env.environment import SkillTreeEnv
from skill_tree_env.graders import grade
from skill_tree_env.models import Action, ActionType
from skill_tree_env.tasks import get_all_tasks


def _play_random_episode(task_name: str, seed: int) -> float:
    import random
    rng = random.Random(seed)
    env = SkillTreeEnv()
    obs = env.reset(task_name=task_name, seed=seed)
    score = 0.0
    for _ in range(obs.max_steps):
        # random valid-ish action
        introduced = [s.id for s in obs.skills if s.is_introduced]
        unlocked_new = [s.id for s in obs.skills if s.is_unlocked and not s.is_introduced]
        choices = [Action(type=ActionType.BREAK, skill_id=None, difficulty=None)]
        if unlocked_new:
            choices.append(Action(type=ActionType.INTRODUCE, skill_id=rng.choice(unlocked_new), difficulty=None))
        if introduced:
            choices.append(Action(type=ActionType.PRACTICE, skill_id=rng.choice(introduced), difficulty=None))
            choices.append(Action(type=ActionType.REVIEW, skill_id=rng.choice(introduced), difficulty=None))
        action = rng.choice(choices)
        result = env.step(action)
        obs = result.observation
        if result.done:
            score = float(result.info.get("task_score", 0.0))
            break
    else:
        score = grade(task_name, env.student, env.task)
    return score


def test_grader_in_unit_range():
    for name in get_all_tasks():
        s = _play_random_episode(name, seed=1)
        assert 0.0 <= s <= 1.0


def test_grader_is_deterministic():
    for name in get_all_tasks():
        s1 = _play_random_episode(name, seed=42)
        s2 = _play_random_episode(name, seed=42)
        assert abs(s1 - s2) < 1e-9


def test_grader_not_constant_across_seeds():
    """At least one task should produce different scores under different seeds."""
    diffs = []
    for name in get_all_tasks():
        scores = [_play_random_episode(name, seed=s) for s in (1, 2, 3, 4, 5)]
        diffs.append(max(scores) - min(scores))
    assert max(diffs) > 0.01, "All graders returned the same score across seeds — possible exploit"
