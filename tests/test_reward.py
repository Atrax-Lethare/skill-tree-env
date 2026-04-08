"""Tests for the reward function."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_tree_env.reward import RewardWeights, compute_reward
from skill_tree_env.skill_tree import Skill, SkillTree
from skill_tree_env.student import StudentModel, StudentParams


def _student():
    tree = SkillTree({"a": Skill("a", "A", [], 0.2), "b": Skill("b", "B", ["a"], 0.5)})
    return StudentModel(tree, StudentParams(), seed=0)


def test_invalid_action_is_penalized():
    s = _student()
    pre_m = s.avg_mastery()
    pre_ms = s.mastered_set()
    pre_f = s.frustration
    s.tick()
    r = compute_reward(s, pre_m, pre_ms, pre_f, 1.0, False, valid=False, weights=RewardWeights())
    assert r < 0


def test_mastery_gain_yields_positive_reward():
    s = _student()
    s.introduce("a")
    pre_m = s.avg_mastery()
    pre_ms = s.mastered_set()
    pre_f = s.frustration
    # force a strong proficiency jump (simulate successful practice)
    s.proficiency["a"] = 0.9
    s.last_practiced["a"] = 0
    s.tick()
    r = compute_reward(s, pre_m, pre_ms, pre_f, 1.0, False, valid=True, weights=RewardWeights())
    assert r > 0


def test_quit_yields_large_negative():
    s = _student()
    pre_m = s.avg_mastery()
    pre_ms = s.mastered_set()
    pre_f = s.frustration
    s.frustration = 0.99
    s.tick()  # triggers quit
    r = compute_reward(s, pre_m, pre_ms, pre_f, 1.0, False, valid=True, weights=RewardWeights())
    assert r <= -3.0


def test_spaced_review_bonus_when_retention_low():
    s = _student()
    s.introduce("a")
    s.practice("a", 0.1)
    pre_m = s.avg_mastery()
    pre_ms = s.mastered_set()
    pre_f = s.frustration
    s.tick()
    r_high_ret = compute_reward(s, pre_m, pre_ms, pre_f, pre_retention_for_action=0.95,
                                action_was_review=True, valid=True, weights=RewardWeights())
    r_low_ret = compute_reward(s, pre_m, pre_ms, pre_f, pre_retention_for_action=0.20,
                               action_was_review=True, valid=True, weights=RewardWeights())
    assert r_low_ret > r_high_ret
