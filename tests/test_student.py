"""Tests for the StudentModel: decay, learning, frustration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_tree_env.skill_tree import Skill, SkillTree
from skill_tree_env.student import StudentModel, StudentParams


def _tree():
    return SkillTree({
        "a": Skill("a", "A", [], 0.3),
        "b": Skill("b", "B", ["a"], 0.5),
    })


def test_introduce_then_practice_increases_proficiency():
    s = StudentModel(_tree(), StudentParams(), seed=0)
    ok, _ = s.introduce("a")
    assert ok
    initial = s.proficiency["a"]
    for _ in range(10):
        s.practice("a", None)
        s.tick()
    assert s.proficiency["a"] > initial


def test_introduce_locked_skill_fails():
    s = StudentModel(_tree(), StudentParams(), seed=0)
    ok, err = s.introduce("b")  # b's prereq 'a' not mastered
    assert not ok
    assert err is not None


def test_practice_uninroduced_fails():
    s = StudentModel(_tree(), StudentParams(), seed=0)
    ok, err = s.practice("a", None)
    assert not ok


def test_ebbinghaus_decay_drops_retention():
    s = StudentModel(_tree(), StudentParams(initial_stability=2.0), seed=0)
    s.introduce("a")
    s.practice("a", 0.1)
    s.tick()
    r1 = s.retention("a")
    for _ in range(20):
        s.tick()
    r2 = s.retention("a")
    assert r2 < r1
    assert r2 < 0.5  # decayed substantially


def test_break_reduces_frustration():
    s = StudentModel(_tree(), StudentParams(), seed=0)
    s.frustration = 0.7
    s.take_break()
    assert s.frustration < 0.7


def test_quit_when_frustration_exceeds_threshold():
    p = StudentParams(quit_threshold=0.5)
    s = StudentModel(_tree(), p, seed=0)
    s.frustration = 0.6
    s.tick()
    assert s.quit


def test_review_grows_stability():
    s = StudentModel(_tree(), StudentParams(), seed=0)
    s.introduce("a")
    s.practice("a", 0.1)
    s.tick()
    stab_before = s.stability["a"]
    s.review("a")
    assert s.stability["a"] > stab_before
