"""Tests for the SkillTree DAG."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_tree_env.skill_tree import Skill, SkillTree


def test_basic_dag():
    skills = {
        "a": Skill("a", "A", []),
        "b": Skill("b", "B", ["a"]),
        "c": Skill("c", "C", ["a", "b"]),
    }
    tree = SkillTree(skills)
    assert tree.roots() == ["a"]
    assert tree.is_unlocked("a", set())
    assert not tree.is_unlocked("b", set())
    assert tree.is_unlocked("b", {"a"})
    assert tree.is_unlocked("c", {"a", "b"})
    assert len(tree) == 3


def test_unknown_prereq_rejected():
    with pytest.raises(ValueError):
        SkillTree({"a": Skill("a", "A", ["nope"])})


def test_cycle_rejected():
    with pytest.raises(ValueError):
        SkillTree({
            "a": Skill("a", "A", ["b"]),
            "b": Skill("b", "B", ["a"]),
        })


def test_unlocked_ids():
    tree = SkillTree({
        "a": Skill("a", "A", []),
        "b": Skill("b", "B", ["a"]),
        "c": Skill("c", "C", ["b"]),
    })
    assert tree.unlocked_ids(set()) == ["a"]
    assert set(tree.unlocked_ids({"a"})) == {"a", "b"}
    assert set(tree.unlocked_ids({"a", "b"})) == {"a", "b", "c"}
