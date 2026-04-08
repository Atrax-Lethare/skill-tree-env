"""Tests for DQN observation/action encoding."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from agents.dqn.encoder import (
    OBS_DIM,
    N_ACTIONS,
    encode_obs,
    index_to_action,
    valid_action_mask,
)
from skill_tree_env.environment import SkillTreeEnv
from skill_tree_env.models import ActionType


def test_obs_encoding_shape_and_range():
    env = SkillTreeEnv()
    obs = env.reset(task_name="branching_tree")
    vec = encode_obs(obs)
    assert vec.shape == (OBS_DIM,)
    assert vec.dtype == np.float32
    assert np.all(vec >= 0.0)
    assert np.all(vec <= 1.0 + 1e-6)


def test_action_mask_break_always_valid():
    env = SkillTreeEnv()
    obs = env.reset(task_name="linear_chain")
    mask = valid_action_mask(obs)
    assert mask.shape == (N_ACTIONS,)
    assert mask[0]  # BREAK


def test_action_mask_only_unlocked_introduce():
    env = SkillTreeEnv()
    obs = env.reset(task_name="linear_chain")
    mask = valid_action_mask(obs)
    # Only s1 (root) is unlocked at reset → only INTRODUCE for index 0 should be valid
    assert mask[1]  # INTRODUCE skill[0]
    assert not mask[2]  # INTRODUCE skill[1] — locked


def test_index_to_action_round_trip():
    env = SkillTreeEnv()
    obs = env.reset(task_name="branching_tree")
    a0 = index_to_action(0, obs)
    assert a0.type == ActionType.BREAK or a0.type == ActionType.BREAK.value
    a1 = index_to_action(1, obs)
    assert (a1.type == ActionType.INTRODUCE or a1.type == ActionType.INTRODUCE.value)
    assert a1.skill_id == obs.skills[0].id


def test_encoded_dim_matches_constant():
    env = SkillTreeEnv()
    for task in ("linear_chain", "branching_tree", "fragile_learner"):
        obs = env.reset(task_name=task)
        assert encode_obs(obs).shape == (OBS_DIM,)
        assert valid_action_mask(obs).shape == (N_ACTIONS,)
