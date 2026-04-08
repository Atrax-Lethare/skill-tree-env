"""End-to-end environment tests via the local SkillTreeEnv (no HTTP)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skill_tree_env.environment import SkillTreeEnv
from skill_tree_env.models import Action, ActionType
from skill_tree_env.tasks import get_all_tasks


def test_reset_returns_clean_observation():
    env = SkillTreeEnv()
    obs = env.reset(task_name="linear_chain")
    assert obs.task_name == "linear_chain"
    assert obs.step == 0
    assert obs.frustration == 0.0
    assert obs.fatigue == 0.0
    assert obs.n_mastered == 0
    assert obs.n_total == 5
    assert all(not s.is_introduced for s in obs.skills)


def test_step_advances_state():
    env = SkillTreeEnv()
    env.reset(task_name="linear_chain")
    result = env.step(Action(type=ActionType.INTRODUCE, skill_id="s1", difficulty=None))
    assert result.observation.step == 1
    assert result.observation.skills[0].is_introduced
    assert result.reward is not None
    assert isinstance(result.done, bool)


def test_invalid_action_does_not_crash():
    env = SkillTreeEnv()
    env.reset(task_name="linear_chain")
    result = env.step(Action(type=ActionType.PRACTICE, skill_id="nope", difficulty=None))
    assert not result.observation.last_action_valid
    assert result.observation.last_action_error is not None


def test_state_endpoint_consistent():
    env = SkillTreeEnv()
    env.reset(task_name="branching_tree")
    env.step(Action(type=ActionType.INTRODUCE, skill_id="arith", difficulty=None))
    state = env.state()
    assert state.task_name == "branching_tree"
    assert state.step == 1
    assert state.observation.skills[0].is_introduced


def test_episode_terminates_within_max_steps():
    env = SkillTreeEnv()
    obs = env.reset(task_name="linear_chain")
    for _ in range(obs.max_steps + 1):
        result = env.step(Action(type=ActionType.BREAK, skill_id=None, difficulty=None))
        if result.done:
            break
    assert result.done


def test_all_tasks_loadable():
    for name in get_all_tasks():
        env = SkillTreeEnv()
        obs = env.reset(task_name=name)
        assert obs.n_total > 0
