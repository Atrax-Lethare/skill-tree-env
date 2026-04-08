"""Run all non-LLM baselines (Random, Heuristic, DQN) against all 3 tasks IN-PROCESS.

No HTTP, no LLM. Useful for filling the README baseline table and for fast
regression checks. Uses SkillTreeEnv directly.

Usage:
    python -m agents.run_all_baselines
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from agents.heuristic_agent import HeuristicAgent
from agents.random_agent import RandomAgent
from skill_tree_env.environment import SkillTreeEnv

TASKS = ["linear_chain", "branching_tree", "fragile_learner"]
N_SEEDS = 3


def run_episode(agent, task_name: str, seed: int) -> float:
    env = SkillTreeEnv()
    obs = env.reset(task_name=task_name, seed=seed)
    if hasattr(agent, "reset"):
        agent.reset()
    score = 0.0
    for _ in range(obs.max_steps):
        action = agent.act(obs)
        result = env.step(action)
        obs = result.observation
        if result.done:
            score = float(result.info.get("task_score", 0.0))
            break
    else:
        # ran out of steps without done — call grader manually via state
        from skill_tree_env.graders import grade
        score = grade(task_name, env.student, env.task)
    return score


def run_dqn_in_process(task_name: str, seed: int) -> float:
    """Try to load a DQN checkpoint and play. Return None if torch missing or no checkpoint."""
    try:
        import torch
        from agents.dqn.encoder import encode_obs, index_to_action, valid_action_mask, OBS_DIM, N_ACTIONS
        from agents.dqn.network import QNetwork
    except ImportError:
        return float("nan")

    ckpt_path = ROOT / "agents" / "dqn" / "checkpoints" / "dqn_branching_tree.pt"
    q = QNetwork(OBS_DIM, N_ACTIONS, hidden=128)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        q.load_state_dict(ckpt["state_dict"])
    q.eval()

    env = SkillTreeEnv()
    obs = env.reset(task_name=task_name, seed=seed)
    score = 0.0
    for _ in range(obs.max_steps):
        vec = encode_obs(obs)
        mask = valid_action_mask(obs)
        with torch.no_grad():
            qv = q(torch.from_numpy(vec).unsqueeze(0)).squeeze(0).numpy()
        qv_masked = np.where(mask, qv, -1e9)
        action = index_to_action(int(np.argmax(qv_masked)), obs)
        result = env.step(action)
        obs = result.observation
        if result.done:
            score = float(result.info.get("task_score", 0.0))
            break
    else:
        from skill_tree_env.graders import grade
        score = grade(task_name, env.student, env.task)
    return score


def main() -> None:
    print("\n=== In-process baseline runner (no HTTP, no LLM) ===\n")
    results: Dict[str, Dict[str, list]] = {a: {t: [] for t in TASKS} for a in ["random", "heuristic", "dqn"]}

    for seed in range(N_SEEDS):
        for task in TASKS:
            results["random"][task].append(run_episode(RandomAgent(seed=seed), task, seed=100 + seed))
            results["heuristic"][task].append(run_episode(HeuristicAgent(), task, seed=100 + seed))
            dqn = run_dqn_in_process(task, seed=100 + seed)
            results["dqn"][task].append(dqn)

    # markdown table
    print(f"\n| Agent | {' | '.join(TASKS)} |")
    print("|---" * (len(TASKS) + 1) + "|")
    for agent_name in ["random", "heuristic", "dqn"]:
        cells = []
        for t in TASKS:
            scores = [s for s in results[agent_name][t] if not (isinstance(s, float) and np.isnan(s))]
            if not scores:
                cells.append("n/a")
            else:
                cells.append(f"{np.mean(scores):.3f} ± {np.std(scores):.3f}")
        print(f"| {agent_name} | {' | '.join(cells)} |")
    print()


if __name__ == "__main__":
    main()
