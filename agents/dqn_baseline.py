"""DQN baseline runner.

Loads a trained checkpoint and runs against a live env (HTTP), emitting the
same [START]/[STEP]/[END] log format as inference.py so judges/evaluators
can compare side-by-side.

If no checkpoint exists at the expected path, falls back to a randomly-initialized
network so the script always runs end-to-end (you'll just get random-ish scores).

Usage:
    SKILL_TREE_URL=http://localhost:7860 python -m agents.dqn_baseline
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "client"))

from agents.dqn.encoder import (
    OBS_DIM,
    N_ACTIONS,
    encode_obs,
    index_to_action,
    valid_action_mask,
)
from agents.dqn.network import QNetwork
from skill_tree_client import SkillTreeEnvClient
from skill_tree_env.models import Action

SKILL_TREE_URL = os.getenv("SKILL_TREE_URL")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME")
CHECKPOINT_PATH = os.getenv(
    "DQN_CHECKPOINT",
    str(ROOT / "agents" / "dqn" / "checkpoints" / "dqn_branching_tree.pt"),
)
MODEL_NAME = "dqn-pytorch"
BENCHMARK = "skill_tree"
TASKS = ["linear_chain", "branching_tree", "fragile_learner"]


def log_start(task, env, model):
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step, action, reward, done, error):
    err = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={err}", flush=True)


def log_end(success, steps, score, rewards):
    rs = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rs}", flush=True)


def action_to_str(a: Action) -> str:
    parts = [f"type={a.type if isinstance(a.type, str) else a.type.value}"]
    if a.skill_id is not None:
        parts.append(f"skill={a.skill_id}")
    return "(" + ",".join(parts) + ")"


def load_qnet() -> QNetwork:
    q = QNetwork(OBS_DIM, N_ACTIONS, hidden=128)
    if Path(CHECKPOINT_PATH).exists():
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
        q.load_state_dict(ckpt["state_dict"])
        print(f"[DEBUG] Loaded DQN checkpoint from {CHECKPOINT_PATH}", flush=True)
    else:
        print(f"[DEBUG] No checkpoint at {CHECKPOINT_PATH} — using random init.", flush=True)
    q.eval()
    return q


def greedy_action(q: QNetwork, obs) -> Action:
    vec = encode_obs(obs)
    mask = valid_action_mask(obs)
    with torch.no_grad():
        qv = q(torch.from_numpy(vec).unsqueeze(0)).squeeze(0).numpy()
    qv_masked = np.where(mask, qv, -1e9)
    idx = int(np.argmax(qv_masked))
    return index_to_action(idx, obs)


async def run_task(env: SkillTreeEnvClient, task_name: str, q: QNetwork) -> None:
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)
    try:
        result = await env.reset(task_name=task_name)
        obs = result.observation
        for step in range(1, obs.max_steps + 1):
            action = greedy_action(q, obs)
            r = await env.step(action)
            obs = r.observation
            rewards.append(r.reward or 0.0)
            steps_taken = step
            err = obs.last_action_error if not obs.last_action_valid else None
            log_step(step, action_to_str(action), r.reward or 0.0, r.done, err)
            if r.done:
                score = float(r.info.get("task_score", 0.0))
                break
        success = score >= 0.5
    finally:
        log_end(success=success, steps=steps_taken, score=max(0.0, min(1.0, score)), rewards=rewards)


async def main() -> None:
    if SKILL_TREE_URL:
        env = await SkillTreeEnvClient.from_url(SKILL_TREE_URL)
    elif LOCAL_IMAGE_NAME:
        env = await SkillTreeEnvClient.from_docker_image(LOCAL_IMAGE_NAME)
    else:
        raise RuntimeError("Set SKILL_TREE_URL or LOCAL_IMAGE_NAME.")
    q = load_qnet()
    try:
        for task in TASKS:
            await run_task(env, task, q)
    finally:
        await env.close()


if __name__ == "__main__":
    asyncio.run(main())
