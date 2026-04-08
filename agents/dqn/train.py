"""DQN training loop for the Skill Tree environment.

Trains in-process against a local SkillTreeEnv (no HTTP) for speed.
~50k env steps, double-DQN with target network, epsilon-greedy with action masking.

Usage:
    python -m agents.dqn.train --task branching_tree --steps 50000 --out agents/dqn/checkpoints/dqn_branching_tree.pt
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import List

import numpy as np

# Make src/ importable when run as a script
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from agents.dqn.encoder import (
    OBS_DIM,
    N_ACTIONS,
    encode_obs,
    index_to_action,
    valid_action_mask,
)
from agents.dqn.network import QNetwork
from agents.dqn.replay_buffer import ReplayBuffer, Transition
from skill_tree_env.environment import SkillTreeEnv


def select_action(q: QNetwork, obs_vec: np.ndarray, mask: np.ndarray, epsilon: float, rng: random.Random) -> int:
    if rng.random() < epsilon:
        valid_idxs = np.flatnonzero(mask)
        return int(rng.choice(valid_idxs.tolist()))
    with torch.no_grad():
        qv = q(torch.from_numpy(obs_vec).unsqueeze(0)).squeeze(0).numpy()
    qv_masked = np.where(mask, qv, -1e9)
    return int(np.argmax(qv_masked))


def train(
    task_name: str = "branching_tree",
    total_steps: int = 50_000,
    batch_size: int = 64,
    gamma: float = 0.97,
    lr: float = 5e-4,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_steps: int = 30_000,
    target_sync: int = 500,
    warmup: int = 1_000,
    out_path: str = "agents/dqn/checkpoints/dqn_branching_tree.pt",
    seed: int = 0,
) -> None:
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = SkillTreeEnv()
    q = QNetwork(OBS_DIM, N_ACTIONS, hidden=128)
    q_target = QNetwork(OBS_DIM, N_ACTIONS, hidden=128)
    q_target.load_state_dict(q.state_dict())
    optim = torch.optim.Adam(q.parameters(), lr=lr)
    buf = ReplayBuffer(capacity=50_000)

    obs = env.reset(task_name=task_name)
    obs_vec = encode_obs(obs)
    mask = valid_action_mask(obs)

    ep_returns: List[float] = []
    ep_return = 0.0
    ep_count = 0
    t0 = time.time()

    for step in range(1, total_steps + 1):
        epsilon = max(eps_end, eps_start - (eps_start - eps_end) * step / eps_decay_steps)
        a_idx = select_action(q, obs_vec, mask, epsilon, rng)
        action = index_to_action(a_idx, obs)

        result = env.step(action)
        next_obs = result.observation
        next_vec = encode_obs(next_obs)
        next_mask = valid_action_mask(next_obs)
        ep_return += result.reward

        buf.push(Transition(
            obs=obs_vec, action=a_idx, reward=float(result.reward),
            next_obs=next_vec, done=result.done, valid_next_mask=next_mask,
        ))

        if result.done:
            ep_returns.append(ep_return)
            ep_return = 0.0
            ep_count += 1
            obs = env.reset(task_name=task_name, seed=rng.randint(0, 1_000_000))
            obs_vec = encode_obs(obs)
            mask = valid_action_mask(obs)
        else:
            obs = next_obs
            obs_vec = next_vec
            mask = next_mask

        # learn
        if len(buf) >= max(warmup, batch_size):
            o, a, r, no, d, nm = buf.sample(batch_size)
            o_t = torch.from_numpy(o)
            a_t = torch.from_numpy(a)
            r_t = torch.from_numpy(r)
            no_t = torch.from_numpy(no)
            d_t = torch.from_numpy(d)
            nm_t = torch.from_numpy(nm)

            q_pred = q(o_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                # Double DQN: select with online net, evaluate with target net, mask invalids
                q_next_online = q(no_t)
                q_next_online = q_next_online.masked_fill(~nm_t, -1e9)
                next_a = q_next_online.argmax(dim=1, keepdim=True)
                q_next_target = q_target(no_t).gather(1, next_a).squeeze(1)
                target = r_t + gamma * (1.0 - d_t) * q_next_target
            loss = F.smooth_l1_loss(q_pred, target)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), 5.0)
            optim.step()

        if step % target_sync == 0:
            q_target.load_state_dict(q.state_dict())

        if step % 2000 == 0:
            recent = ep_returns[-20:] if ep_returns else [0.0]
            print(
                f"step={step:6d} eps={epsilon:.3f} eps_done={ep_count} "
                f"recent_return={np.mean(recent):+.2f} buf={len(buf)} "
                f"elapsed={time.time()-t0:.0f}s",
                flush=True,
            )

    # Save checkpoint
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": q.state_dict(),
        "obs_dim": OBS_DIM,
        "n_actions": N_ACTIONS,
        "task_name": task_name,
        "trained_steps": total_steps,
    }, out)
    print(f"Saved checkpoint to {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="branching_tree")
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--out", default="agents/dqn/checkpoints/dqn_branching_tree.pt")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    train(task_name=args.task, total_steps=args.steps, out_path=args.out, seed=args.seed)


if __name__ == "__main__":
    main()
