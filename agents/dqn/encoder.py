"""Encode Observation → fixed-length float vector and (action_type, skill_id) ↔ discrete index.

We pad to MAX_SKILLS = 15 (the largest task) so a single network can serve all 3 tasks.

Observation vector layout (per skill, MAX_SKILLS slots):
    [proficiency, retention, stability_norm, steps_since_practice_norm,
     is_unlocked, is_introduced, is_mastered, intrinsic_difficulty]
plus global scalars:
    [frustration, fatigue, step_norm, avg_mastery, n_mastered/n_total, slot_used_flag_count_norm]

Total dim = MAX_SKILLS * 8 + 6 = 126.

Action layout (discrete index):
    0                          → BREAK
    1 .. MAX_SKILLS            → INTRODUCE skill_i
    MAX_SKILLS+1 .. 2*MAX_SKILLS → PRACTICE skill_i
    2*MAX_SKILLS+1 .. 3*MAX_SKILLS → REVIEW skill_i

Total = 1 + 3 * MAX_SKILLS = 46.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from skill_tree_env.models import Action, ActionType, Observation

MAX_SKILLS = 15
PER_SKILL_FEATS = 8
GLOBAL_FEATS = 6
OBS_DIM = MAX_SKILLS * PER_SKILL_FEATS + GLOBAL_FEATS  # 126
N_ACTIONS = 1 + 3 * MAX_SKILLS  # 46


def encode_obs(obs: Observation) -> np.ndarray:
    """Encode an Observation into a fixed-length float32 vector."""
    vec = np.zeros(OBS_DIM, dtype=np.float32)
    n = min(len(obs.skills), MAX_SKILLS)
    for i in range(n):
        s = obs.skills[i]
        base = i * PER_SKILL_FEATS
        vec[base + 0] = s.proficiency
        vec[base + 1] = s.retention
        vec[base + 2] = min(1.0, s.stability / 50.0)  # normalize: stability rarely > 50
        vec[base + 3] = min(1.0, s.steps_since_practice / 50.0)
        vec[base + 4] = float(s.is_unlocked)
        vec[base + 5] = float(s.is_introduced)
        vec[base + 6] = float(s.is_mastered)
        vec[base + 7] = s.intrinsic_difficulty
    g = MAX_SKILLS * PER_SKILL_FEATS
    vec[g + 0] = obs.frustration
    vec[g + 1] = obs.fatigue
    vec[g + 2] = obs.step / max(1, obs.max_steps)
    vec[g + 3] = obs.avg_mastery
    vec[g + 4] = obs.n_mastered / max(1, obs.n_total)
    vec[g + 5] = n / MAX_SKILLS
    return vec


def valid_action_mask(obs: Observation) -> np.ndarray:
    """Boolean mask over the discrete action space. True = action is currently sensible."""
    mask = np.zeros(N_ACTIONS, dtype=bool)
    mask[0] = True  # BREAK is always valid
    n = min(len(obs.skills), MAX_SKILLS)
    for i in range(n):
        s = obs.skills[i]
        # INTRODUCE: only if unlocked and not yet introduced
        if s.is_unlocked and not s.is_introduced:
            mask[1 + i] = True
        # PRACTICE: only if introduced
        if s.is_introduced:
            mask[1 + MAX_SKILLS + i] = True
        # REVIEW: only if introduced
        if s.is_introduced:
            mask[1 + 2 * MAX_SKILLS + i] = True
    # If literally nothing else is sensible, BREAK still is.
    if not mask.any():
        mask[0] = True
    return mask


def index_to_action(idx: int, obs: Observation) -> Action:
    """Decode a discrete action index into a typed Action using the obs's skill IDs."""
    if idx == 0:
        return Action(type=ActionType.BREAK, skill_id=None, difficulty=None)
    n = min(len(obs.skills), MAX_SKILLS)
    if 1 <= idx <= MAX_SKILLS:
        i = idx - 1
        sid = obs.skills[i].id if i < n else (obs.skills[0].id if obs.skills else None)
        return Action(type=ActionType.INTRODUCE, skill_id=sid, difficulty=None)
    if MAX_SKILLS + 1 <= idx <= 2 * MAX_SKILLS:
        i = idx - MAX_SKILLS - 1
        sid = obs.skills[i].id if i < n else (obs.skills[0].id if obs.skills else None)
        return Action(type=ActionType.PRACTICE, skill_id=sid, difficulty=None)
    if 2 * MAX_SKILLS + 1 <= idx <= 3 * MAX_SKILLS:
        i = idx - 2 * MAX_SKILLS - 1
        sid = obs.skills[i].id if i < n else (obs.skills[0].id if obs.skills else None)
        return Action(type=ActionType.REVIEW, skill_id=sid, difficulty=None)
    return Action(type=ActionType.BREAK, skill_id=None, difficulty=None)
