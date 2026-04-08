"""LLM baseline inference script for the Adaptive Skill Tree environment.

MANDATORY environment variables:
    API_BASE_URL    LLM endpoint (default: https://router.huggingface.co/v1)
    MODEL_NAME      Model identifier (default: Qwen/Qwen2.5-72B-Instruct)
    HF_TOKEN        API key
    SKILL_TREE_URL  HTTP URL of a running env (preferred), e.g. https://your-space.hf.space
    LOCAL_IMAGE_NAME  OR: name of a local docker image to spin up (used by from_docker_image)

Output format (one block per task):
    [START] task=<task_name> env=skill_tree model=<model>
    [STEP]  step=<n> action=<...> reward=<r> done=<bool> error=<msg|null>
    [END]   success=<bool> steps=<n> score=<s> rewards=<r1,r2,...>
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import textwrap
from typing import List, Optional

from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()

# Make sibling client/ importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "client"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from skill_tree_client import SkillTreeEnvClient  # noqa: E402
from skill_tree_env.models import Action, ActionType  # noqa: E402

# ---------------------------------------------------------------- config -----

API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")

SKILL_TREE_URL = os.getenv("SKILL_TREE_URL")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME")

BENCHMARK = "skill_tree"
TASKS = ["linear_chain", "branching_tree", "fragile_learner"]
TEMPERATURE = 0.3
MAX_TOKENS = 200
SUCCESS_SCORE_THRESHOLD = 0.5

SYSTEM_PROMPT = textwrap.dedent("""
    You are an adaptive tutor. You teach a simulated student a tree of skills.
    The student has cognitive load, frustration, and Ebbinghaus memory decay.
    If you push too hard, the student gets frustrated and quits.
    If you don't review, what they learned will decay and they will not master it.

    Your goal: master as many skills as possible while keeping frustration low.

    On each turn you choose ONE action and reply with ONLY a JSON object on one line.
    Schema:  {"type": "INTRODUCE"|"PRACTICE"|"REVIEW"|"BREAK", "skill_id": "<id or null>", "difficulty": <0..1 or null>}

    Action rules:
      - INTRODUCE(skill_id): introduce a new skill. ALL prereqs must already be mastered.
      - PRACTICE(skill_id, difficulty): practice an introduced skill. Difficulty 0..1; if null, uses skill's intrinsic.
      - REVIEW(skill_id): review an introduced skill. Best when retention has dropped (spaced repetition).
      - BREAK: rest. Reduces frustration and fatigue. Use when frustration > 0.5.

    Strategy hints:
      - Start with root skills (no prereqs). PRACTICE them until proficiency >= 0.85.
      - Once a skill is mastered, INTRODUCE the next unlocked skill.
      - Periodically REVIEW skills whose retention has dropped below 0.7 (the spaced-repetition sweet spot).
      - Take a BREAK if frustration crosses 0.5.
      - NEVER repeat INTRODUCE on an already-introduced skill — it's invalid and frustrates the student.
""").strip()


# ---------------------------------------------------------------- logging ----

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------- prompting --

def summarize_obs(obs) -> str:
    lines = [
        f"Task: {obs.task_name}  step={obs.step}/{obs.max_steps}",
        f"frustration={obs.frustration:.2f}  fatigue={obs.fatigue:.2f}  avg_mastery={obs.avg_mastery:.2f}  mastered={obs.n_mastered}/{obs.n_total}",
        "Skills:",
    ]
    for s in obs.skills:
        flags = []
        if s.is_mastered:    flags.append("MASTERED")
        elif s.is_introduced: flags.append("learning")
        elif s.is_unlocked:   flags.append("UNLOCKED")
        else:                 flags.append("locked")
        lines.append(
            f"  {s.id} [{s.name}] prof={s.proficiency:.2f} ret={s.retention:.2f} "
            f"prereqs={s.prereqs} diff={s.intrinsic_difficulty:.2f} {','.join(flags)}"
        )
    if obs.last_action_error:
        lines.append(f"Last action error: {obs.last_action_error}")
    return "\n".join(lines)


def parse_action(text: str, obs) -> Action:
    """Parse LLM JSON output into a typed Action. Falls back gracefully."""
    text = (text or "").strip()
    # extract first {...} block
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            t = str(obj.get("type", "")).upper()
            if t in (ActionType.INTRODUCE.value, ActionType.PRACTICE.value, ActionType.REVIEW.value, ActionType.BREAK.value):
                sid = obj.get("skill_id")
                if isinstance(sid, str) and sid.strip().lower() == "null":
                    sid = None
                diff = obj.get("difficulty")
                if isinstance(diff, str):
                    try:
                        diff = float(diff)
                    except ValueError:
                        diff = None
                return Action(type=ActionType(t), skill_id=sid, difficulty=diff)
        except (json.JSONDecodeError, ValueError):
            pass

    # fallback: PRACTICE the lowest-proficiency unlocked introduced skill, else INTRODUCE first unlocked
    introduced_unmastered = [s for s in obs.skills if s.is_introduced and not s.is_mastered]
    if introduced_unmastered:
        target = min(introduced_unmastered, key=lambda s: s.proficiency)
        return Action(type=ActionType.PRACTICE, skill_id=target.id, difficulty=None)
    not_introduced = [s for s in obs.skills if s.is_unlocked and not s.is_introduced]
    if not_introduced:
        return Action(type=ActionType.INTRODUCE, skill_id=not_introduced[0].id, difficulty=None)
    return Action(type=ActionType.BREAK, skill_id=None, difficulty=None)


def action_to_str(a: Action) -> str:
    parts = [f"type={a.type if isinstance(a.type, str) else a.type.value}"]
    if a.skill_id is not None:
        parts.append(f"skill={a.skill_id}")
    if a.difficulty is not None:
        parts.append(f"diff={a.difficulty:.2f}")
    return "(" + ",".join(parts) + ")"


def get_model_action(client: OpenAI, obs, history: List[str]) -> Action:
    user_prompt = (
        summarize_obs(obs)
        + "\n\nRecent actions:\n"
        + ("\n".join(history[-5:]) if history else "(none)")
        + "\n\nReply with ONE JSON action object on a single line."
    )
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        return parse_action(text, obs)
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return parse_action("", obs)


# ---------------------------------------------------------------- main loop --

async def run_task(env: SkillTreeEnvClient, task_name: str, llm: OpenAI) -> None:
    rewards: List[float] = []
    history: List[str] = []
    steps_taken = 0
    score = 0.0
    success = False
    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)
    try:
        reset_result = await env.reset(task_name=task_name)
        obs = reset_result.observation
        max_steps = obs.max_steps

        for step in range(1, max_steps + 1):
            action = get_model_action(llm, obs, history)
            result = await env.step(action)
            obs = result.observation
            r = result.reward or 0.0
            rewards.append(r)
            steps_taken = step

            err = obs.last_action_error if not obs.last_action_valid else None
            log_step(step=step, action=action_to_str(action), reward=r, done=result.done, error=err)
            history.append(f"step {step}: {action_to_str(action)} -> r={r:+.2f}")

            if result.done:
                score = float(result.info.get("task_score", 0.0))
                break
        else:
            # ran out of steps without done — fetch state for grader
            state = await env.state()
            score = float(state.observation.avg_mastery)  # rough fallback
        score = max(0.0, min(1.0, score))
        success = score >= SUCCESS_SCORE_THRESHOLD
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


async def main() -> None:
    if SKILL_TREE_URL:
        env = await SkillTreeEnvClient.from_url(SKILL_TREE_URL)
    elif LOCAL_IMAGE_NAME:
        env = await SkillTreeEnvClient.from_docker_image(LOCAL_IMAGE_NAME)
    else:
        raise RuntimeError(
            "Set SKILL_TREE_URL (preferred) or LOCAL_IMAGE_NAME to point at a running env."
        )

    llm = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    try:
        for task_name in TASKS:
            await run_task(env, task_name, llm)
    finally:
        try:
            await env.close()
        except Exception as e:
            print(f"[DEBUG] env.close() error: {e}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
