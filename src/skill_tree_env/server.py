"""FastAPI server exposing the OpenEnv HTTP contract.

Endpoints:
  POST /reset  → Observation (and resets the env to a fresh state)
  POST /step   → StepResult
  GET  /state  → StateResponse
  GET  /tasks  → list of available task names (extra, for convenience)
  GET  /health → simple health check
"""
from __future__ import annotations

import os
from typing import List

from fastapi import FastAPI, HTTPException

from .environment import SkillTreeEnv
from .models import Action, Observation, ResetRequest, StateResponse, StepResult
from .tasks import get_all_tasks

app = FastAPI(
    title="Adaptive Skill Tree Curriculum Engine",
    description=(
        "OpenEnv-compliant RL environment that simulates a learner with Ebbinghaus "
        "memory decay, cognitive load, and frustration. The agent acts as the tutor."
    ),
    version="0.1.0",
)

# Single global env instance per server process. OpenEnv envs are typically
# single-tenant; if you need parallelism run multiple containers.
_env = SkillTreeEnv()


@app.get("/")
def root() -> dict:
    return {
        "name": "Adaptive Skill Tree Curriculum Engine",
        "status": "ok",
        "endpoints": ["/reset", "/step", "/state", "/tasks", "/health"],
        "docs": "/docs",
    }

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/tasks")
def tasks() -> dict:
    all_tasks = get_all_tasks()
    return {
        "tasks": [
            {"name": t.name, "description": t.description, "n_skills": len(t.tree), "max_steps": t.max_steps}
            for t in all_tasks.values()
        ]
    }


@app.post("/reset", response_model=Observation)
def reset(req: ResetRequest | None = None) -> Observation:
    try:
        if req is None:
            req = ResetRequest()
        return _env.reset(task_name=req.task_name, seed=req.seed)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/step", response_model=StepResult)
def step(action: Action) -> StepResult:
    try:
        return _env.step(action)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/state", response_model=StateResponse)
def state() -> StateResponse:
    return _env.state()


# Hugging Face Spaces expects the app to listen on $PORT (default 7860).
def main() -> None:
    import uvicorn
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run("skill_tree_env.server:app", host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
