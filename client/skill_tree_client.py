"""Async HTTP client for the Skill Tree environment.

Mirrors the OpenEnv client style: from_url() / from_docker_image() / reset() / step() / state() / close().
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import time
import uuid
from typing import Optional

import httpx

# Allow this client file to be importable both as `client.skill_tree_client`
# and from a flat layout. We import the typed models directly.
try:
    from skill_tree_env.models import Action, Observation, StateResponse, StepResult
except ImportError:  # fallback when src/ isn't on path
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
    from skill_tree_env.models import Action, Observation, StateResponse, StepResult


class SkillTreeEnvClient:
    """Async client. Use SkillTreeEnvClient.from_url(...) or .from_docker_image(...)."""

    def __init__(self, base_url: str, *, owns_container: bool = False, container_id: Optional[str] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=60.0)
        self._owns_container = owns_container
        self._container_id = container_id

    # ----------------------------------------------------------------- factories

    @classmethod
    async def from_url(cls, url: str) -> "SkillTreeEnvClient":
        c = cls(url)
        await c._wait_ready()
        return c

    @classmethod
    async def from_docker_image(cls, image: str, host_port: int = 0) -> "SkillTreeEnvClient":
        """Spin up a local docker container running the env image and connect to it."""
        if host_port == 0:
            host_port = 7860 + (uuid.uuid4().int % 1000)
        name = f"skill-tree-env-{uuid.uuid4().hex[:8]}"
        cmd = [
            "docker", "run", "--rm", "-d",
            "--name", name,
            "-p", f"{host_port}:7860",
            "-e", "PORT=7860",
            image,
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        cid = out.stdout.strip()
        c = cls(f"http://localhost:{host_port}", owns_container=True, container_id=name)
        try:
            await c._wait_ready(timeout=60.0)
        except Exception:
            subprocess.run(["docker", "stop", name], capture_output=True)
            raise
        return c

    # ----------------------------------------------------------------- core API

    async def reset(self, task_name: Optional[str] = None, seed: Optional[int] = None) -> "ResetResult":
        payload = {}
        if task_name is not None:
            payload["task_name"] = task_name
        if seed is not None:
            payload["seed"] = seed
        r = await self._client.post("/reset", json=payload)
        r.raise_for_status()
        obs = Observation(**r.json())
        return ResetResult(observation=obs, done=False)

    async def step(self, action: Action) -> StepResult:
        r = await self._client.post("/step", json=action.model_dump())
        r.raise_for_status()
        return StepResult(**r.json())

    async def state(self) -> StateResponse:
        r = await self._client.get("/state")
        r.raise_for_status()
        return StateResponse(**r.json())

    async def close(self) -> None:
        try:
            await self._client.aclose()
        finally:
            if self._owns_container and self._container_id:
                subprocess.run(["docker", "stop", self._container_id], capture_output=True)

    # ----------------------------------------------------------------- helpers

    async def _wait_ready(self, timeout: float = 30.0) -> None:
        deadline = time.time() + timeout
        last_err: Optional[Exception] = None
        while time.time() < deadline:
            try:
                r = await self._client.get("/health")
                if r.status_code == 200:
                    return
            except Exception as e:
                last_err = e
            await asyncio.sleep(0.5)
        raise RuntimeError(f"Server at {self.base_url} did not become ready: {last_err}")


class ResetResult:
    """Mirror of OpenEnv reset() return shape: .observation, .done."""

    def __init__(self, observation: Observation, done: bool = False) -> None:
        self.observation = observation
        self.done = done
