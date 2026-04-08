"""Typed Pydantic models for the Adaptive Skill Tree environment.

Implements the OpenEnv contract: Action / Observation / StepResult.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ConfigDict


class ActionType(str, Enum):
    """The four pedagogical actions a tutor can take."""
    INTRODUCE = "INTRODUCE"   # Introduce a new skill (must have prereqs satisfied)
    PRACTICE = "PRACTICE"     # Practice an already-introduced skill at chosen difficulty
    REVIEW = "REVIEW"         # Review an already-practiced skill (spaced repetition)
    BREAK = "BREAK"           # Give the student a break (reduces fatigue/frustration)


class Action(BaseModel):
    """Action taken by the tutor agent."""
    model_config = ConfigDict(use_enum_values=True)

    type: ActionType = Field(..., description="One of INTRODUCE / PRACTICE / REVIEW / BREAK.")
    skill_id: Optional[str] = Field(
        None,
        description="ID of the target skill. Required for INTRODUCE / PRACTICE / REVIEW. Ignored for BREAK.",
    )
    difficulty: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="For PRACTICE only: difficulty of the exercise in [0, 1]. Defaults to skill's intrinsic difficulty if omitted.",
    )


class SkillState(BaseModel):
    """Per-skill snapshot included in the observation."""
    id: str
    name: str
    proficiency: float = Field(..., ge=0.0, le=1.0, description="Current learned proficiency in [0, 1].")
    retention: float = Field(..., ge=0.0, le=1.0, description="Estimated current memory strength via Ebbinghaus.")
    stability: float = Field(..., ge=0.0, description="Memory stability S in the Ebbinghaus model.")
    steps_since_practice: int = Field(..., ge=0)
    n_reviews: int = Field(..., ge=0)
    is_unlocked: bool = Field(..., description="True if all prereqs are mastered.")
    is_introduced: bool = Field(..., description="True if the student has at least seen this skill.")
    is_mastered: bool = Field(..., description="True if proficiency * retention >= mastery threshold.")
    prereqs: List[str] = Field(default_factory=list)
    intrinsic_difficulty: float = Field(..., ge=0.0, le=1.0)


class Observation(BaseModel):
    """Observation returned to the tutor agent."""
    task_name: str
    step: int
    max_steps: int
    skills: List[SkillState]
    frustration: float = Field(..., ge=0.0, le=1.0)
    fatigue: float = Field(..., ge=0.0, le=1.0)
    avg_mastery: float = Field(..., ge=0.0, le=1.0)
    n_mastered: int
    n_total: int
    last_action_valid: bool
    last_action_error: Optional[str] = None
    student_quit: bool = False


class StepResult(BaseModel):
    """Result of a single env.step()."""
    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)


class ResetRequest(BaseModel):
    task_name: Optional[str] = Field(None, description="One of: linear_chain, branching_tree, fragile_learner.")
    seed: Optional[int] = None


class StateResponse(BaseModel):
    """Full state snapshot returned by GET /state."""
    task_name: str
    step: int
    max_steps: int
    done: bool
    observation: Observation
    cumulative_reward: float
