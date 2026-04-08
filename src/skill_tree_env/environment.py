"""Core SkillTreeEnv: implements reset() / step() / state() over the student model."""
from __future__ import annotations

from typing import Optional

from .graders import grade
from .models import (
    Action,
    ActionType,
    Observation,
    SkillState,
    StateResponse,
    StepResult,
)
from .reward import RewardWeights, compute_reward
from .student import StudentModel
from .tasks import DEFAULT_TASK, TaskConfig, get_task


class SkillTreeEnv:
    """Stateful environment. One instance lives in the FastAPI process per Space."""

    def __init__(self) -> None:
        self.task: TaskConfig = get_task(DEFAULT_TASK)
        self.student: StudentModel = StudentModel(self.task.tree, self.task.student_params, seed=self.task.seed)
        self.weights = RewardWeights()
        self.cumulative_reward: float = 0.0
        self.last_action_valid: bool = True
        self.last_action_error: Optional[str] = None
        self._done: bool = False

    # ------------------------------------------------------------------ reset

    def reset(self, task_name: Optional[str] = None, seed: Optional[int] = None) -> Observation:
        if task_name is None:
            task_name = self.task.name
        self.task = get_task(task_name)
        actual_seed = seed if seed is not None else self.task.seed
        self.student = StudentModel(self.task.tree, self.task.student_params, seed=actual_seed)
        self.cumulative_reward = 0.0
        self.last_action_valid = True
        self.last_action_error = None
        self._done = False
        return self._build_observation()

    # ------------------------------------------------------------------ step

    def step(self, action: Action) -> StepResult:
        if self._done:
            obs = self._build_observation()
            return StepResult(observation=obs, reward=0.0, done=True, info={"reason": "episode already done"})

        # snapshot pre-state for reward shaping
        pre_mastery = self.student.avg_mastery()
        pre_mastered = self.student.mastered_set()
        pre_frustration = self.student.frustration

        # for spaced-repetition reward, capture pre-action retention if it's a REVIEW
        pre_retention_for_action = 1.0
        if action.type == ActionType.REVIEW and action.skill_id is not None and action.skill_id in self.student.tree.skills:
            pre_retention_for_action = self.student.retention(action.skill_id)

        # dispatch
        valid, err = self._apply_action(action)
        self.last_action_valid = valid
        self.last_action_error = err

        # advance time (decay, fatigue, quit check)
        self.student.tick()

        # reward
        reward = compute_reward(
            student=self.student,
            pre_mastery=pre_mastery,
            pre_mastered=pre_mastered,
            pre_frustration=pre_frustration,
            pre_retention_for_action=pre_retention_for_action,
            action_was_review=(action.type == ActionType.REVIEW),
            valid=valid,
            weights=self.weights,
        )
        self.cumulative_reward += reward

        # done?
        all_mastered = len(self.student.mastered_set()) == len(self.student.tree)
        out_of_steps = self.student.current_step >= self.task.max_steps
        self._done = self.student.quit or all_mastered or out_of_steps

        obs = self._build_observation()
        info = {
            "cumulative_reward": self.cumulative_reward,
            "valid": valid,
            "error": err,
            "all_mastered": all_mastered,
            "student_quit": self.student.quit,
        }
        if self._done:
            info["task_score"] = grade(self.task.name, self.student, self.task)
        return StepResult(observation=obs, reward=reward, done=self._done, info=info)

    # ------------------------------------------------------------------ state

    def state(self) -> StateResponse:
        return StateResponse(
            task_name=self.task.name,
            step=self.student.current_step,
            max_steps=self.task.max_steps,
            done=self._done,
            observation=self._build_observation(),
            cumulative_reward=self.cumulative_reward,
        )

    # ------------------------------------------------------------------ helpers

    def _apply_action(self, action: Action):
        t = action.type
        # pydantic with use_enum_values=True returns the string; normalize either way
        if isinstance(t, ActionType):
            t = t.value
        if t == ActionType.BREAK.value:
            return self.student.take_break()

        sid = action.skill_id
        if sid is None or sid not in self.student.tree.skills:
            return False, f"unknown or missing skill_id: {sid!r}"

        if t == ActionType.INTRODUCE.value:
            return self.student.introduce(sid)
        if t == ActionType.PRACTICE.value:
            return self.student.practice(sid, action.difficulty)
        if t == ActionType.REVIEW.value:
            return self.student.review(sid)
        return False, f"unknown action type: {t!r}"

    def _build_observation(self) -> Observation:
        skills = []
        mastered_set = self.student.mastered_set()
        for sid in self.student.tree.ids():
            sk = self.student.tree.get(sid)
            skills.append(
                SkillState(
                    id=sid,
                    name=sk.name,
                    proficiency=round(self.student.proficiency[sid], 4),
                    retention=round(self.student.retention(sid), 4),
                    stability=round(self.student.stability[sid], 4),
                    steps_since_practice=max(0, self.student.current_step - self.student.last_practiced[sid]),
                    n_reviews=self.student.n_reviews[sid],
                    is_unlocked=all(p in mastered_set for p in sk.prereqs),
                    is_introduced=self.student.introduced[sid],
                    is_mastered=self.student.is_mastered(sid),
                    prereqs=list(sk.prereqs),
                    intrinsic_difficulty=sk.intrinsic_difficulty,
                )
            )
        return Observation(
            task_name=self.task.name,
            step=self.student.current_step,
            max_steps=self.task.max_steps,
            skills=skills,
            frustration=round(self.student.frustration, 4),
            fatigue=round(self.student.fatigue, 4),
            avg_mastery=round(self.student.avg_mastery(), 4),
            n_mastered=len(mastered_set),
            n_total=len(self.student.tree),
            last_action_valid=self.last_action_valid,
            last_action_error=self.last_action_error,
            student_quit=self.student.quit,
        )
