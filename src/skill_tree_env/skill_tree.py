"""Skill DAG: skills with prerequisites and intrinsic difficulty."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass
class Skill:
    id: str
    name: str
    prereqs: List[str] = field(default_factory=list)
    intrinsic_difficulty: float = 0.5  # in [0, 1]


@dataclass
class SkillTree:
    skills: Dict[str, Skill]

    def __post_init__(self) -> None:
        # Validate DAG: all prereqs must exist and there must be no cycles.
        for sid, sk in self.skills.items():
            for p in sk.prereqs:
                if p not in self.skills:
                    raise ValueError(f"Skill {sid} has unknown prereq {p}")
        if self._has_cycle():
            raise ValueError("Skill tree has a cycle")

    def _has_cycle(self) -> bool:
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {sid: WHITE for sid in self.skills}

        def dfs(u: str) -> bool:
            color[u] = GRAY
            for v in self.skills[u].prereqs:
                if color[v] == GRAY:
                    return True
                if color[v] == WHITE and dfs(v):
                    return True
            color[u] = BLACK
            return False

        return any(color[u] == WHITE and dfs(u) for u in self.skills)

    def ids(self) -> List[str]:
        return list(self.skills.keys())

    def get(self, sid: str) -> Skill:
        return self.skills[sid]

    def is_unlocked(self, sid: str, mastered: Set[str]) -> bool:
        """A skill is unlocked when all its prereqs are mastered."""
        return all(p in mastered for p in self.skills[sid].prereqs)

    def unlocked_ids(self, mastered: Set[str]) -> List[str]:
        return [sid for sid in self.skills if self.is_unlocked(sid, mastered)]

    def roots(self) -> List[str]:
        return [sid for sid, sk in self.skills.items() if not sk.prereqs]

    def __len__(self) -> int:
        return len(self.skills)
