"""Three task configurations: linear_chain (easy), branching_tree (medium), fragile_learner (hard)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

from .skill_tree import Skill, SkillTree
from .student import StudentParams


@dataclass
class TaskConfig:
    name: str
    description: str
    tree: SkillTree
    student_params: StudentParams
    max_steps: int = 50
    seed: int = 42
    retention_check_delay: int = 8  # how many "idle" steps the grader simulates after end


# ----------------------------------------------------------------- EASY -------

def _linear_chain() -> TaskConfig:
    skills = {
        "s1": Skill("s1", "Counting", [], 0.20),
        "s2": Skill("s2", "Addition", ["s1"], 0.30),
        "s3": Skill("s3", "Subtraction", ["s2"], 0.40),
        "s4": Skill("s4", "Multiplication", ["s3"], 0.55),
        "s5": Skill("s5", "Division", ["s4"], 0.65),
    }
    params = StudentParams(
        base_learn_rate=0.22,
        initial_stability=6.0,
        frustration_per_overload=0.10,
        fatigue_per_step=0.015,
        quit_threshold=0.95,
    )
    return TaskConfig(
        name="linear_chain",
        description="5 arithmetic skills in a strict prerequisite chain. Patient student, slow decay. Easy.",
        tree=SkillTree(skills),
        student_params=params,
        max_steps=50,
        seed=42,
    )


# --------------------------------------------------------------- MEDIUM -------

def _branching_tree() -> TaskConfig:
    skills = {
        # roots
        "arith": Skill("arith", "Basic Arithmetic", [], 0.20),
        "shapes": Skill("shapes", "Basic Shapes", [], 0.20),
        # tier 2
        "fractions": Skill("fractions", "Fractions", ["arith"], 0.40),
        "neg":       Skill("neg",       "Negative Numbers", ["arith"], 0.40),
        "area":      Skill("area",      "Area & Perimeter", ["arith", "shapes"], 0.45),
        # tier 3
        "algebra": Skill("algebra", "Linear Algebra Basics", ["fractions", "neg"], 0.60),
        "geom":    Skill("geom",    "Plane Geometry",        ["area"], 0.55),
        # tier 4
        "linear_eq": Skill("linear_eq", "Linear Equations", ["algebra"], 0.70),
        "trig":      Skill("trig",      "Intro Trigonometry", ["geom"], 0.75),
        # tier 5
        "word_probs": Skill("word_probs", "Word Problems", ["linear_eq", "trig"], 0.80),
    }
    params = StudentParams(
        base_learn_rate=0.18,
        initial_stability=4.0,
        frustration_per_overload=0.18,
        fatigue_per_step=0.025,
        quit_threshold=0.85,
    )
    return TaskConfig(
        name="branching_tree",
        description="10 skills in a branching DAG. Normal student. Tests use of spaced review. Medium.",
        tree=SkillTree(skills),
        student_params=params,
        max_steps=50,
        seed=43,
        retention_check_delay=10,
    )


# ----------------------------------------------------------------- HARD -------

def _fragile_learner() -> TaskConfig:
    skills = {
        "py_basics":    Skill("py_basics",    "Python Basics",         [], 0.25),
        "vars":         Skill("vars",         "Variables & Types",     ["py_basics"], 0.30),
        "control":      Skill("control",      "Control Flow",          ["vars"], 0.40),
        "functions":    Skill("functions",    "Functions",             ["control"], 0.50),
        "lists":        Skill("lists",        "Lists & Tuples",        ["control"], 0.45),
        "dicts":        Skill("dicts",        "Dicts & Sets",          ["lists"], 0.55),
        "strings":      Skill("strings",      "String Methods",        ["control"], 0.50),
        "files":        Skill("files",        "File I/O",              ["functions", "strings"], 0.65),
        "errors":       Skill("errors",       "Exception Handling",    ["functions"], 0.60),
        "modules":      Skill("modules",      "Modules & Imports",     ["functions"], 0.60),
        "oop_basics":   Skill("oop_basics",   "OOP Basics",            ["functions", "dicts"], 0.75),
        "inheritance":  Skill("inheritance",  "Inheritance",           ["oop_basics"], 0.85),
        "comprehensions": Skill("comprehensions", "Comprehensions",    ["lists", "dicts"], 0.70),
        "decorators":   Skill("decorators",   "Decorators",            ["functions", "oop_basics"], 0.90),
        "generators":   Skill("generators",   "Generators",            ["functions", "comprehensions"], 0.85),
    }
    params = StudentParams(
        base_learn_rate=0.14,
        review_learn_rate=0.07,
        initial_stability=2.8,        # decays fast
        stability_growth=1.5,
        review_stability_growth=1.8,
        frustration_per_overload=0.28,
        frustration_per_invalid=0.08,
        fatigue_per_step=0.035,
        quit_threshold=0.75,           # quits more easily
        capability_buffer=0.10,        # less stretch tolerance
    )
    return TaskConfig(
        name="fragile_learner",
        description="15 Python skills, fragile/easily-frustrated student, fast decay. Hard.",
        tree=SkillTree(skills),
        student_params=params,
        max_steps=50,
        seed=44,
        retention_check_delay=12,
    )


# ----------------------------------------------------------------- registry ---

def get_all_tasks() -> Dict[str, TaskConfig]:
    return {
        "linear_chain":   _linear_chain(),
        "branching_tree": _branching_tree(),
        "fragile_learner": _fragile_learner(),
    }


def get_task(name: str) -> TaskConfig:
    tasks = get_all_tasks()
    if name not in tasks:
        raise ValueError(f"Unknown task '{name}'. Choose one of: {list(tasks.keys())}")
    return tasks[name]


DEFAULT_TASK = "branching_tree"
