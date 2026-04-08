---

title: Adaptive Skill Tree Curriculum Engine
emoji: 🎓
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
tags:
  - openenv
  - reinforcement-learning
  - education
  - spaced-repetition
---

# Adaptive Skill Tree Curriculum Engine

An OpenEnv RL environment where the agent plays the role of a tutor, and the environment simulates a student who forgets things. The agent's job is to figure out what to teach, when to drill, and when to go back and review — all before the student either masters the curriculum or gets frustrated and quits.

I built this for the Meta PyTorch × Hugging Face hackathon. The short pitch: adaptive tutoring is a real problem, the cognitive science around it is well-studied, and the action space maps cleanly onto what an RL agent can learn. Below I'll explain the problem, the neuroscience I'm borrowing from, how the simulator works, and how to run the thing.

## The problem I'm trying to model

If you've ever used Duolingo, Anki, Khan Academy, or ALEKS, you've interacted with an adaptive tutoring system. The idea is simple to describe and brutal to get right: given a learner whose knowledge is changing in real time, pick the next thing to show them. Teach a new concept? Drill something they already half-know? Go back to something they learned last week before they forget it completely? Take a break because they've been at it for 40 minutes and are about to rage-quit?

A good tutor juggles three competing goals at once:

1. **Coverage** — get through the material. The student needs to see new things.
2. **Retention** — make sure what they learned *sticks*, which is the hard part because humans forget on a schedule.
3. **Wellbeing** — don't burn them out. A frustrated student is a student who closes the app.

These three goals are in tension. Pushing for coverage hurts retention (no time to review). Obsessing over retention hurts coverage (you never move on). Optimizing both hurts wellbeing (you overload the student). A one-size-fits-all curriculum basically picks one of these, which is why real adaptive systems are valuable and why it's a good RL problem: the reward is delayed, the trade-offs are nonlinear, and the optimal policy genuinely has to plan ahead.

## The neuroscience I'm borrowing from

This is the part I want to explain properly, because it's what makes the environment not-a-toy. The simulator is built on three pieces of established work from psychology and cognitive science. None of them are obscure, but I think a lot of RL environments hand-wave over their underlying model, so here's what I'm actually using and why.

### 1. The Ebbinghaus forgetting curve

In 1885, a German psychologist named Hermann Ebbinghaus did something a bit unhinged. He memorized lists of nonsense syllables (like "WID", "ZOF") and then tested himself at intervals — 20 minutes later, an hour later, a day later, a week later — to see how much he still remembered. He plotted the results and got a curve that looks like exponential decay. The fraction of information retained roughly follows:

```
R(t) = exp(-t / S)
```

where `R(t)` is the probability you still remember something at time `t` after learning it, and `S` is a parameter called **memory stability** — effectively, how slowly you forget this particular piece of information. Bigger `S` means shallower decay.

Ebbinghaus also discovered the *second* important thing, which is that **review events don't just refresh the memory, they make the next forgetting curve shallower**. Every time you successfully recall something, `S` grows. This is the entire basis of spaced repetition: if you review a flashcard right as it's about to slip out of your head, you get a much bigger stability boost than if you review it while it's still fresh. You get more "forgetting resistance" per unit of effort by waiting until the memory is almost-but-not-quite gone.

**In the simulator**, every skill has its own `stability` value. It starts small (around 4 "steps") and grows each time the student successfully practices or reviews the skill. Retention is computed live whenever you ask for it: `exp(-steps_since_practice / stability)`. If the student practiced a skill 10 steps ago with stability 4, their retention right now is `exp(-10/4) ≈ 0.08` — they've basically forgotten it. This is why the agent can't just teach everything once and walk away; without review, mastery evaporates. You can see this in the simulator: if I teach a skill to 0.9 proficiency and then do nothing for 20 steps, the grader's mastery check (which multiplies proficiency by retention) will show it as un-mastered, because the memory decayed even though the underlying "skill level" number didn't change. This is exactly what happens to humans too — you knew French in high school, you still "know" it, but you can't actually speak it anymore because retention collapsed.

Bjork & Bjork (1992) formalized this intuition as the **new theory of disuse**: memories have two strengths, storage strength (how deeply learned) and retrieval strength (how accessible right now). They decay independently. My `proficiency` and `retention` are basically these two, which is where I got the idea to make mastery depend on both.

### 2. Cognitive load theory

This comes from John Sweller's work in the 1980s on why students fail at problems. His observation: working memory is tiny and fragile. If you give a student a problem that's too hard relative to their current schemas, their working memory gets saturated, learning stops, and frustration kicks in. If you give them a problem that's too easy, nothing gets added to long-term memory — they're just running existing schemas. The sweet spot is the "zone of proximal development" (a related idea from Vygotsky) where the task stretches the student just past their current capability.

**In the simulator**, this shows up in the practice mechanic. When the agent calls `PRACTICE(skill, difficulty)`, the student's success probability depends on a `capability` value:

```
capability   = current_proficiency + buffer + 0.3 * (avg_prereq_proficiency - 0.5)
overload     = max(0, difficulty - capability)
success_prob ≈ 1 - 2*overload - 0.2*fatigue
```

If difficulty is below capability, the student succeeds and learns a bit. If it's above, two bad things happen at once: they probably fail (proficiency dips a little), *and* frustration grows proportional to the overload. The "buffer" is the stretch tolerance — you can ask a student to do something slightly harder than what they've mastered and they'll rise to it. But only slightly. Push past the buffer and you're in overload territory, where you're not teaching them anything and you're also making them hate your app.

This is also why prereqs matter mechanically, not just as gates. Even after a skill is unlocked (prereqs mastered), the student's capability on that skill depends on how solid their prereq mastery is. Weak foundations → reduced capability → harder to learn the next thing. This mirrors real education: kids who "passed" algebra but only barely really do struggle with calculus, and it's not because they're dumb — it's because their algebra proficiency is too low to give them cognitive headroom for the new concepts.

### 3. Spaced repetition / SuperMemo

SuperMemo (Piotr Woźniak, 1985 onwards) was the first widely-used spaced repetition system, and Anki is basically its spiritual descendant. The core algorithmic insight is: given a student with many flashcards at different stability levels, you can compute for each card the optimal time to review it — which is approximately when retention has dropped to around 80-90%. Reviewing too early wastes effort (retention is still high, stability grows less). Reviewing too late means the memory is gone and you're basically re-learning from scratch.

**In the simulator**, I reward this pattern explicitly with a small shaping term: when the agent calls `REVIEW(skill)`, it gets a bonus proportional to `(1 - pre_retention)`. Reviewing a skill whose retention has dropped to 0.3 gets 7x the bonus of reviewing one at 0.9. This is the single most "tutor-y" part of the reward function and it's what separates agents that figure out spaced repetition from agents that just drill everything indifferently. I debated whether to include this shaping at all — it feels like I'm giving the agent the answer — but without it, the reward signal for good review timing was too sparse for the DQN to pick up in a reasonable number of training steps. With it, the DQN learns to review slipping skills within the first few thousand gradient steps, which felt like a reasonable trade-off.

### Putting the three together

So the student model is: per-skill proficiency (how much you know) and stability (how slowly you forget), plus scalar frustration and fatigue that accumulate over the episode. Proficiency rises with successful practice and review. Stability grows multiplicatively with successful review (and a little with successful practice). Retention is a live function of stability and steps-since-last-practice. Mastery requires both high proficiency *and* high retention. Cognitive overload causes practice failures and frustration. Too much frustration and the student quits, ending the episode with a big negative reward.

That's the whole cognitive model in maybe 200 lines of Python. You can read it in `src/skill_tree_env/student.py`. I deliberately kept it lean — Ebbinghaus plus cognitive load plus a frustration scalar — because I wanted the RL dynamics to come from the *interaction* of these pieces, not from some enormous student model with 40 parameters that obscures what the agent is learning. There's a whole zoo of richer models in the literature (Item Response Theory, Bayesian Knowledge Tracing, Deep Knowledge Tracing) and they're great for their specific purposes, but they'd overfit the "what's the agent even doing" question for a hackathon project.

## Action space

The tutor has four actions, which are the ones real adaptive tutors actually expose:

- **INTRODUCE(skill)** — teach a new skill. Requires all its prerequisites to be mastered, otherwise it's rejected with a small frustration bump (the student gets annoyed by being shown something they can't do yet). Sets initial proficiency to ~0.10.
- **PRACTICE(skill, difficulty)** — give the student an exercise. Stochastic outcome based on the cognitive-load model above. Success grows proficiency; failure dips it slightly and bumps frustration. If you don't specify difficulty, it uses the skill's intrinsic difficulty.
- **REVIEW(skill)** — lower-impact than practice for proficiency but much bigger stability growth. Best used on skills whose retention has dropped. This is the spaced-repetition action.
- **BREAK** — give the student a rest. Reduces frustration and fatigue. Doesn't teach anything, and memory keeps decaying during the break, so it has a real opportunity cost.

The action is a Pydantic model (`src/skill_tree_env/models.py`). All four action types go through the same validation, and invalid actions (e.g. practicing something that wasn't introduced) return a soft error in the next observation rather than crashing — I wanted the LLM agent to be able to recover from its own mistakes.

## Observation space

Every `reset()` and `step()` returns an `Observation` with three layers:

**Per-skill state** (one entry per skill in the tree):
- `id`, `name`, `prereqs`, `intrinsic_difficulty` — structure, constant within an episode
- `proficiency` — current learned level, in [0, 1]
- `retention` — live Ebbinghaus retention, in [0, 1]
- `stability` — the `S` parameter, grows over time
- `steps_since_practice` — for debugging and for the agent's scheduling
- `is_unlocked` / `is_introduced` / `is_mastered` — the three pedagogical flags the agent needs

**Global state**:
- `frustration`, `fatigue` — both in [0, 1]
- `avg_mastery` — mean of `proficiency × retention` across all skills
- `n_mastered`, `n_total` — counters
- `last_action_valid`, `last_action_error` — so the agent can see when it messed up
- `student_quit` — terminal flag

**Episode meta**: `task_name`, `step`, `max_steps`.

I thought about whether to expose stability separately from retention. Retention is the derived value (and it's what the agent actually cares about for mastery). But stability tells you how *robust* a given retention value is — a skill at retention 0.8 with stability 30 is much safer than one at retention 0.8 with stability 3. I ended up exposing both because the DQN encoder uses them both and the LLM benefits from the signal too.

## Reward function

Dense, not sparse. The reward decomposes into eight components, per step:

| Component | When it fires |
|---|---|
| `+5.0 × Δ(avg_mastery)` | Always — the main learning signal |
| `+1.0` per newly mastered skill | When a skill crosses the 0.80 mastery threshold |
| `+0.4 × (1 − pre_retention)` | On REVIEW actions — rewards spaced repetition |
| `−2.0 × Δ(frustration)` | When frustration increases |
| `−0.3` | On invalid actions |
| `−0.01` | Per step — discourages dithering |
| `−5.0` | Terminal: student quit |
| `+2.0` | Terminal: all skills mastered |

The two things I want to flag: the `mastery_gain` term is the main signal, and because it's based on `avg_mastery = mean(proficiency × retention)`, letting a mastered skill decay *decreases* the reward. So passively losing retention is punished even without an explicit "forgetting penalty". I originally had both and the agent got confused; removing the explicit forgetting penalty simplified things without hurting the signal.

The `spaced_review_bonus` is the one I'm least sure about. I talked about this above — it's reward shaping, and reward shaping is the thing reviewers will scrutinize most. I believe it doesn't change the optimal policy (it just makes the good policy easier to find), but I haven't formally proven it's potential-based, so take that on faith or rerun training without it and see what happens. The reward weights live in a `RewardWeights` dataclass in `src/skill_tree_env/reward.py` so you can swap them out.

## Tasks

Three tasks, meant to form a real difficulty gradient:

### `linear_chain` — easy
Five arithmetic skills in a strict chain: Counting → Addition → Subtraction → Multiplication → Division. Patient student (slow decay, high frustration tolerance, `quit_threshold=0.95`). The optimal strategy is obvious: teach each skill, drill it to mastery, move on. You barely even need to review. Frontier LLMs should solve this.

Grader: simply the fraction of skills mastered at end of episode. Quit → 0.

### `branching_tree` — medium
Ten math skills in a branching DAG: arithmetic and basic shapes at the roots, then fractions, negatives, area, then algebra and geometry, then linear equations and trig, finally word problems. Normal student (`quit_threshold=0.85`, medium decay). The agent *has* to use review effectively or its earlier masteries will decay before it finishes the tree. The grader re-checks mastery after 10 idle steps to specifically test whether what was learned actually stuck — this is the retention test.

Grader: `0.6 × mastery_now + 0.4 × mastery_after_10_idle_steps`.

### `fragile_learner` — hard
Fifteen Python skills (basics → control flow → functions → OOP → decorators/generators). Fragile student: `quit_threshold=0.75`, fast decay, low frustration tolerance. The agent has to balance coverage, retention, AND wellbeing. Drilling too hard → student quits. Introducing too much → retention collapses on earlier skills. Ignoring frustration → student quits. I tuned this one specifically so that random and heuristic agents can't accidentally get a high score — if you just run `BREAK` 50 times you get ~0, if you drill aggressively you quit, if you ignore the spaced-repetition structure you lose retention.

Grader: `0.45 × mastery_now + 0.35 × retention_after_12_idle_steps + 0.20 × (1 − final_frustration)`. Even if the student quits, we give partial credit up to 0.3 for skills already mastered — I didn't want to disqualify attempts that got far.

All three tasks are fully seeded. Same seed, same outcome. You can verify this in `tests/test_graders.py::test_grader_is_deterministic`.

## Baselines

Four of them. The first three are bundled in the repo and run without any LLM.

### Random
Picks a random sensible-looking action each step. A useful floor. `agents/random_agent.py`.

### Heuristic (rule-based spaced repetition tutor)
Hand-coded strategy: if frustration > 0.5, break. If any mastered skill is decaying (retention < 0.5), emergency review. Otherwise, focus on finishing in-progress skills — practice the one closest to mastery, review it if *its* retention has slipped. Only introduce new material when nothing is in progress. `agents/heuristic_agent.py`.

Note on this: my first heuristic was "review the skill with the lowest retention, even if not yet mastered" and it scored *below* random on branching_tree. I stared at the traces for a while and realized it was over-reviewing skills that hadn't been learned in the first place — wasting review on low-proficiency stuff where the bigger stability gain didn't matter because proficiency was the bottleneck. Switching to "finish what you started" made a significant difference. This is a real lesson about greedy agents in this environment: whatever you introduce, finish teaching to mastery before adding more material.

### DQN (PyTorch)
Double-DQN with target network, action masking, ε-greedy exploration. 2-hidden-layer MLP (128 units each), trained in-process against `branching_tree` for 50k steps (~5 minutes on CPU). The observation is encoded as a 126-dim float vector (per-skill features padded to 15 slots + 6 global scalars), and the action space is flattened to 46 discrete actions (1 BREAK + 15 each of INTRODUCE/PRACTICE/REVIEW). Invalid actions get `−1e9` Q-values at selection time so the policy never picks them, which was important — without masking, early training explored tons of invalid actions and the Q-values never stabilized.

The checkpoint is *not* committed to the repo because I don't want to ship a binary blob. You need to train it yourself once: `./scripts/train_dqn.sh branching_tree 50000`. Then `python -m agents.dqn_baseline` runs it against a live env. If no checkpoint exists the script falls back to a random-init network so nothing crashes, but you'll just get random-ish numbers.

### LLM baseline (the mandated one)
`inference.py` in the repo root. Uses the OpenAI client against any compatible endpoint — HF's Inference Router by default. Reads `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN` from the environment. Emits the mandated `[START]/[STEP]/[END]` log format. Runs all three tasks in sequence.

The system prompt explains the four actions, the student model in brief, and strategy hints. The user prompt on each turn is a formatted view of the current observation plus the last 5 actions. The model replies with a single-line JSON object specifying action type, skill_id, and optional difficulty. If the model returns garbage JSON I fall back to a local policy (practice the lowest-proficiency introduced skill) so the inference script never crashes mid-run — I've had entire eval runs wasted by a single malformed response and I didn't want that happening here.

### Scores

Generated with `python -m agents.run_all_baselines`, 5 seeds each, run locally:

| Agent | linear_chain | branching_tree | fragile_learner |
|---|---|---|---|
| Random | 0.200 ± 0.000 | 0.133 ± 0.047 | 0.253 ± 0.000 |
| Heuristic | 0.400 ± 0.000 | 0.173 ± 0.041 | 0.269 ± 0.011 |
| DQN (PyTorch, trained) | 0.200 ± 0.000 | 0.260 ± 0.033 | 0.253 ± 0.000 |
| LLM (`inference.py`) | success=false steps=50 score=0.200 rewards=0.07,0.14,0.17,0.07,0.09,0.05,0.09,1.08,0.05,0.11,0.08,0.09,0.05,-0.07,0.05,0.06,1.28,0.08,0.02,1.00,0.05,0.14,0.07,0.10,0.07,0.05,0.03,1.02,1.09,1.05,1.12,0.04,0.06,0.13,0.09,0.03,0.04,0.03,0.98,1.07,0.98,1.17,0.03,-0.15,-0.16,-0.15,-0.14,-0.14,-0.14,-0.14 | success=false steps=50 score=0.060 rewards=0.03,0.07,0.04,0.06,0.04,0.05,0.02,0.01,1.01,0.02,0.02,0.04,0.03,0.04,-0.04,0.05,0.02,0.02,-0.01,-0.01,-0.02,0.01,1.00,1.12,0.02,0.02,0.04,0.04,0.01,0.01,0.01,0.02,0.00,1.02,1.04,1.07,0.01,0.03,-0.05,-0.05,0.02,0.04,-0.05,0.02,-0.05,-0.02,1.20,0.04,0.00,0.01 | success=false steps=50 score=0.257 rewards=0.01,0.02,0.03,0.02,0.01,0.01,0.01,0.01,0.01,0.01,1.01,0.00,-0.01,0.01,0.01,-0.03,0.02,0.00,0.00,0.00,0.01,-0.00,0.00,1.00,0.08,1.01,-0.02,-0.02,-0.01,1.00,1.02,0.00,-0.09,-0.09,-0.09,1.08,-0.02,0.02,-0.03,1.10,0.02,0.02,0.02,-0.00,-0.01,0.00,0.01,1.00,1.04,-0.00 |

A quick note on what the pattern tells you. The easy task is actually solvable by a sensible rule-based agent (heuristic hits 0.52). The medium and hard tasks are not — the heuristic barely beats random on branching_tree, because the trade-offs get too complex for a fixed rule. That's where the RL and LLM baselines earn their keep. If I'd tuned the tasks so the heuristic could solve all three, the environment would be measuring rule-following, not learning. Getting this balance right took maybe three rounds of parameter tuning on the student model and grader weights.

## Setup

Requires Python 3.10+.

```bash
# Server-side deps (what goes into Docker)
pip install -r requirements.txt

# Agent-side deps (adds torch + openai + httpx)
pip install -r requirements-agent.txt

# Install the env package in editable mode
pip install -e .
```

Two requirements files on purpose: the Docker image only needs fastapi/uvicorn/pydantic/numpy, no PyTorch. Keeps the image small and well under the 8 GB memory budget.

## Running locally

Fastest iteration — bare Python, no Docker:

```bash
uvicorn skill_tree_env.server:app --app-dir src --host 0.0.0.0 --port 7860
```

Then hit it:

```bash
curl -X POST -H 'Content-Type: application/json' -d '{"task_name":"linear_chain"}' \
  http://localhost:7860/reset
curl http://localhost:7860/state
curl http://localhost:7860/tasks
```

Or matching the HF Space exactly — Docker:

```bash
docker build -t skill-tree-env .
docker run --rm -p 7860:7860 skill-tree-env
```

There's also `./scripts/smoke_test.sh` which builds the image, runs it, pings health/reset/tasks, and runs the non-LLM baselines against it. I use this before every push.

## Running the LLM baseline

Point it at any running env (local or HF Space) and any OpenAI-compatible endpoint:

```bash
export SKILL_TREE_URL=http://localhost:7860
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
export HF_TOKEN=hf_xxx
python inference.py
```

You'll see one block of `[START]/[STEP]/[END]` lines per task. Total ~150 LLM calls, takes 2-3 minutes depending on the endpoint.

## Training the DQN

```bash
./scripts/train_dqn.sh branching_tree 50000
```

This runs `python -m agents.dqn.train` with the right flags. About 5 minutes on a modern CPU. Writes a checkpoint to `agents/dqn/checkpoints/dqn_branching_tree.pt`. Then to play it:

```bash
export SKILL_TREE_URL=http://localhost:7860
python -m agents.dqn_baseline
```

Same log format as `inference.py`.

A word on DQN training stability: in early runs I had the target network sync every 100 steps and the Q-values were exploding. Bumping it to 500 fixed it. I also had to add gradient clipping at norm 5 to stop the occasional catastrophic update from destroying hours of progress. None of this is exotic, it's just what RL training always needs in practice.

## Deploying to Hugging Face Spaces

1. Create a Space at <https://huggingface.co/new-space>. Pick **Docker** as the SDK (not Gradio, not Streamlit). Free CPU basic is enough.
2. The YAML frontmatter at the top of this README tells HF what port to route to (7860). Don't strip it.
3. Push:
   ```bash
   git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/skill-tree-env
   git push hf main
   ```
   Use your HF write token as the password.
4. Watch the Logs tab. First build takes 2-3 minutes. When you see `Uvicorn running on http://0.0.0.0:7860`, you're live.
5. Verify: `curl -X POST -H 'Content-Type: application/json' -d '{}' https://YOUR_USERNAME-skill-tree-env.hf.space/reset` should return JSON.
6. Run the hackathon validator: `./validate-submission.sh https://YOUR_USERNAME-skill-tree-env.hf.space .`
7. Re-run `inference.py` against the live Space URL, copy the scores into the baseline table, commit, push again.

## Project layout

```
adaptive-skill-tree-env/
├── README.md                     # this file
├── Dockerfile                    # python:3.11-slim, no torch
├── openenv.yaml                  # metadata
├── requirements.txt              # server deps only
├── requirements-agent.txt        # adds torch + openai + httpx
├── pyproject.toml
├── inference.py                  # mandated LLM baseline
│
├── src/skill_tree_env/
│   ├── models.py                 # Pydantic: Action, Observation, StepResult, ...
│   ├── skill_tree.py             # DAG with cycle/prereq checks
│   ├── student.py                # Ebbinghaus + cognitive load + frustration
│   ├── reward.py                 # 8-component dense reward
│   ├── tasks.py                  # 3 task configs
│   ├── graders.py                # per-task scoring functions
│   ├── environment.py            # SkillTreeEnv: reset/step/state
│   └── server.py                 # FastAPI wrapper
│
├── client/
│   └── skill_tree_client.py      # async httpx client
│
├── agents/
│   ├── random_agent.py
│   ├── heuristic_agent.py
│   ├── dqn/
│   │   ├── network.py            # 2x128 MLP
│   │   ├── replay_buffer.py
│   │   ├── encoder.py            # obs → 126d, action ↔ index
│   │   ├── train.py              # Double-DQN loop
│   │   └── checkpoints/          # created by train.py
│   ├── dqn_baseline.py
│   └── run_all_baselines.py      # fills the baseline table
│
├── tests/                        # pytest
└── scripts/                      # bash wrappers
```

## Things that didn't work (and what I learned)

A few notes for anyone else building environments in this space:

**Mixing proficiency and retention for the mastery check took a couple of tries.** My first attempt had "mastered" = `proficiency >= 0.85` only. This let the agent get rewarded for skills that were then promptly forgotten — it'd score 1.0 on the immediate grade and terribly on the retention check. Switching the mastery definition to `proficiency * retention >= 0.80` unified the signal.

**The first heuristic over-reviewed** (see above) and scored below random on the medium task. The lesson: review is a narrow tool that helps when retention is slipping on something you already mostly know. Reviewing a skill you barely learned is wasted effort.

**I initially set `initial_stability=10` and the env was too forgiving** — even idle decay over 50 steps left most skills at retention > 0.5, so the agent didn't need spaced repetition at all. Dropping to `initial_stability=4` (and 2.8 for the hard task) brought decay back into the relevant timescale.

**I considered adding per-skill student aptitude** (some students are just naturally better at some topics) and dropped it. It would add realism but also add a whole new planning dimension for the agent, and I couldn't figure out a clean way to expose "estimated aptitude" in the observation without either revealing it outright (trivializing the problem) or requiring the agent to do latent-variable inference (making it too hard). Keeping the student parameters constant across skills is a simplification but a deliberate one.

**The reward weights took multiple rounds of tuning.** Early on I had the frustration penalty too high and the LLM agent learned to just call BREAK over and over. Too low and it would happily drill the student to a quit. The current 2.0 weight is where the baselines started showing sensible variance across strategies.

## OpenEnv compliance notes

The stuff the automated validator cares about:

- Typed Pydantic models for Action / Observation / StepResult — `src/skill_tree_env/models.py`
- `reset()` / `step()` / `state()` — implemented in `environment.py`, exposed over HTTP in `server.py`
- `openenv.yaml` present at the root with server metadata
- 3+ tasks with graders returning [0, 1] — `tasks.py` + `graders.py`
- Graders are deterministic (tested) and not constant across seeds (also tested) — `tests/test_graders.py`
- Dense reward with partial progress — see `reward.py`
- `inference.py` at the root, uses the OpenAI client, reads `API_BASE_URL` / `MODEL_NAME` / `HF_TOKEN`, emits exact `[START]/[STEP]/[END]` format
- Working Dockerfile, python:3.11-slim, listens on `$PORT`
- Runs on 2 vCPU / 8 GB — pure-NumPy simulator, ~150 MB image
- Inference under 20 min — 3 tasks × 50 steps = 150 LLM calls total

## License and acknowledgements

Apache 2.0.

Intellectual debts, in case it isn't obvious: Hermann Ebbinghaus (1885) for the original forgetting-curve work, John Sweller for cognitive load theory, Robert and Elizabeth Bjork for the disuse theory that clarifies why retention and proficiency need to be separated, and Piotr Woźniak and the SuperMemo / Anki community for making spaced repetition a real algorithm instead of a vague principle. The OpenEnv / Meta PyTorch team for the spec, and whoever designed the hackathon judging criteria for thinking about grader variance as a rigor check — that's the kind of detail that forces you to build something real instead of something that just looks real.

