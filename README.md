# OrbitGuard

**Adaptive safety margins for multi-agent satellite collision avoidance: a research simulator and MARL framework.**

OrbitGuard asks whether a satellite's safety margin should adapt to sensing uncertainty, local traffic density and
estimated encounter risk, instead of being a fixed threshold. It simulates a 15-satellite slice of a real Starlink
shell, trains a shared multi-agent PPO (MAPPO) policy to avoid collisions while saving fuel, filters every joint
maneuver through a safety shield, and evaluates the result under four zero-shot distribution shifts with a
pre-registered, frozen protocol.

> **Simulation only.** OrbitGuard is a course research project (EECS 4720/5720, University of Toledo). Nothing here
> is flight software, an operational collision-avoidance tool, or a guarantee of real-world safety.

![The replay tool: a trained policy with the safety shield, 15 satellites, all nominal at T+155 min](report/figures/replay_trained_shield.png)

---

## Results at a glance

550 held-out test episodes: 5 models × 5 conditions × 10 matched scenario seeds (× 3 training seeds for the learned
models). The full write-up, with tables, figures and limitations, is in
[`report/orbitguard_final_report.tex`](report/orbitguard_final_report.tex).

| Finding | Result |
|---|---|
| **Adaptive vs. fixed margin** (the central question) | **Inconclusive.** Neither collided (0/150 each). The largest gap, under 3× sensing noise (collision-or-unsafe rate 0.27 vs 0.47), is not significant (Wilcoxon p = 0.094; Holm 0.469) and costs +0.88 m/s of fleet Δv per episode. |
| **Why so similar** | The adaptive margin sat at its uncertainty-only floor (~1,071 m) in about 99 % of decision steps outside the density shift, so the density and risk terms were almost never active. |
| **Safety shield** (ablation) | **Clear effect.** 0/150 collision episodes with the shield vs 13/150 without; lower collision-or-unsafe rate in all five conditions, significant after a post-hoc Holm correction under normal and simultaneous-conjunction conditions. Costs 0.17–1.80 m/s more fuel per episode. |
| **vs. non-learned baselines** | Lower collision-or-unsafe rate than No-Maneuver in 5/5 conditions and Rule-Based in 4/5, at a higher fuel cost. No-Maneuver collided in 13 of 50 episodes. |
| **Graceful degradation under shift** | Not demonstrated. |

A well-characterised null result: the evidence and the reasons the adaptive margin rarely adapted are documented in
the report and in [`docs/OrbitGuard_progress.md`](docs/OrbitGuard_progress.md) §0c.

---

## What's inside

**Physics and scenarios** (`orbit_guard/physics`, `orbit_guard/scenarios`, `orbit_guard/sensing`)
- Two-body + J2 dynamics, vectorised fixed-step RK4 (10 s physics step, 60 s control step, 6 h episodes).
- Initial orbits sampled from distributions fitted to a frozen CelesTrak snapshot of the Starlink 53° shell
  (3,002 satellites, [`data/TLE_snapshot_53deg_shell.csv`](data/TLE_snapshot_53deg_shell.csv)).
- Controlled conjunction injection (time and miss distance chosen first, then propagated backward).
- Gaussian sensing noise (100 m, 0.1 m/s); ground truth, observations and beliefs are kept on separate code paths.
- Validated against Skyfield (< 0.08 m over 6 h, two-body) and the analytic J2 nodal-regression rate (0.5 %).

**Conjunction assessment and the adaptive margin** (`orbit_guard/conjunction`, `orbit_guard/safety/adaptive_margin.py`)
- All-pairs screening over a 30 min lookahead with quadratic refinement of the closest approach.
- A bounded logistic risk proxy (not a calibrated collision probability).
- `d_safe = clip(d_base · (1 + α·Σ + β·ρ + γ·R), 200 m, 5000 m)`, adapting to uncertainty Σ, local density ρ and risk R.

**Joint-action safety shield** (`orbit_guard/safety/shield.py`, `repair_search.py`)
- Checks the satellites' combined proposal for collisions, new conjunctions, worsened risk, margin violations and
  mission limits before anything is applied.
- Repairs only the satellites involved: exact search up to 4 satellites (6⁴ combinations), beam search above.
- Belief-only, deterministic, active during training; never falls back to "do nothing" automatically.

**Multi-agent RL** (`orbit_guard/rl`)
- PettingZoo environment, RLlib MAPPO with one shared 128×128 actor and a 256×256 centralised critic
  (centralised training, decentralised execution).
- 6 discrete maneuver intents mapped to RTN impulses; 54-value local observation with risk-ranked neighbours.
- Reward: safety (minimum pairwise margin) + mission (orbital-element deviation from a no-maneuver shadow) − fuel −
  coordination, with a −100 collision penalty.

**Experiments** (`orbit_guard/evaluation`, `orbit_guard/tuning`, `scripts/`)
- Five models from one config key: No-Maneuver, Rule-Based, Fixed-Margin MAPPO, Adaptive MAPPO, Adaptive MAPPO
  without shield.
- Four zero-shot shifts: 3× noise, density (clustered phases), simultaneous conjunctions, capability reduction.
- Disjoint training / validation / test seed pools, a validation grid search, and a **one-way freeze** (commit,
  config digest and actor hashes) before the test pool can be read.
- Paired Wilcoxon tests, Holm correction, cluster bootstrap; every episode log carries full provenance.

**Replay tool** (`orbit_guard/visualization`)
- A Dash/Plotly app that plays recorded episodes in the browser with no live training or inference: a 3D globe,
  conjunction lines, event markers, fuel and risk panels, a per-satellite inspector, and side-by-side lanes for
  no avoidance / untrained / trained policies with the shield on or off.

---

## Getting started

### Requirements

- Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Node.js (only for the replay tool's JavaScript unit tests)
- A few GB of disk: PyTorch and Ray are pulled in

### Install

```bash
git clone https://github.com/lehoangbaoduy/OrbitGuard.git
cd OrbitGuard
uv sync --extra viz        # core + replay tool (dash, plotly) + dev tools
```

### Run the tests

```bash
uv run --extra viz pytest  # ~1,730 tests, about 8 minutes; includes acceptance suites A–G
uv run ruff check .
```

Without Node.js, set `OG_ALLOW_NO_NODE=1` to skip the JavaScript tests instead of failing. Without the `viz` extra,
the plotly-dependent tests are skipped silently.

### Watch the replay demo

The recorded episodes (35 traces across 7 scenarios) and the final test log ship as a separate **replay bundle**,
not in git. With the bundle unpacked:

```bash
uv run --extra viz python -m orbit_guard.visualization.app \
    --episodes /path/to/orbitguard_replay_bundle/episodes \
    --reference-log /path/to/orbitguard_replay_bundle/reference_test_episodes.jsonl \
    --port 8050
```

Then open <http://127.0.0.1:8050>. The showcase scenarios were picked from validation and development seeds after
seeing their outcomes: they illustrate the system and are not evidence.

### Train a policy

A quick two-satellite run (the Phase 3 sanity gate recipe):

```bash
uv run python -m orbit_guard.rl.training --agents 2 --iterations 80 --seed 0 \
    --num-env-runners 4 --no-shield --checkpoint-dir runs/gate_s0
```

It prints per-iteration returns and judges the policy against the no-maneuver baseline. See
`python -m orbit_guard.rl.training --help` for margin, shield, critic and reward options.

### Reproduce the full study

The final results came from this pipeline. It is compute-heavy (the nine 15-satellite trainings took about 8 hours
on one workstation).

```bash
# 1. Validation grid search; freezes the winner to <out>/tuned.yaml
uv run python -m orbit_guard.tuning.grid_search --score extended --out-dir ~/orbitguard_runs/grid

# 2. Nine trainings: adaptive / fixed-margin / no-shield × seeds 0–2 (resumable queue)
RUNS=~/orbitguard_runs/runs OVERLAY=~/orbitguard_runs/grid/tuned.yaml scripts/queue_n15.sh

# 3. Validation pass → one-way freeze → final-test sweep → tables
OVERLAY=~/orbitguard_runs/grid/tuned.yaml scripts/run_experiments.sh ~/orbitguard_runs/runs ~/orbitguard_runs/experiments

# 4. Re-record the replay traces against the freeze
uv run --extra viz python scripts/record_replay_traces.py --runs-dir ~/orbitguard_runs/runs \
    --out ~/orbitguard_runs/replay --overlay ~/orbitguard_runs/grid/tuned.yaml \
    --freeze-snapshot ~/orbitguard_runs/experiments/frozen.json --baseline no_maneuver
```

The freeze refuses uncommitted changes under `orbit_guard/`, `configs/`, `scripts/` or `data/`, and the test sweep
refuses anything that does not match it. A fresh clone of the frozen commit reproduced all 660 validation and test
episodes identically and the result tables byte for byte. Reproduction needs the repository **plus** the training
checkpoints and `tuned.yaml`, which are not in git.

Tables from any episode log: `uv run --extra viz python -m orbit_guard.evaluation.results --episodes <log.jsonl> --out-dir <dir>`.

---

## Configuration

Everything is driven by [`configs/default.yaml`](configs/default.yaml): simulation steps, sensing noise, risk and
margin coefficients, RL hyperparameters, reward weights, shield search limits, the five models, the shift
magnitudes and the seed protocol. Switching `experiment.model` is the only change needed to run a different
baseline. Tuned values travel only through a hashed overlay (`--overlay tuned.yaml`), which every run records in its
`run_config.json` sidecar.

---

## Repository layout

```
orbit_guard/
  physics/        two-body + J2 dynamics, RK4, frames (COE ↔ Cartesian, RTN), mission deviation
  scenarios/      constellation sampling from the TLE snapshot, conjunction injection
  sensing/        noise model and belief states
  conjunction/    screening, closest approach (TCA), collision detection, risk proxy
  safety/         adaptive margin, maneuver mapper, joint-action shield, repair search
  rl/             PettingZoo env, observations, reward, MAPPO/CTDE training, run provenance
  evaluation/     baselines, shifts, seed pools, sweep runner, freeze, statistics, result tables
  tuning/         validation grid search, fixed-margin calibration
  visualization/  Dash replay app (Python callbacks + JS stage under assets/)
configs/          default.yaml (reference config), train/validation/test splits and seed pools
data/             frozen TLE snapshot of the Starlink 53° shell
scripts/          training queue, experiment pipeline, replay recorder
tests/            ~1,730 tests: unit, acceptance A–G, JS unit tests (node --test)
docs/             PRD, progress tracker with every decision and deviation, technical guide
report/           midterm report and final report (LaTeX) with figures and their generator
```

## Documentation

- [`docs/OrbitGuard_Final_PRD_v1.md`](docs/OrbitGuard_Final_PRD_v1.md): the product requirements, including the
  claims the project may and may not make (§51).
- [`docs/OrbitGuard_progress.md`](docs/OrbitGuard_progress.md): the implementation tracker, results (§0c), every
  design decision (§3) and deviation (§9).
- [`docs/OrbitGuard_Technical_Guide.md`](docs/OrbitGuard_Technical_Guide.md): a beginner's guide to the concepts.
- [`report/`](report/): the midterm report (`orbitguard_report.tex`, `IEEE_OrbitGuard.pdf`) and the final report
  (`orbitguard_final_report.tex`). Figures regenerate with
  `uv run --with matplotlib python report/figures/make_figures.py` (needs the replay bundle's test log).

## Limitations

Three training seeds and 10 scenario seeds per condition (low statistical power); 15 satellites only; two-body + J2
physics without drag or higher harmonics; impulsive burns; Gaussian noise of fixed size; a risk proxy rather than a
calibrated collision probability; and a shield that acts on noisy beliefs and is not a guarantee. The full list,
with future work, is in the final report and the progress doc.

## Team

- **Hoang Bao Duy Le**: simulator, sensing, adaptive margin, environment, safety shield, training at N = 15,
  experimental pipeline, statistics, replay tool and the reports.
- **Kenneth Beach**: astrophysics: TLE characterisation, frames, equations of motion, physics validation and
  sign-off of the physical parameters.
- **Alex Munn**: conjunction screening, closest-approach interpolation, collision detection, risk proxy, and early
  work on the reward and MAPPO pipeline.

Course: EECS 4720/5720, University of Toledo, instructed by Ashish Kharel.

## License

No license has been chosen yet; all rights are reserved by the authors until one is added.
