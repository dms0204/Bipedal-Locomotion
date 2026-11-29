# M1 Roadmap: Setup, Gaps and Action Plan

**Review date:** 2026-11-29

**Goal:** finish **M1**, the standard PPO MLP policy on the current observation `o_t` (no temporal context), walking stably on **Level 0 flat ground** in this project's G1 environment, with a checkpoint, logs, metrics and video.

## Sources of truth

| Source | Defines |
|---|---|
| [README.md](README.md) | Robot, timing, observation, action, models M1–M4, terrain levels, curriculum |
| [configs/terrain.yaml](configs/terrain.yaml) | Terrain and curriculum values |
| [PLAN-1.md](PLAN-1.md) | Experiment method, evaluation rules, priorities. Where it differs from the two files above, they take precedence here |

## How to read the evidence labels

| Label | Meaning |
|---|---|
| **[Run]** | Observed by executing the repository code on 2026-11-29 |
| **[Code]** | Found by reading the source; not executed |
| **[Upstream]** | Read from a public repository on 2026-11-29; verify against the version you install |
| **[Unverified]** | General knowledge or inference; check before relying on it |

---

# Part A: M1 setup

## A1. Specified by README and config

| Item | Value |
|---|---|
| Robot | Unitree G1, **23 actuated joints** (legs, waist, arms), about 35 kg, 1.3 m |
| Simulator | MuJoCo Playground / MJX (JAX) |
| Physics / policy rate | 500 Hz (`dt` 0.002 s) / 50 Hz (`dt` 0.02 s) |
| Observation `o_t` | Stated as **58** values: base angular velocity (3), projected gravity (3), command `vx, vy, wz` (3), joint position offsets (23), joint velocities (23). **The listed parts total 55**; see D1 |
| Action `a_t` | 23 joint position offsets added to the default standing pose, tracked by PD control |
| Policy | M1: current `o_t`, standard MLP, PPO |
| Compute | Dual T4 on Kaggle / AWS A10G; see D3 |
| Parallel environments | 4096 in the README examples; confirm by benchmark |
| Arena | One terrain category per arena, 80 m × 80 m, 8 cm cells, seed 42 |
| M1 terrain | Level 0 `flat`, height 0.0 m |
| Curriculum values | Window 50 episodes; success ≥ 0.90; fall rate ≤ 0.20; promotion patience 25; difficulty step 0.05; `min_avg_distance` 6.0 m |

## A2. Not specified in README or config

These must be written down before full training.

| Item | Current state | Where to record it |
|---|---|---|
| Reward terms and scales | Not defined anywhere | `configs/environment.yaml` |
| Termination (fall, time limit, leaving the arena) | Not defined | `configs/environment.yaml` |
| Command ranges | Code only: `vx` 0.2–1.0, `vy` ±0.3, `wz` ±0.5 | `configs/environment.yaml` |
| Default pose, action scale, PD gains, joint limits | Not defined | `configs/environment.yaml` |
| Observation noise, domain randomization, actor vs critic inputs | Not defined | `configs/environment.yaml` |
| MLP size and PPO hyperparameters | Not defined | `configs/ppo_baseline.yaml` |
| Evaluation metrics and thresholds | Not defined | `configs/evaluation.yaml` |

## A3. Decisions needed before building the environment

| ID | Question | Options | Recommendation |
|---|---|---|---|
| **D1** | What makes up `o_t`? | (a) the 55 listed values, and correct "58"; (b) 58 by adding base linear velocity (3); (c) 78 by adding the previous action (23) | **(c)**. A feed-forward policy usually benefits from the previous action, and M3 already receives past actions. Choose (b) if 58 must stay, noting that base velocity is hard to measure on hardware and may reduce what history can add. If the reward uses a gait phase, add its inputs and update the size |
| **D2** | Where does the 23-joint model come from? | (a) reduce the Playground 29-joint MJX model; (b) adapt a Unitree 23-joint file | **(a)**. Fix waist roll, waist pitch, and wrist pitch and yaw on both arms (6 joints). This gives 12 leg, 1 waist and 10 arm joints, the layout Unitree lists for its 23-joint G1 **[Upstream]**. Check mass and collision geometry afterwards |
| **D3** | Which compute? | Kaggle dual T4 (2 × 16 GB) or AWS A10G (24 GB). PLAN-1 names only the A10G and excludes multi-GPU training | Pick one for all compared models and update PLAN-1 |
| **D4** | Which commands on flat ground? | README says omnidirectional; code samples forward only (`vx` ≥ 0.2) | Include standing, backward, lateral and turning. Express commands in the robot body frame |
| **D5** | What counts as a successful episode? | `min_avg_distance` is 6.0 m, which a standing command, or a speed below 0.3 m/s over 20 s, cannot reach | Use no fall plus tracking error; apply a distance rule only where the command allows it |

After deciding, update README, `G1EnvConfig`, `HistoryConfig` and the tests so they agree.

---

# Part B: Repository review

## B1. Current state

The repository is a NumPy scaffold: terrain generator, curriculum manager, history buffer and a heightfield viewer. It has **no G1 model, physics stepping, reward, termination, neural network, PPO trainer, checkpointing or evaluation**.

- [g1_terrain_env.py](src/envs/g1_terrain_env.py) is not a simulator: `step()` expects the caller to supply observations and done flags. **[Code]**
- [train_kaggle.py](scripts/train_kaggle.py) builds a heightfield and prints shapes; it does not train. **[Code]**
- [configs/](configs/) contains only `terrain.yaml`.
- Local machine: Python 3.14.2, NumPy 2.4.6, PyYAML 6.0.3, MuJoCo 3.16.0. `pytest`, `jax`, `brax`, `flax` and `mujoco_playground` are not installed. **[Run]**
- All 13 test functions pass when called directly (not through `pytest`). They do not detect the problems below. **[Run]**

## B2. Upstream G1 task compared with this project

| # | Evidence | Finding |
|---|---|---|
| U1 | [Upstream] | `G1JoystickFlatTerrain` is registered under `rss2025/mujoco_playground/_src/locomotion/` on the main branch. The same G1 path without `rss2025/` returned 404. Confirm the installed package provides it |
| U2 | [Upstream] | The task uses **29** actuators, not 23. It cannot be used unmodified |
| U3 | [Upstream] | Its `state` is **103** values: local linear velocity 3, gyro 3, gravity 3, command 3, joint offsets 29, joint velocities 29, last action 29, gait phase 4. It does not match `o_t` |
| U4 | [Upstream] | `ctrl_dt` 0.02 and `sim_dt` 0.002 match the README. `action_scale` is 0.5, targets are `default_pose + action * action_scale`, episode length is 1000 steps |
| U5 | [Upstream] | Unitree publishes 23-joint G1 files in `unitree_mujoco` and `unitree_ros` (one plain `g1_23dof` entry is marked deprecated). No 23-joint file is listed in MuJoCo Menagerie |

The upstream task is still the best starting point for reward, termination, randomization and PPO integration. Reuse it, and record every change.

## B3. Problems that block M1

| # | Evidence | Finding | Fixed in |
|---|---|---|---|
| 1 | [Code] | No physics environment, reward, termination, trainer or checkpointing | Steps 3–5 |
| 2 | [Code] | README observation size (58) does not match its components (55). The environment hardcodes 58; `HistoryConfig` defaults to 47 | D1 |
| 3 | [Run] | `python scripts/train_kaggle.py` fails with `ModuleNotFoundError: No module named 'src'`. The README command has the same form | Step 1 |
| 4 | [Code] | `train_kaggle.py` never uses `--seed`, and prints that dual-device sharding is enabled without sharding | Step 5 |
| 5 | [Code] | `setup_kaggle.sh` pins no versions and installs Playground from the repository head | Step 1 |
| 6 | [Unverified] | Variables exported inside `!bash setup_kaggle.sh` are unlikely to reach later notebook cells. Set them in Python before importing JAX | Step 1 |
| 7 | [Code] | `benchmark_gpu.py` times a synthetic `sin` function, not MJX or the G1 | Step 4 |
| 8 | [Unverified] | `benchmark_gpu.py` imports `PositionalSharding`, which recent JAX releases may not provide. Test the import | Step 4 |
| 9 | [Run] | Flat-ground commands are forward only (`vx` 0.2–1.0), contrary to "omnidirectional" | Step 3 |
| 10 | [Code] | `sample_velocity_command()` returns one command, not one per environment | Step 3 |
| 11 | [Code] | Environment, history buffer and curriculum use NumPy with in-place state, so they cannot run inside a jitted JAX rollout | Step 3 |
| 12 | [Run] | An explicit `difficulty=0.5` is replaced by the curriculum value, 0.0 at startup ([g1_terrain_env.py:62](src/envs/g1_terrain_env.py#L62)) | Step 3 |

## B4. Problems to fix before later work

M1 on flat ground does not depend on these if it uses a plane floor and bypasses the history buffer.

### History and models: fix before M2–M4

| # | Evidence | Finding |
|---|---|---|
| 13 | [Run] | The newest history entry is the **current** observation ([g1_terrain_env.py:204-211](src/envs/g1_terrain_env.py#L204-L211)). M3 would see `o_t` twice, and the pairing breaks the `(o_{t-k}, a_{t-k}) … (o_{t-1}, a_{t-1})` contract |
| 14 | [Run] | `reset(env_ids)` for a subset of environments crashes for M3 (array shape mismatch) |
| 15 | [Code] | No networks exist. M1 and M2 sharing an input is intended; their capacity difference is not implemented. M4 only returns raw history arrays |

### Dynamics benchmark: fix before PLAN-1 Phase 6

| # | Evidence | Finding |
|---|---|---|
| 16 | [Code] | The friction switch only edits a NumPy array. The push only raises an event flag; `push_force` is unused. Neither affects physics |

### Curriculum: fix before leaving Level 0

| # | Evidence | Finding |
|---|---|---|
| 17 | [Run] | 10 successful episodes with **0 m** travelled unlock the next stage after 45 `update()` calls. Counters advance on repeated calls over the same data |
| 18 | [Code] | `min_avg_distance` is read but never used |
| 19 | [Code] | The environment never calls `record_episode()` or `sample_terrain()`. It switches the whole arena to one category, so the retention and 75/25 mixes never reach rollouts |
| 20 | [Run] | A prerequisite with fewer than 10 samples counts as healthy |
| 21 | [Run] | During an intervention, if the first failing stage recovers and another fails, 75% stays on the first |
| 22 | [Run] | At the last stage, `flat` receives 4.97%, just under the 5% floor |

### Terrain and MuJoCo export: fix before any heightfield training

| # | Evidence | Finding |
|---|---|---|
| 23 | [Run] | The exported `.bin` fails to load in MuJoCo (`unexpected file size`), including the README export example's output format |
| 24 | [Run] | MJCF from `patch_mjcf_with_terrain` loads with all-zero height data. No `file` attribute is set |
| 25 | [Run] | The viewer swaps x and y. On `gentle_slopes`, MuJoCo height is 7.218 m at both `(10, 40)` and `(70, 40)` (array: 1.8 and 12.6) |
| 26 | [Run] | Height normalization does not match MuJoCo's mapping: the viewer's flat floor sits at 0.014 m instead of 0 |
| 27 | [Run] | `steep_slopes_obstacles` at d=1: height 0 to **31.872 m**, adjacent-cell jumps up to **0.496 m**, spawn zone at **1.886–4.622 m**. Likely untrainable |
| 28 | [Code] | Level 4 adds undocumented stair rises (0.05–0.15 m every 3 m), and multiplies obstacle height by up to 1.3, above the 0.25 m maximum |
| 29 | [Run] | `rough_terrain` at d=1 jumps up to **0.20 m** between neighbouring cells: per-cell noise, not stepped blocks |
| 30 | [Run] | `rolling_hills` at d=1 spans −0.348 to 0.345 m; README states 0.40 m amplitude |
| 31 | [Run] | An unknown terrain category silently produces flat ground |
| 32 | [Code] | Uphill commands are world-frame velocities, sampled together with a random yaw rate; uphill travel is not guaranteed if the task tracks body-frame commands |
| 33 | [Code] | Config values with no effect: `spawn_zone` (hardcoded, with a different `y` range on slopes), `obstacle_width`, `obstacle_spacing`, `uphill_only`, `max_heading_deviation_deg`, `vertical_scale`, `border_size` |
| 34 | [Unverified] | A 1000 × 1000 heightfield may be unsupported or too costly in the chosen MJX backend. Test early |

### Documentation: fix before sharing or submitting

| # | Evidence | Finding |
|---|---|---|
| 35 | [Code] | README describes training, automatic curriculum management and observation handling that are not implemented as described |
| 36 | [Code] | `KAGGLE_GUIDE.md` lists terrain types (Perlin, pyramid slopes, stairs, "row 0") that do not match the generator |
| 37 | [Code] | `render_terrain_web.html` describes a 56 m, 6 × 6 grid at 5 cm resolution, unlike the 80 m single-category arena |

---

# Part C: Action plan to finish M1

New file names follow PLAN-1. Playground and Brax API names are **[Unverified]** until checked in the installed version.

## Step 0: Record decisions and protect work

- [ ] Resolve D1–D5; update README and PLAN-1.
- [ ] Choose persistent checkpoint storage (S3/EBS, or Kaggle outputs/datasets).
- [ ] On Kaggle, check the session time limit and weekly GPU quota.
- [ ] Train on Linux with a GPU; use Windows for editing and light tests.

**Done when:** decisions, compute and storage are written down.

## Step 1: Pinned, runnable repository

- [ ] Make `src` importable (package metadata, or the path setup used by [view_terrain_mujoco.py](scripts/view_terrain_mujoco.py)).
- [ ] Install JAX with CUDA, MuJoCo, MuJoCo Playground (release or commit), Brax, Flax, Optax, Orbax and pytest.
- [ ] Confirm `nvidia-smi` and `jax.devices()` show the GPU(s).
- [ ] Freeze versions in `requirements-lock.txt`; record the Playground commit; use it in `setup_kaggle.sh`.
- [ ] Run `pytest`.

**Done when:** a fresh session installs from the lock file, sees the GPU and passes the tests.

## Step 2: Inspect upstream, then build the 23-joint model

Create `scripts/inspect_g1.py`.

- [ ] Load `G1JoystickFlatTerrain`; print action and observation sizes, timing, episode length (checks U1–U4).
- [ ] Record observation order and noise, command ranges, reward terms and scales, termination, randomization, pushes and PPO defaults.
- [ ] Reset and step it about 500 times under `jax.jit`; check for NaN/Inf; save a video.
- [ ] Build the 23-joint model (D2). Adjust default pose, gains, joint limits and every 29-length array.
- [ ] Verify joint order, 23 actuators, total mass, and that the default pose stands under PD control.

**Done when:** the upstream task is documented and the 23-joint model simulates stably.

## Step 3: Build the project environment for Level 0

- [ ] Implement a JAX/MJX environment with real physics, following the Playground environment interface so its PPO wrappers work.
- [ ] Match A1 and the decided `o_t`; keep true friction and mass out of the actor input.
- [ ] Define reward, termination (including leaving the 80 m arena), reset and per-environment commands (D4).
- [ ] Use a plane floor for Level 0, or a heightfield only after findings 23–26 and 34 are resolved.
- [ ] Keep `model_id="M1"` as the model selector; M1 receives `o_t` only.
- [ ] Write `configs/environment.yaml` covering every item in A2.
- [ ] Add `tests/test_observations.py`: size, order, finite values, action mapping, reset.

**Done when:** batched jitted rollouts run on the 23-joint robot and tests pass.

## Step 4: Benchmark the real environment

- [ ] Choose and test one MJX backend (MJX-JAX or MJX-Warp).
- [ ] Sweep environment counts, for example 512, 1024, 2048, 4096, 8192.
- [ ] On dual T4, confirm both GPUs are used.
- [ ] Estimate wall time for a full run.

| num_envs | Compile (s) | Steps/sec | Peak VRAM (GB) | Status |
|---:|---:|---:|---:|---|
| | | | | |

**Done when:** one backend and environment count fit with memory margin, and run time is affordable.

## Step 5: Smoke-train and prove checkpointing

Create `configs/ppo_baseline.yaml` and `scripts/train.py`.

- [ ] Reuse the Brax PPO pipeline, starting from the upstream G1 defaults. Do not write a new trainer.
- [ ] Record every change from the defaults, including network size.
- [ ] Check batching constraints: `batch_size * num_minibatches` divisible by `num_envs`, and `num_envs` by the device count **[Unverified]**.
- [ ] Pass the seed through to all random generators.
- [ ] Save parameters, observation-normalizer statistics, optimizer state if supported, step count, seed, config and code revisions.
- [ ] Restore in a new process and confirm identical actions (`tests/test_checkpoint.py`).
- [ ] Test resuming an interrupted run and note what is not restored.

**Done when:** train → save → restart → restore works.

## Step 6: Fix success criteria before full training

Create `configs/evaluation.yaml`, `scripts/evaluate.py` and `tests/test_metrics.py`.

Proposed thresholds; adjust now, then freeze. Only the 90% success level comes from the config.

| Item | Proposed definition |
|---|---|
| Evaluation episode | 20 s (1000 control steps) |
| Fall | Fall termination before the time limit |
| Linear tracking error | RMSE of commanded vs actual planar velocity after a 2 s warm-up |
| Yaw tracking error | RMSE of commanded vs actual yaw rate, same window |
| Success | No fall, linear error < 0.25 m/s, yaw error < 0.25 rad/s |
| Baseline accepted | Success rate ≥ 90% over fixed commands and evaluation seeds |
| Action selection | Deterministic |

- [ ] Fix the command set (stand, forward, backward, lateral, turning) and evaluation seeds.
- [ ] Report falls separately and state how they enter tracking error.
- [ ] Record whether noise and pushes are on during evaluation.
- [ ] Unit-test metrics on synthetic success, fall and standing-still trajectories.

**Done when:** metric tests pass and thresholds are committed.

## Step 7: Train M1

- [ ] Train one seed with the full budget.
- [ ] Log return, episode length, each reward term, tracking error, fall rate, policy loss, value loss, entropy, and KL and clip fraction where available.
- [ ] Checkpoint periodically to persistent storage.
- [ ] Record wall time, throughput, VRAM and parameter count.
- [ ] Watch videos during training; reward can rise while the gait is wrong.

**Done when:** training finishes without numerical failure.

## Step 8: Evaluate

- [ ] Save per-episode CSV/JSON to `results/`.
- [ ] Render videos for the fixed commands, including a failure case if any.
- [ ] Compare with Step 6 thresholds; record the reason for any later change.

| Symptom | Check first |
|---|---|
| Falls immediately | Joint order, default pose, gains, action scale, termination |
| Stands still | Command sampling, tracking reward vs penalties |
| Unnatural gait | Reward terms; gait phase inputs if used |
| NaN or divergence | Observations, rewards, learning rate, gradient clipping |
| Return never rises | Compare against the unmodified 29-joint upstream task |
| Out of memory | Fewer environments, keeping batching constraints |
| Good in training, bad in evaluation | Normalizer restore, deterministic mode, command and noise settings |

## Step 9: Repeatability, reward study and freeze

- [ ] Train at least 3 seeds if budget allows; otherwise state the count. Report spread across training seeds separately from episode variation.
- [ ] Plot reward terms against behaviour; run one-factor ablations if budget allows.
- [ ] Define the training dynamics distribution and held-out test settings.
- [ ] Freeze action space, reward, control rate, termination, randomization, observation contract and metric formulas.

**If the frozen environment differs from the one used in Step 7, retrain M1.** M1–M4 must share it.

## Step 10: Document the baseline

- [ ] Write setup, train and evaluate commands that have been run.
- [ ] Update README and mark unimplemented features as planned.
- [ ] Record seeds, config, revisions, GPU, backend and checkpoint location.
- [ ] Add results table, learning curves, video and failure notes.
- [ ] Reproduce evaluation from a fresh environment.

## Alongside Steps 1–7: RL theory (PLAN-1 Phase 1)

- [ ] Define state, observation, action, reward, return, policy, value function and discount for G1.
- [ ] Explain why hidden friction and mass make the task partially observable.
- [ ] Work through policy gradient, actor–critic, PPO clipping and GAE.
- [ ] Trace the upstream code from action sampling to rollout, targets, losses and update.

---

# Part D: M1 definition of done

- [ ] D1–D5 resolved and documents consistent
- [ ] Pinned, reproducible environment
- [ ] 23-joint G1 on Level 0 with documented observation, action, reward and termination
- [ ] Backend and benchmark table recorded
- [ ] Config, training script and restorable checkpoint
- [ ] Tested metrics and thresholds fixed before final evaluation
- [ ] Success threshold met on the frozen environment
- [ ] Learning curves, nominal metrics and walking video
- [ ] Seed count and variability reported
- [ ] Parameter count, wall time, throughput and VRAM reported
- [ ] Commands verified in a fresh environment

# Part E: After M1

| Next work | Fix first |
|---|---|
| Terrain curriculum, Levels 1–4 | Findings 17–34. Decide how one batched rollout holds several terrain categories while each environment sees only one |
| M2–M4 | Findings 13–15 |
| Friction and push benchmark | Finding 16 |
| Sharing or submission | Findings 35–37 |

PLAN-1 ranks terrain as lowest priority (P2) and keeps it separate from the core friction benchmark, while README builds training around the terrain curriculum. Settle whether M2–M4 are compared on flat ground or after the curriculum before training them, and update PLAN-1.
