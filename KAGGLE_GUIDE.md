# Running on Kaggle with Dual NVIDIA Tesla T4 GPUs

This guide explains how to train and evaluate the Unitree G1 adaptive locomotion policy on **Kaggle Notebooks with Dual T4 GPUs (2 × 16GB VRAM)**.

---

## 1. Kaggle Notebook Settings

In your Kaggle notebook, configure the following settings in the right-hand panel:

1. **Accelerator:** Select **`GPU T4 x2`**.
2. **Internet:** Turn **`Internet ON`** (required for downloading dependencies and MuJoCo Playground).
3. **Environment:** Leave as Default / Latest.

---

## 2. One-Click Environment Setup

In the first cells of your Kaggle Notebook, get the code and run the setup script:

```bash
!git clone --branch docs/m1-step0 https://github.com/dms0204/Bipedal-Locomotion.git
%cd Bipedal-Locomotion
```

```bash
!bash setup_kaggle.sh
```

### What this script does:
- Lists the GPUs via `nvidia-smi`.
- Installs the pinned versions in `requirements-lock.txt`, including JAX with CUDA 12, MuJoCo/MJX, MuJoCo Playground 0.2.0 and Brax.
- Runs `scripts/check_env.py`: installed versions match the lock file, an MJX step works, the G1 task is registered, and JAX sees **two** GPUs.
- Runs the unit tests.

It stops with an error if any of these fail.

### Memory settings for later cells

Variables exported inside the setup script do not carry over to the notebook. Set them **before importing JAX**; commands started with `!` afterwards inherit them:

```python
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.85"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
```

If JAX was already imported in the notebook, restart the session after installing.

### Changing versions

Edit `requirements.in`, then regenerate the lock file with the command in its header. Keep `playground==0.2.0`: releases from 1.0.0 no longer provide the JAX G1 task this project builds on.

---

## 3. Dual-GPU Throughput Benchmark (not available yet)

`scripts/benchmark_gpu.py` does **not** run with the pinned JAX: it imports `PositionalSharding`, which that version no longer provides. It also timed a synthetic function, not the G1 simulation. A benchmark of the real environment replaces it in Step 4 of [M1_ROADMAP.md](M1_ROADMAP.md).

---

## 4. Run Training with Diverse Procedural Terrain

> **Not implemented yet.** `train_kaggle.py` currently builds a terrain and prints input shapes; it does not train. See [M1_ROADMAP.md](M1_ROADMAP.md).

You can train any of the 4 experimental models defined in `PLAN-1.md`:
- **`M1`**: Standard PPO baseline (current observation only)
- **`M2`**: Parameter-capacity control MLP
- **`M3`**: Causal History Stacking ($[o_t, h_t]$)
- **`M4`**: Learned History Encoder ($z_t = f_\phi(h_t)$)

### Example: Train M3 (History Stacking) on Dual T4:
```bash
!python scripts/train_kaggle.py \
    --model M3 \
    --terrain-config configs/terrain.yaml \
    --num-envs 4096 \
    --history-len 5 \
    --seed 42 \
    --output-dir results/m3_run
```

---

## 5. Terrain Configuration & Customization

The procedural terrain arena is configured in `configs/terrain.yaml`:
- **Flat Ground:** Baseline reset & nominal walking (row 0 is always flat).
- **Uniform Rough Ground:** Stepped height variations.
- **Harmonic Perlin Ground:** Smooth multi-frequency undulations.
- **Slopes & Ramps:** Inclines, declines, and pyramid slopes.
- **Stationary Stairs:** Low-rise fixed steps for curriculum/stretch testing.

All terrains are completely reproducible: the same seed generates the identical heightfield matrix and MuJoCo `<hfield>` asset.
