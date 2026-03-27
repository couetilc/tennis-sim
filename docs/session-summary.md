# LATENT Project Exploration — Session Summary

**Date:** 2026-03-26/27
**Goal:** Understand the LATENT humanoid tennis project, estimate compute costs for training, and render reference motion videos locally on macOS.

---

## 1. Project Overview

LATENT (Learning Athletic humanoid TEnnis skills from imperfect human motioN daTa) is from Tsinghua University and Galbot. It teaches a Unitree G1 humanoid robot to play tennis by learning from human motion capture data.

**Paper:** `Humanoid_Tennis.pdf` (arXiv:2603.12686)
**Key tech stack:** JAX, Brax, MuJoCo (MJX), Flax, PPO reinforcement learning

### Pipeline (from the paper)

1. **Motion capture** — 5 amateur tennis players recorded primitive tennis skills (forehand, backhand, shuffle, crossover) in a small 3m x 5m optical mocap studio. 5 hours of data total.
2. **Retargeting** — Human skeleton poses converted to G1 robot joint angles using LocoMuJoCo. Output: `.npz` trajectory files at 50 Hz.
3. **Motion tracker training** — PPO policy learns to follow reference motions while respecting physics (gravity, balance, motor limits). 3B timesteps, 32,768 parallel MJX environments.
4. **Latent action space** — Tracker distilled into a variational latent model via DAgger online distillation.
5. **High-level policy** — Trained to compose primitive skills for actual tennis gameplay (ball tracking, shot selection).
6. **Sim-to-real transfer** — Deployed on physical Unitree G1 hardware.

Steps 4-6 are not yet released in the open-source repo.

---

## 2. How the Simulation Works

### Control Loop

Each control step (50 Hz) follows this pipeline:

```
Policy outputs action (26 dims, residuals on reference pose)
  -> motor_targets = reference_pose + action * scale
  -> 10x PD control substeps at 500 Hz:
      torque = KP * (target - qpos) + KD * (0 - qvel)
      torque = clip(torque, +/- limit)
      mjx.step(model, data)
  -> Extract observations (with sensor noise)
  -> Compute reward (24 terms)
  -> Check termination (fall, divergence, NaN)
```

### Key parameters

| Parameter | Value |
|---|---|
| Physics rate | 500 Hz (dt = 0.002s) |
| Control rate | 50 Hz (dt = 0.02s) |
| Substeps per control step | 10 |
| Parallel environments | 32,768 |
| Policy network | 5 layers (512-512-256-256-128), ~1.2M params |
| Value network | Same architecture, uses privileged observations |
| Total training timesteps | 3 billion |
| Robot DOF | 29 joints (26 policy-controlled, 3 right-wrist excluded) |

### Reward function

24 terms using exponential tracking rewards `exp(-distance / sigma)`:
- Highest weight: feet position tracking (2.1), root height (1.0), roll-pitch (1.0)
- Heavy penalties: termination (-200), self-collision (-10), joint limits (-10)
- Mild penalties: action rate (-0.5), torque (-0.00002)

### Domain randomization (for sim-to-real)

Applied per-environment during training:
- Floor friction: U(0.4, 1.5)
- Body masses: scaled U(0.75, 1.25), torso +/-1kg
- Joint friction, armature: per-joint scaling
- Center of mass: jittered +/-0.15m
- PD gains (KP, KD): scaled U(0.75, 1.25)
- Reflected Force Injection: random torque disturbances

---

## 3. Motion Data (.npz Files)

### Origin

The `.npz` files are **not** trained policy outputs. They are retargeted human motion capture data:

1. Humans performed tennis skills in an optical mocap studio
2. Retargeted to G1 skeleton via LocoMuJoCo
3. Saved as numpy archives with MuJoCo-compatible joint data

### Contents of each .npz file

| Key | Shape (clip 001) | Description |
|---|---|---|
| `qpos` | (1874, 36) | Joint positions per frame (root pos + quat + 29 joints) |
| `qvel` | (1874, 35) | Joint velocities per frame |
| `xpos` | (1874, 31, 3) | Body positions in world frame |
| `xquat` | (1874, 31, 4) | Body quaternions |
| `cvel` | (1874, 31, 6) | Body velocities (ang + lin) |
| `frequency` | scalar: 50.0 | Frames per second |
| `body_names` | (31,) | G1 body names (pelvis, links, etc.) |
| `joint_names` | (30,) | G1 joint names |

### Available clips and durations

| Clip | Frames | Duration |
|---|---|---|
| Random_001_Tennis 001 | 1,874 | 37.5s |
| Random_002_Tennis 001 | 2,725 | 54.5s |
| Random_003_Tennis 001 | 2,773 | 55.5s |
| Random_004_Tennis 001 | 3,749 | 75.0s |
| **Total** | **11,121** | **~3 min 42s** |

### Spatial extent

All clips stay within roughly X: [-0.4, 3.2]m, Y: [-3.4, 3.9]m — consistent with the 3m x 5m mocap capture area.

---

## 4. Compute Cost Analysis

### Training is GPU-bound

The bottleneck is MJX stepping 32K parallel humanoid environments. Training uses `jax.pmap` across up to 8 GPUs on a single node.

### Instance comparison (AWS, March 2026 spot estimates)

| Instance | GPUs | VRAM/GPU | Spot $/hr | Notes |
|---|---|---|---|---|
| g6.xlarge | 1x L4 | 24 GB | ~$0.25 | Budget, must reduce num_envs to ~2K |
| g5.xlarge | 1x A10G | 24 GB | ~$0.35 | Budget, must reduce num_envs to ~2K |
| **p5.4xlarge** | **1x H100** | **80 GB** | **~$3-4** | **Best single-GPU option** |
| p4d.24xlarge | 8x A100 | 40 GB each | ~$12-16 | What the code was designed for |
| p5.48xlarge | 8x H100 | 80 GB each | ~$30-50 | Fastest, limited spot availability |

### VRAM requirement

With 32K envs across 8 GPUs (4,096 per GPU): estimated ~20-36 GB per GPU. A single H100 (80 GB) can handle ~8-16K envs comfortably.

### Cost estimates for full 3B-step training

| Instance | Spot $/hr | Est. time | Total cost |
|---|---|---|---|
| g6.xlarge (1x L4, 2K envs) | $0.25 | ~40-80 hrs | $10-20 |
| **p5.4xlarge (1x H100, 8K envs)** | **$3.50** | **~4-8 hrs** | **$14-28** |
| p4d.24xlarge (8x A100, 32K envs) | $14 | ~1-2 hrs | $14-28 |

**Conclusion:** This is a cheap training run by modern standards. ~$15-25 on spot for a full run. The p5.4xlarge (single H100) is the sweet spot for cost efficiency.

### Partial training

| Timesteps | Time (1x H100) | Cost | Expected quality |
|---|---|---|---|
| 100M | ~15 min | ~$1 | Wobbly, likely falls |
| 500M | ~1 hr | ~$3.50 | Rough tracking |
| 1B | ~2 hrs | ~$7 | Decent tracking |
| 3B (default) | ~6 hrs | ~$21 | Full quality |

### Key insight

**Training cost is fixed regardless of video length.** Once you have a `policy.onnx`, generating any amount of video is free (CPU-only). Video length is determined by the reference motion data (~3:42 total with the 4 provided clips).

---

## 5. Running Locally on macOS (CPU)

### Dependency fixes required

Three packages in `pyproject.toml` are incompatible with macOS/CPU:

```
jax[cuda12]==0.4.38      -> commented out (keep jax==0.4.38)
onnxruntime-gpu==1.23.2  -> commented out (keep onnxruntime==1.23.2)
evdev>=1.9.2             -> commented out (Linux-only)
```

### Rendering backend

The codebase hardcodes `MUJOCO_GL=egl` (Linux headless GPU). On macOS, use `MUJOCO_GL=glfw` instead.

### Circular import workaround

Importing `latent_mj.utils.dataset.traj_class.Trajectory` triggers the full `latent_mj.__init__` -> `latent_mj.envs` import chain, which fails due to circular imports. Workaround: stub out `latent_mj.envs` before import:

```python
sys.modules["latent_mj.envs"] = types.ModuleType("latent_mj.envs")
```

### What runs on CPU vs GPU

| Step | GPU needed? |
|---|---|
| Training (PPO + MJX) | Yes (CUDA) |
| ONNX conversion | Yes (needs JAX checkpoint) |
| Video generation (eval) | No — CPU only |
| Reference motion playback | No — CPU only |

### Setup commands

```bash
export GLI_PATH="$(pwd)"
uv sync -i https://pypi.org/simple
source .venv/bin/activate
python latent_mj/app/mj_playground_init.py   # creates menagerie symlink
# Extract motion data to storage/data/mocap/Tennis/p1/
```

---

## 6. Video Rendering Pipeline

### What was built

A standalone script (`play_ref_motion.py`) that renders reference motion data on a tennis court with ball physics, bypassing the full training/eval pipeline.

### Files created

**`play_ref_motion.py`** — Standalone rendering script
- Loads `.npz` trajectory data directly
- Kinematic puppet: sets robot joint angles from reference each frame
- Simulates tennis ball physics (gravity, court bounce) via MuJoCo
- Detects ball-court contacts and classifies landing zone (IN/OUT, court region)
- Renders 1280x720 MP4 at 50 fps from a broadcast camera angle

**`storage/assets/unitree_g1/scene_tennis_court.xml`** — MuJoCo tennis court scene
- ITF-standard court dimensions (23.77m x 10.97m)
- Green court surface with white line markings (baselines, sidelines, service lines, center marks)
- Net with posts (0.914m center height, 1.07m posts)
- Tennis ball: 6.7cm diameter, 57g, COR ~0.75
- Three cameras: broadcast (behind baseline), side, overhead
- Sky gradient background

### Ball physics approach

The ball is a MuJoCo free body with realistic parameters:
- `solref="0.005 0.7"` — contact stiffness and damping tuned for ~0.75 COR
- `condim=4` — full frictional contact
- `contype=1 conaffinity=1` — collides with court surface and floor

The robot is kinematic (qpos pinned each substep) while the ball is dynamic (simulated by MuJoCo). This hybrid approach lets us visualize ball physics without a trained policy.

### Bounce detection

Contact checking via `data.contact` array — each frame checks if the ball geom is in contact with court/floor geoms. A state machine (`was_in_contact`) deduplicates so each bounce is reported once. Landing position is classified into court zones.

### Running

```bash
GLI_PATH="$(pwd)" .venv/bin/python play_ref_motion.py
# Output: storage/videos/ref_motion/*.mp4
```

---

## 7. Complete List of Repository Changes

### Modified files

| File | Change |
|---|---|
| `pyproject.toml` | Commented out 3 GPU/Linux-only dependencies |
| `uv.lock` | Auto-regenerated (removed CUDA packages) |

### New files

| File | Description |
|---|---|
| `play_ref_motion.py` | Standalone reference motion video renderer with ball physics |
| `storage/assets/unitree_g1/scene_tennis_court.xml` | MuJoCo tennis court scene definition |

### Generated artifacts (not tracked in git)

| File | Description |
|---|---|
| `storage/videos/ref_motion/*.mp4` | 4 rendered videos (~13 MB total) |
| `storage/data/mocap/Tennis/p1/*.npz` | Extracted motion capture data |
| `motion_data.zip` | User-provided motion data archive |
| `Humanoid_Tennis.pdf` | Research paper |
| `.venv/` | Python virtual environment |

---

## 8. Lessons Learned and Open Questions

### Lessons learned

1. **Video length = reference motion length, not training duration.** Training produces a policy; video comes from running that policy (or raw data) through the reference trajectories. The 4 clips give ~3:42 of video regardless of how long you train.

2. **The eval script (`mj_onnx_video.py`) unconditionally loads a policy ONNX file**, even with `--play_ref_motion True`. To render reference motion without a trained model, we had to write a standalone script.

3. **The `latent_mj` package has circular imports** that make it difficult to import individual modules. The `__init__.py` eagerly imports the full env chain including MJX training environments, which depend on constants that circle back. Stubbing `latent_mj.envs` works around this.

4. **MuJoCo's offscreen framebuffer** defaults to 640x480. To render at higher resolution, you must set `offwidth`/`offheight` in the XML `<visual><global>` element — otherwise `mujoco.Renderer` raises a ValueError.

5. **Hybrid kinematic/dynamic simulation** works well in MuJoCo: pin the robot's qpos each substep while letting the ball simulate freely. This is a useful pattern for visualization without a trained controller.

6. **MuJoCo keyframe qpos dimensions** must exactly match the model's total DOF count. Adding a free-joint ball body adds 7 DOFs to qpos, and all keyframes must be updated to match.

### Open questions

- **Full dataset**: The authors mention releasing "all human tennis motion data." The current 4 clips are ~3:42; the full dataset (5 hours of capture) would enable much longer videos.
- **Pretrained checkpoints**: Listed as a planned release. With a `policy.onnx`, we could render physics-simulated (not kinematic) robot motion on the tennis court scene.
- **Ball-racket interaction**: The current ball is independent of the robot. In the full system (high-level policy), the policy times racket swings to contact the ball. The ball-racket contact model is not in this repo yet.
- **Sim-to-real**: The paper describes deployment on real G1 hardware, but the sim-to-real transfer code and designs are not yet released.
- **Multi-GPU scaling**: The code uses `jax.pmap` for single-node multi-GPU. Scaling beyond 8 GPUs would require distributed training modifications (not implemented).
