# Marine_Visdock

**Asymmetric Privileged Reinforcement Learning (`AP-PPO`) for Autonomous USV Berthing under Wave & Current Disturbances in MuJoCo 6-DOF**

基于 MuJoCo 6-DOF 的波浪与海流扰动下无人船（Otter USV）非对称特权强化学习自主靠泊控制框架。

---

## Highlights

- **High-Fidelity 6-DOF Marine Physics (`src/marine_visdock/physics/`)**: Couples Fossen 6-DOF rigid-body hydrodynamics, dual-thruster dynamics, multi-sea-state wave & current disturbances, and elastic dock fender collision modeling in MuJoCo.
- **Asymmetric Privileged PPO (`AP-PPO`, `src/marine_visdock/algos/`)**:
  - **Training-time Privileged Critic**: Accesses ground-truth hydrodynamic disturbances and environmental states to stabilize value estimation and reduce gradient variance.
  - **Zero-Privileged Deployment Actor**: Operates strictly on noisy onboard RTK-GNSS / MEMS-IMU history windows with an auxiliary implicit physical estimator — verified with zero-privilege decoupling tests.
- **Curriculum Learning & Domain Randomization (`src/marine_visdock/envs/`)**: Progressive multi-sea-state training curriculum coupled with physical parameter randomization (mass/payload, thruster degradation, wave/current regimes).
- **Rigorous Paired Monte Carlo Evaluation (`src/marine_visdock/eval/`)**: Evaluates across **7 sea-state & out-of-distribution (OOD) scenarios × 100 paired episodes = 4,900 episodes** under realistic sensor noise.
- **3D Visualization & Regression Testing (`src/marine_visdock/viz/`, `tests/`)**: Includes offscreen Blender 4.5 3D comparison rendering pipelines and full `pytest` physics/environment/algorithm regression tests.

---

## Benchmark Results (4,900 Paired Monte Carlo Episodes)

Evaluated across 5 in-distribution scenarios (Sea State 0–3, 80 kg full payload) and 2 OOD scenarios (Sea State 4 OOD waves, OOD thruster-degraded vessel), `N = 100` paired episodes per scenario with onboard sensor noise enabled.

### Main Comparison

| Method | Sea 0 | Sea 1 | Sea 2 | Sea 3 | 80kg Load | Sea 4 (OOD) | Degraded (OOD) | In-Dist Avg (%) | OOD Avg (%) | Overall SR (%) | Safe Berthing (%) | Terminal Pos Err (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ILOS-PID | 99.0 | 53.0 | 23.0 | 15.0 | 12.0 | 2.0 | 6.0 | 40.4 | 4.0 | 30.0 | 28.4 | 1.69 |
| PPO (Calm) | 78.0 | 47.0 | 28.0 | 15.0 | 16.0 | 3.0 | 13.0 | 36.8 | 8.0 | 28.6 | 24.0 | 1.31 |
| PPO (Standard) | 99.0 | 99.0 | 90.0 | 74.0 | 89.0 | 30.0 | 63.0 | 90.2 | 46.5 | 77.7 | 63.4 | 0.71 |
| **AP-PPO (Ours)** | **98.0** | **97.0** | **94.0** | **86.0** | **89.0** | **39.0** | **75.0** | **92.8** | **57.0** | **82.6** | **68.3** | **0.59** |

> **Safe Berthing Rate** strictly measures episodes that achieve stable berthing with peak fender contact force `<= 180 N` and zero hard dock collisions. On OOD scenarios, `AP-PPO` improves success rate by **+10.5 pp** over standard PPO (`57.0%` vs `46.5%`).

### Ablation Study (All 7 Scenarios Average)

| Variant | Overall SR (%) | OOD Avg (%) | Safe Berthing (%) | Crash / Loss Rate (%) | Terminal Pos Err (m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AP-PPO (Full)** | **82.6** | **57.0** | **68.3** | **14.9** | **0.59** |
| AP-PPO (w/o Aux) | 79.4 | 53.5 | 62.3 | 18.4 | 0.67 |
| AP-PPO (w/o Hist.) | 74.1 | 52.5 | 57.7 | 23.7 | 0.88 |
| AP-PPO (w/o DR) | 81.1 | 50.5 | 70.9 | 14.0 | 0.58 |

---

## Repository Structure

```text
Marine_Visdock/
├── assets/                   # MuJoCo MJCF scenes and 3D USV / berth meshes
├── configs/                  # YAML physics, sea-state, and RL hyperparameter configs
├── scripts/                  # Training, open-loop verification, benchmarking, plotting & rendering entrypoints
├── src/marine_visdock/
│   ├── physics/              # 6-DOF Fossen hydrodynamics, thrusters, wave/current & fender contact
│   ├── envs/                 # Gymnasium berthing env, reward shaping, curriculum & domain randomization
│   ├── algos/                # AP-PPO (asymmetric privileged PPO), standard PPO baseline & ILOS-PID
│   ├── eval/                 # Paired multi-sea-state & OOD Monte Carlo evaluation harness
│   └── viz/                  # Offscreen 3D rendering and scientific plotting tools
├── tests/                    # pytest regression suite (physics, env, RL smoke, benchmark, viz)
├── demo_usv_berthing.xml     # Standalone interactive MuJoCo scene
└── pyproject.toml
```

---

## Quick Start

```bash
# Python 3.12 recommended
pip install -e .

# Run full regression test suite
pytest

# Train AP-PPO agent
python scripts/train_ppo.py

# Run paired multi-sea-state & OOD benchmark
python scripts/run_benchmark.py
```

Core dependencies: `mujoco`, `gymnasium`, `torch` (CUDA), `numpy`, `scipy`, `matplotlib`, `opencv-python`, `tensorboard`, `pyyaml`, `pandas`, `tqdm`, `pytest`.

> Note: Large model checkpoints and private manuscript/defense drafts are excluded via `.gitignore` to keep the repository lightweight and focused on reproducible simulation, RL algorithms, and evaluation code.
