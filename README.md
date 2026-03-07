# KiNaviEnv

**Benchmark Environment for Autonomous Ship Navigation Decision-Making**

KiNaviEnv is a Gymnasium-compatible deep reinforcement learning (DRL) environment for training and evaluating autonomous ship collision avoidance policies. It is built on **real Electronic Navigational Chart (ENC)** data and **historical AIS (Automatic Identification System)** trajectories, providing a realistic and reproducible testbed for inland waterway navigation research.

> The name **KiNavi** stands for **Ki**nematic **Navi**gation — reflecting the environment's focus on ship kinematics and autonomous navigation decision-making.

---

## Key Features

- **Real-world data**: 10 inland waterway areas with real ENC boundaries and historical AIS traffic
- **Gymnasium interface**: Standard `gym.make("waterway-v0")` API, compatible with Stable-Baselines3 and other RL frameworks
- **Out-of-the-box**: Built-in `sample_pack` + `training_pack` data — no database required
- **Benchmark protocol**: Locked evaluation protocol (`real-benchmark-v1`) with fixed area splits, seed matrices, and integrity signatures for fair comparison
- **Rich metrics**: Collision rate, CPA/TCPA, COLREG violation, comfort, goal-reaching, and more
- **Curriculum learning**: Traffic density and encounter complexity staging
- **Scenario replay**: Deterministic scenario playback via `scenario_id` for debugging and ablation
- **Built-in baselines**: Random, rule-based, PPO, and SAC baselines included

---

## Demo

### Random Baseline vs. PPO Agent

| Random baseline (`area_09`) | PPO (`area_11`, high-density traffic) |
|:---:|:---:|
| ![Random Area09](assets/gifs/random_area09_training_hud.gif) | ![PPO Area11](assets/gifs/ppo_eval_area11_training_hud.gif) |

| PPO (`area_10`, complex river segment) | PPO (`area_04`, multi-target encounters) |
|:---:|:---:|
| ![PPO Area10](assets/gifs/ppo_eval_area10_training_hud.gif) | ![PPO Area04](assets/gifs/ppo_eval_area04_training_hud.gif) |

**Observations:**
- `random_area09`: Random actions produce oscillatory tracks and unstable close-encounter handling (baseline).
- `ppo_eval_area04`: Boundary-aware behavior with earlier give-way decisions in encounter-rich zones.
- `ppo_eval_area10`: Smoother speed/heading control in complex channel geometry with continuous interactions.
- `ppo_eval_area11`: Frequent target-switching in dense traffic while maintaining stable collision-avoidance intent.

---

## Quick Start

### Installation

```bash
git clone https://github.com/cyberseafaring/kinaviEnv.git
cd kinaviEnv
pip install gymnasium numpy pyproj pandas pyarrow
```

### Run a Trainability Check

```bash
WATERWAY_BACKEND=local python -m waterway_env.tools.trainability --area-id area_09 --skip-sb3
```

### Train a PPO Agent

```bash
WATERWAY_BACKEND=local python scripts/training/train_ppo.py \
  --env waterway-v0 --area-id area_09 --timesteps 100000
```

### Use as a Gymnasium Environment

```python
import gymnasium as gym
import waterway_env  # registers "waterway-v0"

env = gym.make("waterway-v0")
obs, info = env.reset(seed=42)

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

Or use the factory for finer control:

```python
from waterway_env.api.make import make_env

env = make_env("waterway-v0", backend="local", area_id="area_09")
obs, info = env.reset(seed=42)
```

---

## Environment Design

### Observation Space

The observation is a flat `Box` vector composed of:

| Group | Features | Description |
|-------|----------|-------------|
| **Ego** | position, heading, speed, turn rate | Own-ship kinematic state |
| **Goal** | relative position, distance, bearing | Navigation objective |
| **Boundary** | distances to channel edges | ENC fairway constraints |
| **Targets** (x N) | relative position, heading, speed, CPA, TCPA, collision risk | Nearby AIS vessels (top-N by risk) |
| **Mask** | target validity flags | Indicates which target slots are active |

### Action Space

Continuous `Box` action controlling heading change rate and speed change.

### Reward Design

Multi-objective reward combining:
- **Goal progress** — positive reward for approaching the waypoint
- **Collision penalty** — large negative reward for target / boundary collisions
- **CPA / TCPA risk** — penalty scaled by proximity and closing rate
- **COLREG compliance** — penalty for violating crossing / overtaking conventions
- **Comfort** — penalty for aggressive heading / speed changes

### Termination Conditions

An episode terminates when:
- The ego vessel reaches the goal (success)
- A collision occurs (target, obstacle, or boundary)
- The vessel goes out of bounds
- Maximum steps exceeded (truncation)

---

## Benchmark Protocol

KiNaviEnv provides a standardized evaluation protocol (`real-benchmark-v1`) for fair comparison of navigation policies.

### Protocol Design

- **Fixed area split**: Train / validation / test areas are pre-defined
- **Seed matrix**: Deterministic seed sequences ensure identical traffic scenarios across policies
- **Locked configuration**: Environment parameters are frozen during evaluation — policies cannot modify the environment
- **Integrity signatures**: Result files include SHA-256 hashes for tamper detection

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Collision Rate | Target / obstacle / boundary collision frequency |
| Success Rate | Goal-reaching rate |
| Min CPA | Closest Point of Approach distribution |
| Min TCPA | Time to CPA (positive values only) |
| COLREG Violations | Steps violating crossing / overtaking rules |
| Comfort Score | Heading / speed change smoothness |
| Episode Length | Average steps to termination |
| Total Reward | Cumulative reward distribution |

### Run Benchmark Evaluation

```bash
WATERWAY_BACKEND=local python -m waterway_env.eval.evaluator \
  --policy ppo --protocol real-benchmark-v1
```

---

## Built-in Baselines

| Baseline | Description |
|----------|-------------|
| `random` | Uniform random actions (lower bound) |
| `rule_based` | Heuristic COLREG-aware policy |
| `sb3_ppo` | Stable-Baselines3 PPO |
| `sb3_sac` | Stable-Baselines3 SAC |

---

## Data

All data is bundled in this repository — **no external database required**.

### Data Packs

| Pack | Size | Description |
|------|------|-------------|
| `data/sample_pack/` | ~93 MB | Lightweight pack for quick testing (10 areas) |
| `data/training_pack/` | ~227 MB | Full training pack with extended trajectories (10 areas) |
| `data/enc_cache/` | ~5 MB | ENC GeoJSON boundaries for rendering (10 areas) |
| `data/world_model/` | ~8 MB | World-model transition datasets (versioned) |

### Coverage Areas

`area_03` `area_04` `area_07` `area_09` `area_10` `area_11` `area_12` `area_14` `area_15` `area_16`

### Data Schema (per area)

```
areas/<area_id>/
├── enc_boundary.npz       # ENC channel boundary polygons
├── trajectories.parquet   # AIS vessel trajectories
├── ships.parquet          # Static ship information (MMSI, type, dimensions)
├── time_index.parquet     # Temporal index for efficient time-window queries
└── metadata.json          # Area metadata (bounds, projection, stats)
```

---

## Advanced Usage

### AIS Preprocessing and Constrained Interpolation

Training-pack export supports an optional `AIS cleaning + EMA smoothing` pipeline (enabled by default):

```bash
python tools/export_data_pack.py --training \
  --output data/training_pack \
  --areas area_03 area_04 area_07 area_09 area_10 area_11 area_12 area_14 area_15 area_16
```

Disable if needed:

```bash
python tools/export_data_pack.py --training --disable-ais-cleaning --disable-ais-smoothing
```

Runtime AIS interpolation supports `linear` / `constrained` (default: `constrained`):
- `ais_interpolation_method`
- `ais_max_turn_rate_deg_s`
- `ais_max_acceleration_mps2`

### Curriculum Learning

Traffic density and encounter complexity can be staged progressively:

```python
env = make_env("waterway-v0",
    backend="local",
    curriculum_enabled=True,
    curriculum_episodes_per_stage=500,
    curriculum_max_stage=4,
)
```

### Scenario Replay

Replay specific encounter scenarios for debugging or ablation:

```python
from waterway_env.api.make import make_env

env = make_env("waterway-v0",
    backend="local",
    scenario_id="scenarios/real/real_area_01_overtaking_0001.json",
)
obs, info = env.reset(seed=42)
print(info["area_id"], info["scenario_id"])
```

### World Model Dataset Export

Export versioned transition datasets for world-model training:

```bash
python -m waterway_env.tools.world_model_export \
  --areas area_03 area_04 area_07 area_09 area_10 area_11 area_12 area_14 area_15 area_16 \
  --episodes-per-area 8 --max-steps 400 \
  --dataset-name realenc_realais_wm --version v1
```

Output fields: `obs, action, reward, next_obs, done, area_id, encounter_tag`

### Local Backend Performance

- `LocalBackend` filters Parquet by time window — no full trajectory table load on reset
- `TargetManager` defaults to `lazy_load` on local backend with sliding-window AIS cache refresh

### With Database (Optional)

If you need the full PostGIS pipeline, start PostGIS and set `WATERWAY_DB_*`, then use `db` or `auto` backend.
The DB password must be injected via `WATERWAY_DB_PASSWORD`.

---

## Project Structure

```
kinaviEnv/
├── README.md
├── __init__.py              # Gymnasium environment registration
├── version.py               # Version management (package / env / API / protocol)
├── api/                     # Environment factory (make_env) and API spec
├── envs/                    # Core Gymnasium environment (WaterwayEnvV0)
├── core/                    # Environment internals (state, step logic)
├── obs/                     # Observation builder, normalization, target selection
├── rewards/                 # Reward functions
├── termination/             # Termination conditions
├── vessels/                 # Ship dynamics, actions, collision detection
├── ais/                     # AIS store, interpolation, target management
├── maps/                    # ENC map loading and boundary processing
├── backends/                # Data backends (local / DB / auto)
├── baselines/               # Built-in baselines (random, rule-based, PPO, SAC)
├── eval/                    # Evaluator, metrics, benchmark protocol
├── training/                # Training utilities
├── datasets/                # Dataset loaders
├── scenarios/               # Scenario files for replay
├── render/                  # Rendering (HUD, matplotlib, web)
├── web/                     # Web-based visualization server
├── tools/                   # CLI tools (completeness, trainability, export)
├── assets/                  # Demo GIFs
└── data/
    ├── sample_pack/         # Out-of-the-box data (10 areas)
    ├── training_pack/       # Full training data (10 areas)
    ├── enc_cache/           # ENC GeoJSON cache (10 areas)
    └── world_model/         # World-model transition datasets
```

---

## Conventions

- **Heading**: 0 deg = North, clockwise
- **Coordinates**: WGS84 <-> local plane projection (pyproj)
- **Cache directory**: `~/.cache/waterway_env/`
- **Reproducibility**: Same `scenario_id + seed + env_version + data_pack hash` guarantees identical episodes

---

## CI / Quality Checks

```bash
# Data completeness
python -m waterway_env.tools.completeness --strict

# Trainability (no SB3)
python -m waterway_env.tools.trainability --area-id area_09 --skip-sb3

# Trainability (with PPO smoke test)
python -m waterway_env.tools.trainability --area-id area_09 --require-sb3
```

---

## Version

| Component | Version |
|-----------|---------|
| Package | 0.1.0 |
| Environment | 0.1.0 |
| API | 1.0 |
| Protocol | 1.0 |

---

## License

See [LICENSE](LICENSE) for details.

---

## Citation

If you use KiNaviEnv in your research, please cite:

```bibtex
@software{kinavienv2025,
  title     = {KiNaviEnv: A Benchmark Environment for Autonomous Ship Navigation},
  author    = {cyberseafaring},
  year      = {2025},
  url       = {https://github.com/cyberseafaring/kinaviEnv},
}
```
