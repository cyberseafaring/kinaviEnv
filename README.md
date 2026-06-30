# waterway_env

## 中文说明
`waterway_env` 是本项目中可独立使用的 DRL 船舶交互环境根目录（以本目录为根）。
当前已内置 10 区真实 ENC + 真实 AIS 的本地可运行数据（`sample_pack`），支持无数据库开箱训练。

### 交互效果预览（GIF）
1) Random 基线（`area_09`，用于与 PPO 训练交互效果对比）

![Random Area09 Training HUD](assets/gifs/random_area09_training_hud.gif)

2) PPO（`area_11`，高密交通下的动态避碰）

![PPO Area11 Training HUD](assets/gifs/ppo_eval_area11_training_hud.gif)

3) PPO（`area_10`，复杂河段机动与近邻目标交互）

![PPO Area10 Training HUD](assets/gifs/ppo_eval_area10_training_hud.gif)

4) PPO（`area_04`，多目标会遇与航道边界约束）

![PPO Area04 Training HUD](assets/gifs/ppo_eval_area04_training_hud.gif)

总结对比：
- `random_area09`：动作随机，航迹更抖动，近遇处理不稳定。
- `ppo_eval_area04`：在航道边界和会遇目标共存时，策略更偏“守边界+提前避让”。
- `ppo_eval_area10`：在复杂河段中，目标跟踪与速度控制更平滑，交互连续性更好。
- `ppo_eval_area11`：高密交通里，最近目标切换更频繁，但整体避碰决策仍保持稳定。

### 快速使用
在仓库根目录执行：

```bash
WATERWAY_BACKEND=local python -m waterway_env.tools.trainability --area-id area_09 --skip-sb3
```

训练示例：

```bash
WATERWAY_BACKEND=local python scripts/training/train_ppo.py --env waterway-v0 --area-id area_09 --timesteps 100000
```

### AIS 预处理与约束插值
- 训练包导出已支持 `AIS 清洗 + 平滑(EMA)` 流水线（默认开启，可开关）：

```bash
python tools/export_data_pack.py --training \
  --output waterway_env/data/training_pack \
  --areas area_03 area_04 area_07 area_09 area_10 area_11 area_12 area_14 area_15 area_16
```

如需关闭：

```bash
python tools/export_data_pack.py --training --disable-ais-cleaning --disable-ais-smoothing
```

- 环境运行时 AIS 插值支持 `linear / constrained`（默认 `constrained`）：
  - `ais_interpolation_method`
  - `ais_max_turn_rate_deg_s`
  - `ais_max_acceleration_mps2`

### 课程学习与 Benchmark 评测
- 课程学习（密度 + 遭遇复杂度分层）可通过环境参数开启：
  - `curriculum_enabled=True`
  - `curriculum_episodes_per_stage`
  - `curriculum_max_stage`
- 默认 `waterway-v0` 已切换到长航程真实数据采样：
  - `episode_duration_s=1200`
  - `route_min_distance_m=6000`
  - reset 时从真实 AIS 时间范围中筛选高密度/复杂遭遇窗口
- 评测协议支持固定 `area split + seed matrix + long-voyage env_kwargs`：
  - 推荐协议：`real-benchmark-v1`
  - World Model 数据集协议：`real-world-model-v1`
  - 输出包含：`collision / CPA / TCPA / COLREG violation / comfort`
- 数据覆盖率与长航程 smoke 可直接生成目录：

```bash
WATERWAY_BACKEND=local python -m waterway_env.tools.benchmark_catalog --route-smoke --json
```

### World Model 数据集导出（版本化）
导出字段固定为：
- `obs, action, reward, next_obs, done, area_id, encounter_tag`

导出命令（默认本地后端）：

```bash
python -m waterway_env.tools.world_model_export \
  --protocol real-world-model-v1 \
  --dataset-name realenc_realais_wm \
  --version v1
```

小规模 smoke 导出可限制协议 episode 数：

```bash
python -m waterway_env.tools.world_model_export \
  --protocol real-world-model-v1 \
  --protocol-episodes 10 \
  --max-steps 64 \
  --dataset-name realenc_realais_wm_smoke \
  --version v1
```

输出目录：
- `waterway_env/data/world_model/<dataset_name>_<version>/transitions.parquet`
- `waterway_env/data/world_model/<dataset_name>_<version>/manifest.json`
- `waterway_env/data/world_model/index.json`

### CI（完整性 + 可训练性 + PPO smoke）
仓库内置 GitHub Actions 工作流：
- `.github/workflows/ci.yml`

CI 依次执行：
- `python -m waterway_env.tools.completeness`
- `python -m waterway_env.tools.trainability --skip-sb3`
- `python -m waterway_env.tools.trainability --require-sb3`（含小步 PPO）

### 本地后端性能工程（流式读取）
- `LocalBackend` 已改为按时间窗口筛选 Parquet，不再 reset 时全量载入轨迹表。
- `TargetManager` 对本地后端默认启用 `lazy_load`，按滑动窗口拉取 AIS 轨迹并刷新缓存。

### 使用数据库（可选）
如需完整 ENC/AIS 数据库链路，启动 PostGIS 并配置 `WATERWAY_DB_*` 后，后端可切到 `db` 或 `auto`。
数据库密码不再提供默认值，需通过环境变量 `WATERWAY_DB_PASSWORD` 注入。

### 场景回放（scenario_id）
支持通过 `scenario_id` 接入固定场景文件（`JSON`）：
（注意：场景内 `area_id` 必须在当前后端可用数据中存在）

```bash
WATERWAY_BACKEND=local python - <<'PY'
from waterway_env.api.make import make_env
env = make_env("waterway-v0", backend="local", scenario_id="scenarios/real/real_area_01_overtaking_0001.json")
obs, info = env.reset(seed=42)
print(info["area_id"], info["scenario_id"], info["episode_start_ms"], info["episode_end_ms"])
env.close()
PY
```

### 目录结构（`waterway_env` 作为根目录）
```text
waterway_env/
├── README.md
├── __init__.py
├── version.py
├── api/
├── backends/
├── core/
├── data/
│   ├── README.md
│   ├── sample_pack/      # 本地后端开箱即用（10区）
│   ├── training_pack/    # 训练主数据（10区）
│   ├── world_model/      # world-model 转移数据集（版本化导出）
│   ├── enc_cache/        # Web离线ENC缓存（10区）
│   ├── enc-postgis/      # 本地DB运行态目录（不建议提交）
│   └── training_pack_area04/
├── datasets/
├── envs/
├── maps/
├── obs/
├── rewards/
├── termination/
├── training/
├── tools/
└── web/
```

### 发布前检查
```bash
python -m waterway_env.tools.completeness --strict
python -m waterway_env.tools.trainability --area-id area_09 --skip-sb3
```

## English
`waterway_env` is the standalone DRL environment root in this repository.
It now includes a 10-area real ENC + real AIS local-ready dataset (`sample_pack`) for out-of-the-box training without a database.

### GIF Preview
1) Random baseline (`area_09`) for comparison against PPO interaction behavior

![Random Area09 Training HUD](assets/gifs/random_area09_training_hud.gif)

2) PPO (`area_11`) under high-density traffic and dynamic collision avoidance

![PPO Area11 Training HUD](assets/gifs/ppo_eval_area11_training_hud.gif)

3) PPO (`area_10`) in a complex river segment with dense nearby interactions

![PPO Area10 Training HUD](assets/gifs/ppo_eval_area10_training_hud.gif)

4) PPO (`area_04`) with multi-target encounters and fairway-boundary constraints

![PPO Area04 Training HUD](assets/gifs/ppo_eval_area04_training_hud.gif)

Summary:
- `random_area09`: random actions, more oscillatory track, unstable close-encounter handling (baseline behavior).
- `ppo_eval_area04`: better boundary-aware behavior with earlier give-way decisions in encounter-rich zones.
- `ppo_eval_area10`: smoother speed/heading control in complex channel geometry and continuous interactions.
- `ppo_eval_area11`: frequent target-switching in dense traffic, while maintaining stable collision-avoidance intent.

### Quick Start
From repository root:

```bash
WATERWAY_BACKEND=local python -m waterway_env.tools.trainability --area-id area_09 --skip-sb3
```

Training example:

```bash
WATERWAY_BACKEND=local python scripts/training/train_ppo.py --env waterway-v0 --area-id area_09 --timesteps 100000
```

### AIS Preprocess and Constrained Interpolation
- Training-pack export now supports an optional `AIS cleaning + EMA smoothing` pipeline (enabled by default):

```bash
python tools/export_data_pack.py --training \
  --output waterway_env/data/training_pack \
  --areas area_03 area_04 area_07 area_09 area_10 area_11 area_12 area_14 area_15 area_16
```

Disable if needed:

```bash
python tools/export_data_pack.py --training --disable-ais-cleaning --disable-ais-smoothing
```

- Runtime AIS interpolation supports `linear / constrained` (default: `constrained`) via:
  - `ais_interpolation_method`
  - `ais_max_turn_rate_deg_s`
  - `ais_max_acceleration_mps2`

### Curriculum and Benchmark Evaluation
- Curriculum learning (stratified by traffic density + encounter complexity) can be enabled with:
  - `curriculum_enabled=True`
  - `curriculum_episodes_per_stage`
  - `curriculum_max_stage`
- `waterway-v0` now defaults to long-voyage real-data sampling:
  - `episode_duration_s=1200`
  - `route_min_distance_m=6000`
  - reset selects high-density/complex encounter windows from the real AIS time range
- Evaluation protocol supports fixed `area split + seed matrix + long-voyage env_kwargs`:
  - Recommended protocol: `real-benchmark-v1`
  - World model dataset protocol: `real-world-model-v1`
  - Metrics include: `collision / CPA / TCPA / COLREG violation / comfort`
- Data coverage and long-voyage smoke evidence can be cataloged with:

```bash
WATERWAY_BACKEND=local python -m waterway_env.tools.benchmark_catalog --route-smoke --json
```

### World Model Dataset Export (Versioned)
Exported transition fields are fixed:
- `obs, action, reward, next_obs, done, area_id, encounter_tag`

Export command (local backend by default):

```bash
python -m waterway_env.tools.world_model_export \
  --protocol real-world-model-v1 \
  --dataset-name realenc_realais_wm \
  --version v1
```

For a small smoke export, cap the protocol episodes:

```bash
python -m waterway_env.tools.world_model_export \
  --protocol real-world-model-v1 \
  --protocol-episodes 10 \
  --max-steps 64 \
  --dataset-name realenc_realais_wm_smoke \
  --version v1
```

Outputs:
- `waterway_env/data/world_model/<dataset_name>_<version>/transitions.parquet`
- `waterway_env/data/world_model/<dataset_name>_<version>/manifest.json`
- `waterway_env/data/world_model/index.json`

### CI (Completeness + Trainability + PPO Smoke)
The repository includes a GitHub Actions workflow:
- `.github/workflows/ci.yml`

It runs:
- `python -m waterway_env.tools.completeness`
- `python -m waterway_env.tools.trainability --skip-sb3`
- `python -m waterway_env.tools.trainability --require-sb3` (tiny PPO smoke)

### Local Backend Performance (Streaming)
- `LocalBackend` now filters Parquet by time window (no full trajectory table load on reset).
- `TargetManager` defaults to `lazy_load` on local backend with sliding-window AIS cache refresh.

### With Database (Optional)
If you need the full PostGIS pipeline, start PostGIS and set `WATERWAY_DB_*`, then use `db` or `auto` backend.
The DB password no longer has a hardcoded default and must be injected via `WATERWAY_DB_PASSWORD`.

### Scenario Playback (`scenario_id`)
`scenario_id` can point to a scenario JSON file (or logical scenario id resolved from scenario directories):
(note: the scenario `area_id` must exist in the active backend data)

```bash
WATERWAY_BACKEND=local python - <<'PY'
from waterway_env.api.make import make_env
env = make_env("waterway-v0", backend="local", scenario_id="scenarios/real/real_area_01_overtaking_0001.json")
obs, info = env.reset(seed=42)
print(info["area_id"], info["scenario_id"], info["episode_start_ms"], info["episode_end_ms"])
env.close()
PY
```

### Directory Structure (`waterway_env` as root)
```text
waterway_env/
├── README.md
├── __init__.py
├── version.py
├── api/
├── backends/
├── core/
├── data/
│   ├── README.md
│   ├── sample_pack/      # local-backend ready pack (10 areas)
│   ├── training_pack/    # primary training pack (10 areas)
│   ├── world_model/      # versioned world-model transition datasets
│   ├── enc_cache/        # offline ENC cache for Web (10 areas)
│   ├── enc-postgis/      # local DB runtime state (do not commit)
│   └── training_pack_area04/
├── datasets/
├── envs/
├── maps/
├── obs/
├── rewards/
├── termination/
├── training/
├── tools/
└── web/
```

### Pre-publish Checks
```bash
python -m waterway_env.tools.completeness --strict
python -m waterway_env.tools.trainability --area-id area_09 --skip-sb3
```
