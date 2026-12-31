# waterway_env/data

[研究模式与序列边界 / Replay and episode boundaries](../RESEARCH.md) · Export schema 1.1 adds manifest.episodes without changing the seven transition columns.

## 中文说明
本目录保存可复现实验数据与本地运行缓存。

### 子目录用途
- `sample_pack/`：本地后端直接可用的数据包（开箱即用，无需 DB，和 `training_pack` 同 schema）。
- `training_pack/`：DRL 训练主数据包（轨迹/船舶静态信息/时间索引）。
- `world_model/`：world-model 训练转移数据集导出目录（版本化）。
- `enc_cache/`：Web 渲染与研究模式陆地、航道检查用 ENC GeoJSON 缓存。
- `enc-postgis/`：本地 PostGIS 持久化目录（运行态产物，不建议上传）。
- `training_pack_area04/`：局部调试导出目录（可选）。

### 当前数据覆盖
- `sample_pack`：10 区（`area_03,04,07,09,10,11,12,14,15,16`）。
- `training_pack`：10 区（同上）。
- `enc_cache`：10 区（同上，供 Web 离线回退）。

### 统一数据 schema（`sample_pack` / `training_pack`）
- `enc_boundary.npz`
- `trajectories.parquet`
- `ships.parquet`
- `time_index.parquet`
- `metadata.json`

`training_pack/manifest.json` 额外记录导出参数（`config.ais_preprocess`），包括：
- `enabled`（清洗开关）
- `smoothing_enabled`（平滑开关）
- `smoothing_method=ema`
- `smoothing_alpha`

### World-model 数据集 schema（`world_model/`）
- `transitions.parquet`：字段固定为  
  `obs, action, reward, next_obs, done, area_id, encounter_tag`
- `manifest.json`：版本、导出参数、字段定义、哈希
- `index.json`：同目录下所有数据集版本索引

导出命令：
```bash
python -m waterway_env.tools.world_model_export \
  --protocol real-world-model-v1 \
  --dataset-name realenc_realais_wm \
  --version v1
```

数据覆盖率目录：
```bash
python -m waterway_env.tools.benchmark_catalog --route-smoke --json
```

### 发布建议
1. 发布前执行完整性检查：
```bash
python -m waterway_env.tools.completeness --strict
```
2. `enc-postgis/` 为本机数据库状态，不应作为仓库基线提交。

## English
This directory stores reproducible datasets and local runtime caches.

### Subdirectories
- `sample_pack/`: local-backend ready pack (out-of-the-box, no DB required, same schema as `training_pack`).
- `training_pack/`: primary DRL training pack (trajectories/static ship info/time index).
- `world_model/`: versioned export directory for world-model transition datasets.
- `enc_cache/`: offline ENC GeoJSON cache for Web rendering fallback.
- `enc-postgis/`: local PostGIS persistent state (runtime artifact, should not be committed).
- `training_pack_area04/`: optional debug export directory.

### Current Coverage
- `sample_pack`: 10 areas (`area_03,04,07,09,10,11,12,14,15,16`).
- `training_pack`: 10 areas (same set).
- `enc_cache`: 10 areas (same set, for Web offline fallback).

### Unified Schema (`sample_pack` / `training_pack`)
- `enc_boundary.npz`
- `trajectories.parquet`
- `ships.parquet`
- `time_index.parquet`
- `metadata.json`

`training_pack/manifest.json` also tracks export preprocessing config (`config.ais_preprocess`):
- `enabled` (cleaning toggle)
- `smoothing_enabled` (smoothing toggle)
- `smoothing_method=ema`
- `smoothing_alpha`

### World-model Schema (`world_model/`)
- `transitions.parquet`: fixed fields  
  `obs, action, reward, next_obs, done, area_id, encounter_tag`
- `manifest.json`: version/config/schema/hash metadata
- `index.json`: dataset version index under the same directory

Export command:
```bash
python -m waterway_env.tools.world_model_export \
  --protocol real-world-model-v1 \
  --dataset-name realenc_realais_wm \
  --version v1
```

Data coverage catalog:
```bash
python -m waterway_env.tools.benchmark_catalog --route-smoke --json
```

### Publishing Guidance
1. Run strict completeness checks before publishing:
```bash
python -m waterway_env.tools.completeness --strict
```
2. Do not publish `enc-postgis/` as repository baseline data.
