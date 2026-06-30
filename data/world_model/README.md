# world_model

## 中文
该目录用于保存 `waterway-v0` 导出的 world-model 转移数据集（版本化）。

默认导出命令：
```bash
python -m waterway_env.tools.world_model_export \
  --protocol real-world-model-v1 \
  --dataset-name realenc_realais_wm \
  --version v1
```

每个版本目录包含：
- `transitions.parquet`
- `manifest.json`

根目录索引：
- `index.json`

## English
This directory stores versioned world-model transition datasets exported from `waterway-v0`.

Default export command:
```bash
python -m waterway_env.tools.world_model_export \
  --protocol real-world-model-v1 \
  --dataset-name realenc_realais_wm \
  --version v1
```

Each dataset version directory contains:
- `transitions.parquet`
- `manifest.json`

Root-level index:
- `index.json`
