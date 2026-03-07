# sample_pack

Local backend data pack generated from `training_pack`.

## Schema (per area)

- `enc_boundary.npz`
- `trajectories.parquet`
- `ships.parquet`
- `time_index.parquet`
- `metadata.json`

This pack is DB-free and can be used directly with:

```bash
WATERWAY_BACKEND=local python -m waterway_env.tools.trainability --area-id area_09 --skip-sb3
```

## Areas

area_03, area_04, area_07, area_09, area_10, area_11, area_12, area_14, area_15, area_16
