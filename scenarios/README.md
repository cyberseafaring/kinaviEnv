# scenarios

该目录用于存放预定义场景配置（如固定起终点、目标船流量模板、评测场景集合）。

当前版本已支持通过 `scenario_id` 加载 JSON 场景文件：

- `area_id`：覆盖环境区域
- `start_timestamp_ms`/`end_timestamp_ms`：覆盖回放时间窗
- `target_mmsis`：限制目标船集合
- `ego_start_pos`/`ego_start_heading`/`ego_start_speed`：覆盖自船初始状态

默认搜索路径：

- `scenarios/real/`
- `scenarios/`
- `waterway_env/scenarios/real/`
- `waterway_env/scenarios/`

也可通过环境变量 `WATERWAY_SCENARIO_DIR` 追加目录（支持多目录，按 `os.pathsep` 分隔）。
