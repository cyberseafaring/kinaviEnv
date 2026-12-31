# KiNaviEnv · ENC and AIS replay for vessel navigation

Gymnasium environment for Yangtze waterway research. Historical traffic follows recorded reports and does **not** react to the simulated own ship. Chart crops are research inputs, not approved navigational charts. See [data layout](data/README.md) and [research interfaces](RESEARCH.md).

## Run from the parent directory

The GitHub repository is the Python package itself. Clone into a directory named `waterway_env`. From its parent, use Python 3.11 or newer.

```bash
git clone https://github.com/cyberseafaring/kinaviEnv.git waterway_env
python -m pip install -r waterway_env/requirements.txt
export WATERWAY_BACKEND=local
python -m waterway_env.tools.benchmark_catalog --json
python -m pip install pytest
python -m pytest -q waterway_env/tests
```

The default local backend uses the sample pack. To use the larger packaged trajectories set `WATERWAY_DATA_DIR="$PWD/waterway_env/data/training_pack"`. No database is needed. Keep the pack and replay mode fixed within a comparison.

```python
import gymnasium as gym
import numpy as np
import waterway_env
from waterway_env.core import get_default_config

cfg = get_default_config()
cfg.observation.top_k_targets = 2
env = gym.make("waterway-v0", area_id="area_16", config=cfg,
               replay_mode="asof", target_selection="closest")
try:
    obs, info = env.reset(seed=2026)
    obs, reward, terminated, truncated, info = env.step(np.array([5., 0.], np.float32))
    print(info["ais_time_ms"], info["chart"], info["observed_targets"])
finally:
    env.close()
```

## 中文入口

本仓库直接对应 Python 包。按上方命令在父目录运行。默认历史模式用于复查旧实验。研究模式按当前仿真时刻提取最近 AIS 报告，将节换算为米每秒，并检查电子海图中的陆地面。两种模式的交通状态、航线、奖励和终止结果不能直接合并。模式区别、轨迹筛选、图文动作记录和世界模型序列边界见 [研究接口](RESEARCH.md)。

| Path | Responsibility |
| --- | --- |
| [envs](envs) · [core](core) · [vessels](vessels) | Gym reset, step, coordinate system, vessel dynamics |
| [ais](ais) · [maps](maps) · [backends](backends) | Target tracks, chart geometry and data access |
| [eval](eval) · [baselines](baselines) · [training](training) | Protocols, evaluation and training |
| [tools](tools) · [tests](tests) | Reproducible exports and short research checks |
| [render](render) · [web](web) | Visualization and web components |

[Historical random-policy demonstration](assets/gifs/random_area09_training_hud.gif) · [Historical PPO demonstration](assets/gifs/ppo_eval_area11_training_hud.gif). These examples predate the aligned replay mode.
