# 研究接口与实验边界

## 0.2 版回放

从包的父目录运行，安装见 [README](README.md)。固定后端、数据包、区域、种子、船舶动力学、时间步长、观测容量和模式。旧的 `real-benchmark-v1` 与 `real-world-model-v1` 保持历史环境参数。新研究用 `replay_mode="asof"`，不要把输出标成 v1 的复现结果。

| 项目 | legacy（历史默认） | asof（研究用） |
|---|---|---|
| 目标信息 | 视窗插值可能使用后报，正常视窗路径未统一换算节 | 内置包 SOG 按节换算，COG 按度，最近一次有效时限 30 s，按当前航速航向外推，超过时限或末报无效则移除 |
| 时间 | 步进时先取旧时刻目标再推进时钟 | 本船和目标按步末时刻更新，重置后第一个观测为起始时刻 |
| 海图 | 外边界 | 外边界与缓存范围内排除 LNDARE，路线按整段检查陆地，FAIRWY 作为上下文 |
| 目标 | 旧视窗威胁排序，碰撞只查入选船 | 最近距离或多航迹排序，碰撞和最小当前距离遍历感知半径内所有有效目标 |
| 代价 | CPA 由入选船计算 | CPA 奖励、最近 CPA、规则近似指标仍取入选船，不能作为独立全交通评分 |

历史数据包有清洗和平滑，当前时刻限制适用于已打包报告。离线选窗可参考整段交通密度。过期目标消失不能解释为水域已清空。对无效报告、失报区间和回放误差应另作分层。船舶中心点距离阈值为仿真事件，未建立船体接触、潮高、吃水或法规判定模型。遇到跨陆航线会搜索较短直达线，核对实际 `route_length_m`。使用自定义包前须核实 SOG 单位与图幅。

## 目标选择与动作

`asof` 下 `nearest` 按当前距离排序。`closest` 在 120 s 内每 10 s 比较一次本船 14 条候选航迹与目标匀速外推位置，按每艘船的最小距离升序保留 K 艘。`coverage` 按各航迹上 300 m 内的线性接近程度计算新增覆盖。两种方法均排除与陆地相交或离开缓存范围的折线。无剩余航迹时退回距离排序。探测用的速度与转向斜坡独立于执行动力学。策略输入长度为 11 + 8K，入选后按当前距离排列。连续动作为速度指令（m/s）和转向角速度（度/s）。

## VLA 记录

使用 README 的环境完成 reset 后执行以下代码。图像为动作前的北向上 3 km 见方局部图。浅蓝为图幅内背景，青色为航道，土黄为陆地，灰色为图幅外，绿色为参考线，深蓝为本船，红色为当前有效目标。速度线表示 30 s 匀速外推。图像可能包含向量观测以外的目标，比较模态时控制感知范围和数量。

```python
from waterway_env.tools.chart_action import capture_step
sample = capture_step(env, "保持航向，指令航速为每秒五米", np.array([5., 0.], np.float32))
```

调用方提供文本和动作，函数推进环境一步，返回图像、指令、动作、前后时间戳、后继观测与终止标志。示例仅用于测试对齐，不能充当专家示范。禁止将执行后的信息作为当前策略输入。

## 世界模型

```bash
python -m waterway_env.tools.world_model_export --asof --areas area_15 \
  --episodes-per-area 2 --max-steps 4 --output-root ./outputs --version smoke
```

保留原七列转移表。1.1 版 manifest 的 episodes 给出左闭右开行区间、种子、起始毫秒、步长、终止与采集截断。按完整回合划分序列，在 stop_row 前停止，即使末行 done 为假。采样器逐回合设定动作空间种子，默认均匀随机动作。分区和时间划分应先于窗口构造。目标船固定历史回放，不能据此识别对本船操纵的真实响应。

## 分区来源

两个内置包 manifest 的原始分区为 7/2/1，评测协议 REAL_AREA_SPLIT_V1 为 6/2/2。区域 12 从训练转为验证，区域 15 从验证转为测试。使用 benchmark_catalog --json 检查 split 与 protocol_split_v1。基准比较以协议为准，不修改原始包。区域互斥不能保证船舶标识或日期互斥。total_unique_ships 是各区计数之和，跨区去重需另算。

## 批量离散操纵回放

`waterway_env.enc_replay.ReplayBatch` 提供独立的 NumPy 研究接口。既有 Gymnasium 版本与历史分数不变。回合长 180 s，每 10 s 接收一个离散指令。局部 x 轴指向初航向，y 轴向右舷。动作 0–2 保持初速，3–5 指令为初速的 60%，各组对应初航向偏置 −25°、0°、25°。默认每步消除 45% 速差和航向差。几何运动模型仅供研究。

数据包用 NumPy 数组字典或 `load_pack(path)` 读取的 npz，禁用 pickle。N 为场景数，M 为至少 2 的目标容量。以下示例可直接运行，不需要原始业务数据。

```python
import numpy as np
from waterway_env.enc_replay import ReplayBatch
from waterway_env.tools.enc_replay_pack import align_track

t = np.arange(0, 181, 10)
vel = np.tile([0., 2.], (len(t), 1))
track, ok = align_track(t, np.column_stack((0*t+400, 2*t-160)), vel)
tr = np.zeros((1, 19, 2, 7), dtype='f')
tr[0, :, 0] = track
tr[0, :, 1, 6] = 999
mask = np.zeros((1, 18, 2), dtype=bool)
mask[0, :, 0] = ok
pack = dict(tr=tr, supported=mask, speed=np.array([5.], 'f'),
            grid=np.full((1,161,181), 250, 'uint8'), index=np.array([0]))
sim = ReplayBatch(pack, mode='pair')
obs = sim.reset([0])
for _ in range(sim.horizon):
    live = sim.alive.copy()
    obs, reward, done = sim.step(np.array([1]))
    if done.all():
        break
print(sim.steps, sim.dmin, sim.success)
```

- `tr[N,19,M,7]` 按时间顺序存后验位置两列、截至当时的外推位置两列、末报速度两列、报告年龄一列。单位 m、m/s、s。对每艘船按时间去重，使用同一米制坐标系，节乘 1852/3600，转入本船初始坐标系。调用 `align_track` 时传入相对起点的秒数与两组二维向量。报告间隔超过 90 s 或步长 10 s 内位移超过 150 m 的线段不计分。填充使用年龄 999、无效线段。无掩码时所有线段都计分，此时填充位置必须置远。
- `supported[N,18,M]` 是可选的布尔评分掩码。时效控制观测，评分独立读取回放位置和掩码。每段按相对线性运动求最近点。缺失区间没有距离信息，分析时另报可用比例。无有效距离时 dmin 为无穷，不能据此判定实际安全。
- `grid[N,161,181]` 表示距排除区的米数。每格 10 m，原点行列为 80、20。按投影后的 M_COVR 有效覆盖扣除无覆盖区、LNDARE 与已知 DRVAL2 不大于零的 DEPARE 即可生成布尔掩码。可用 `chart_margin` 转换，需额外安装 SciPy。FAIRWY 可用于分层。图幅边缘计入约束，不提供吃水或潮汐校核。
- `speed[N]` 为正的初速，`index[N]` 为场景编号。每步奖励按前进量、横向偏差、转向、全名单最近距和岸距计算。小于 60 m 或岸距小于 20 m 终止。达标还需前进至少 80%、横偏不超过 100 m、全程可评分间距至少 150 m。阈值均为研究参数。
- `near/cpa/closest` 分别按现距、恒速最近会遇距离和多操纵预计间距选两船。`pair/fleet` 按指令提供两时段的接近程度，分别使用选中两船或全部可见目标。`sorted/identity/early/late/merged/nochart` 用于消融。`set` 返回公共 12 维与每船 7 维含有效位的特征，其他模式总长 24。策略只应读取观测。结束行的后续奖励为零，训练时按步前 alive 排除已结束行。

## 三自由度批量回放

独立研究接口，原有 Gym 环境不变。从包含 waterway_env 的目录构建本地 C++17 动态库。运行仅需 NumPy 与该库。只加载自己编译的可信文件。

```sh
c++ -O3 -std=c++17 -fPIC -shared waterway_env/vessels/mmg/kernel.cpp -o kernel.so
python3 -m pytest -q waterway_env/tests/test_mmg_batch.py
```

```python
from waterway_env.mmg_batch import ReplayBatch, load_kernel, load_pack
sim = ReplayBatch(load_pack('pack.npz'), 'hull', kind=2, kernel=load_kernel('kernel.so'))
obs = sim.reset([0])
for _ in range(18):
    obs, reward, done = sim.step([1])
    if done[0]:
        break
print(sim.success, sim.dmin, sim.progress)
```

见测试中的最小合成输入。按场景索引取行，单位为米、秒、弧度，沿初始航向为 x，右舷为 y，数组按 C 顺序存储。每行一艘本船，目标槽在 19 帧内对齐。严禁在步进中改变输入数组形状或内存布局。

- vessel[N,4] 给定初速、长、宽和吃水。仅用于接近训练范围的常规单桨船舶研究（初速 3–6.8 m/s，长 45–150 m）。
- tr[N,19,M,10] 为 float32，依次为评分位置 x、y，仅据当前或较早报告外推的位置 x、y 和速度 vx、vy，报告年龄，往下一帧是否可评分，船长与船宽。缺报槽年龄置 999，可评分置 0，其他位置填有限值。年龄超过 30 s 不参与观测。须在数据准备时阻断未来信息，评分位置可插值。中心参考点、静止目标朝向及缺报会影响间距。
- grid[N,161,181] 为 uint8，索引 [y,x]，原点 [80,20]，10 m 一格，到图域外或障碍的近似距离截到 250 m。输入方负责图幅覆盖和水陆判定。
- 动作 0–2 依次为相对初航向 −25、0、25 度，转速为配平值。3–5 同航向，转速为配平值的 60%。执行 10 s，按 1 s 积分。批次内部失败行吸收。达标要求 180 s 末前进不少于初速直航的 80%，横移绝对值不超过 100 m，船体近似净距至少 60 m，图域余量至少 10 m。远距计算有截断，500 表示无更小值。
- kind=0 固定交通，1 本船影响他船，2 加入邻船响应相对原始交通的增量，3 将两类响应加倍后限幅。每步同步更新。反馈幅度采用研究样本的分船长 30 s 运动变化分位数，方向与触发为假设。背景船不解 MMG。
- 观测前 12 项为本船和时间，后 6 项为各动作预测岸距，末 12 项默认按两个时间窗和动作排列。state/cpa 改为两船相对状态。mmg/center 使用中心距，hull/shared 使用船体净距，lag/lagged 用 0.45 一阶近似，instant/linear 用瞬时近似。planning=True 另生成 features，字段以 kernel.cpp 为准。

动力学按 [Yasukawa 与 Yoshimura (2015)](https://doi.org/10.1007/s00773-014-0293-y) 的 KVLCC2 系数作尺度迁移，含舵速约束和转速滞后。未按每船辨识，未含风流、浅水或船间水动力。仿真度量不能用于实际驾驶、搁浅判断或认定规则符合性。原始海图、AIS 和训练权重未附。

## 候选转向持续时间与实测运动增量

沿用上节构建命令。修改内核后须重新编译 kernel.cpp。原有 kind 0–3 及观测接口仍可用。回放时可在每次 reset 或 step 得到观测后、最后一步之前调用下列接口。

```python
branches = sim.continuations()           # [场景, 六项动作, 三条分支, 八项结果]
constant = sim.continuations(held=True)  # 80 s 恒指令对照
```

默认在140秒或剩余时域内预演，航向设定保持20、50、80秒后恢复初始方向，桨转速设定全程不变。直航分支重复。按5秒间隔测量船体间距，空窗填400米。八列依次为0–40、40–90、90–140秒三段最小净距、最小图域余量、从起点计的航程比、终点横移、从当前计的航程比、终点艏向。候选只使用当前可见位置和速度，按匀速外推。该函数不改变状态。执行过程按原步长每秒检验，实际动作由上层控制器选择。

新反馈可选 kind=4（本船和邻船）、5（仅本船）、6（双倍后限幅）。要求 tr 的第一个目标槽单独存历史本船，各帧的年龄通道必须标记为1001（有效）或1002（缺报），计分掩码必须为0。其余字段同普通船。仅使用相应时刻已收到的报告外推，不能把历史本船的后续动作给控制器。没有该参考轨迹时使用原有反馈模式。该槽不参与观测、预测和评分。

interaction.cpp 根据相对速度、位置、预计最近会遇和时间加权计算局部纵横向响应。系数来自长江下游研究样本30秒位移残差的稳健回归。对同一目标分别计算当前交通与原始交通的响应差，减少对历史避让的重复计入。所有目标同步写回。先前舵桨操纵和他船真实意图不可观测，响应差仅用于模拟条件变化。当前模型的增量预测收益很小。未提供实船导航保证。研究数据和模型权重未随环境发布。

### 配对分叉与恢复操纵

用当前源文件重新编译内核。重置环境后，以下代码从同一个时间截面试算不同的下一步。可重复选中同一行。分叉复制船位、舵桨状态、交通偏移、活动标志和累计量，静态海图、原始记录和参数只读共享。操作分支不会推进原环境。

```python
probe = env.recovery()
branches = env.fork([0] * 6)
obs, reward, done = branches.step([0, 1, 2, 3, 4, 5])
```

recovery 对每项动作保持一个10秒决策步，随后将航向和桨速设定恢复至初值，推演至第180秒。只外推当前可见交通，每5秒取样。返回值形状为批量×6×10，依次为预计最小净距、海图余量、末端进度比、横移、艏向、最小净距发生的相对秒数、该目标相对横向位置、纵横速度、当前报告龄期。净距400米且时刻0表示未找到更近目标。可选 kernel 参数允许使用另一套相同结构的预报模型。该试算不增加可执行动作，不约束下次决策，也不保证实际航行安全。

离线评价可给分支继续执行基准控制器，比较单步改动的完整回合后果。累计真实净距、回放评分标记、未来报告及历史本船参考槽均不得作为策略输入。分叉回合共用同一批历史记录，统计时不能视为不同航次。

### 当前可见净距与离线评分

重新编译 kernel.cpp 后，调用 env.visible_clearance() 获取当前观测时刻可见船体的最小外形间隙，单位为米。报告龄期不超过30秒的目标按当前推算位置、速度方向和交互偏移计算，排除历史本船槽。活跃行的返回值上限为340米，没有可见目标也返回340。非活跃行返回NaN。反复调用不会推进仿真。该量适合更新控制器可读的近距历史。

```python
near_seen = np.zeros(env.n, dtype=bool)  # after reset
# Before each action while the episode is active
near_seen |= env.visible_clearance() < 60.0
```

离线评分量 env.dmin 使用前后两端位置支持及区间内逐秒积分。它可能与当前观测给出不同结果，策略输入须与评分分离。缺报或目标过期时，观测间隙无法证明实际通行安全。

### Independent AIS reports for recovery predictions

Rebuild the C++17 kernel before calling `env.report_envelope(reports)`.
Provide float rows of shape [batch, targets, 9] containing positions already
projected to decision time, velocity, report age in seconds, length, beam,
and an optional unit heading vector (both components zero if unavailable).
Use SI units in the same local frame as the vessel. Zero length pads a row.
Exclude the own ship and never pass future observations or scoring endpoints.

The result has shape [batch, six actions, three target groups, six fields].
Groups are moving targets with age (30,90], slow targets with age [0,30]
and slow targets with age (30,90]. Slow means speed below 0.5 m/s.
The first three fields are minimum nominal, outer-disk and inner-disk
clearances over one command then recovery. The moving group uses velocity
direction for all three. A slow ship uses reported heading when available,
otherwise velocity direction, with the kernel's local x fallback at rest.
The other fields give time, age and heading availability at the outer minimum.
Gaps are capped at 340 m, inactive rows return NaN. A zero time is also a
possible real minimum. The current-relative-velocity filter uses an 800 m
closest approach cutoff; prediction samples every 5 seconds including now.
This query never accesses replay rows or alters the simulation. Its inputs
are independent dead-reckoned tracks without feedback offsets. The two disks
bracket the nominal capsule for the sampled poses, not positioning error,
unobserved traffic or future maneuvers. The estimates are for research only.
