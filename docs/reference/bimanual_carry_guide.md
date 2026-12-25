---
orphan: true
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# 双臂协同搬运快速参考（v1 精简版）

本文档是当前 **v1** 双臂刚性协同搬运能力的精简接口与边界参考，面向应用接入与 ROS 2 / 控制层集成。
完整的设计推导、数学契约与逐阶段实验日志仍完整保留在
[bimanual_carry_contract.md](bimanual_carry_contract.md) 与
[runtime_configuration.rst](runtime_configuration.rst) 中。

---

## 1. v1 支持范围与明确边界

| 能力 | 当前状态（v1） | 说明 |
| --- | --- | --- |
| **接入层级** | **仅 Python 公开 API** | 通过 `curobo.motion_planner` 与 `curobo.types` 导入，无需引用 `curobo._src` |
| **任务规模** | **单问题、单终点、固定规划参考系** | `max_batch_size=1`、`multi_env=False`、`num_goalset=1`；不绑特定机器人 |
| **闭链相对约束** | **支持** | 刚性 6D 相对位姿约束 $T_{LR}^* = ({}^P T_L)^{-1} {}^P T_R$，默认启用 `symmetric=True`（正反对称验收，消除参考手选择偏差） |
| **全过程姿态策略** | **支持** | `free`（自由旋转）、`hold`（保持起点完整姿态）、`upright`（允许绕规划系指定轴转向，禁止倒置）；终点始终跟踪完整 6D 姿态 |
| **CoM 支撑区平衡** | **可选支持** | 通过 `support_bounds` 或 `support_polygon` + `support_margin` 在规划系 XY 平面施加静态质心约束 |
| **抓持附着与负载** | **支持（事务作用域）** | `attached_payload()` / `attached_payload_from_scene()` 支持**纯几何附着**（省略惯性参数或 `mass=0.0`）与**带惯量附着**（平行轴合并）；异常或未 `release()` 自动回滚 |
| **边界预检与诊断** | **支持** | 单问题 `plan_pose()` 进入 IK 前自动检查起终点一致性；`result.pose_task_metrics` 返回不扣死区、去 padding 的原始物理误差（米/弧度） |
| **动力学模式** | **支持 `kinematic` / `single-arm`** | `enable_inverse_dynamics=False` 跳过力矩验收但仍计入质量与 CoM；`True` 时采用参考臂单分支全负载近似 |
| **图搜索回退** | **仅 `rrt`** | `BimanualCarryCfg` 强制 `graph_planner_algorithm="rrt"`，新请求前自动清理上一次自动安装的图约束 |
| **笛卡尔空间路点规划** | **不支持** | 当前 `plan_pose_waypoints()` 仅支持独立子集 `tool_frames` 跟踪，**不支持**叠加双臂刚性相对变换约束 |
| **C++ 原生部署（`cpp_runtime`）** | **不支持** | 导出器（`export_robot_aot.py`）会显式报错拒绝含相对变换、对称约束、路径姿态准则或 CoM 的配置 |
| **批量 / Goalset 搬运预检** | **不支持** | 属于后续 v2 范围 |
| **双手受力分配 / 内力控制** | **未接入 rollout** | `curobo/_src/robot/dynamics/wrench_payload.py` 仅为可微纯张量内部基础模块，尚未接入规划器 |
| **接触摩擦 / 连续时间保证** | **不支持** | 验收基于有限离散采样（含端点），不构成连续时间严格保证；内力与滑移需由下游控制层处理 |

> **坐标系与单位约定**：全部外部位姿均表达在模型固定规划参考系 `P` 中；长度单位为**米**、角度为**弧度**、时间为**秒**、质量为**千克**、惯量为 `kg·m²`（`[xx, yy, zz, xy, xz, yz]`）、四元数为 **`wxyz`**（须归一化）；运行时张量为模型所在 CUDA 设备上的 `float32`。

---

## 2. 标准化公开接口一览

| 环节 | 公开接口 | 导入路径 | 核心说明 |
| --- | --- | --- | --- |
| **任务配置** | `BimanualCarryCfg` | `curobo.motion_planner`<br>`curobo.model_predictive_control` | 组装 `ik`、`trajopt`/`mpc`、`metrics` 与 `rrt` rollout；调用 `.create_planner_cfg()` 生成静态 `MotionPlannerCfg`，或 `.create_mpc_cfg()` 生成实时 `ModelPredictiveControlCfg` |
| **抓取转换** | `ToolPose.from_grasps()` | `curobo.types` | 统一支持感知系双抓取位姿或物体系抓取位姿（`planning_from_source` / `source_from_object` / `grasp_from_tcp`） |
| **相对关系** | `ToolRelativeTransformTarget.from_tool_pose()`<br>`.goal_from_reference_pose()` | `curobo.types` | 从抓稳 FK 提取 $T_{LR}^*$；由参考手目标推导双手 `GoalToolPose` |
| **负载作用域** | `planner.attached_payload()`<br>`planner.attached_payload_from_scene()`<br>`planner.payload_inertia()` | `MotionPlanner` 方法 | `with` 上下文管理器；场景附着返回 `ScenePayload`，调用 `payload.release(js)` 后正常退出才提交释放位姿 |
| **规划执行** | `planner.plan_pose(..., tool_relative_transform_target=...)` | `MotionPlanner` 方法 | 复用标准 `MotionPlanner`（一次构造、预热并复用；兼容 CUDA Graph） |
| **误差诊断** | `result.pose_task_metrics`（`PoseTaskMetrics`） | `curobo.types` | 原始物理误差：`terminal_position_error`、`terminal_rotation_error`、`max_relative_position_error`、`max_relative_rotation_error`、`max_path_rotation_error` |

---

## 3. 最小标准调用模板

```python
from curobo.motion_planner import BimanualCarryCfg, MotionPlanner
from curobo.types import JointState, Pose, ToolRelativeTransformTarget

# 1. 构造一次、预热并复用
carry_cfg = BimanualCarryCfg(
    tool_frames=("left_tcp", "right_tcp"),
    reference_tool_frame="left_tcp",
    orientation_policy="upright",       # "free" | "hold" | "upright"
    upright_axis=(0.0, 0.0, 1.0),
    position_tolerance=0.003,           # 米
    orientation_tolerance=0.02,         # 弧度
    symmetric=True,
    # 可选 CoM 支撑区：
    # support_bounds=(-0.3, 0.3, -0.3, 0.3),
    # support_margin=0.05,
)
planner = MotionPlanner(carry_cfg.create_planner_cfg(
    robot="your_robot.yml",
    scene_model="your_scene.yml",
    collision_cache={"cuboid": 16, "mesh": 4},
    enable_inverse_dynamics=False,      # True 时启用参考臂单分支力矩检查
))

# 2. 从抓稳状态实测 FK 建立固定相对关系，并推导双手目标
start = JointState.from_position(q_meas, joint_names=meas_names).reorder(planner.joint_names)
start_tools = planner.kinematics.compute_kinematics(start).tool_poses
relation = ToolRelativeTransformTarget.from_tool_pose(start_tools, "left_tcp")
goal = relation.goal_from_reference_pose(Pose.from_list([0.5, 0.1, 0.9, 1, 0, 0, 0]))
# 注意：预热须直接调用带 tool_relative_transform_target 的 plan_pose（而非无参 planner.warmup()），
# 否则 CUDA Graph 会按“无相对目标”布局捕获，后续传入 relation 时触发重置报错。

# 3A. 纯几何附着（不修改质量/质心/惯量）
with planner.attached_payload_from_scene("attached_object", start, ["box"]) as payload:
    result = planner.plan_pose(goal, start, tool_relative_transform_target=relation, max_attempts=4)
    if result is not None and bool(result.success.any()):
        traj = result.get_interpolated_plan()
        metrics = result.pose_task_metrics
        # 实际执行到位并松爪后，再调用 payload.release(release_joint_state)

# 3B. 带惯量附着（mass、com [3]、inertia [6] 须同时提供）
# with planner.attached_payload_from_scene(
#     "attached_object", start, ["box"], mass=0.5, com=com_local, inertia=inertia_local
# ) as payload:
#     ...
```

> **纯几何附着契约**：`attached_payload()` 与 `attached_payload_from_scene()` 支持省略 `mass`/`com`/`inertia`（或仅传 `mass=0.0`）以进行纯几何附着；若只提供其中部分参数（如仅传 `mass=1.0`），会显式报错拒绝。`payload_inertia()` 始终要求 `mass > 0`。

---

## 4. 关键默认参数与当前验证覆盖

为避免 RRT 折线转为 B-spline 种子时因过度切角而偏离毫米级闭链流形，`BimanualCarryCfg.create_planner_cfg()` 默认配置了更忠实的几何拟合参数（均可通过 `**planner_options` 显式覆盖，且**不影响普通非搬运规划的默认值**）：

- `num_knots = 24`（普通规划仍为 `16`）
- `graph_seed_acceleration_regularization = 0.01`（普通规划仍为 `0.5`）
- `graph_seed_timing_regularization = 0.0`（普通规划仍为 `10.0`）
- `graph_seed_irls_iterations = 1`（普通规划仍为 `2`）
- TrajOpt `scene_collision_cfg.weight` 保持默认的 `100000.0`（实测拉高至 `1e6` 会将双手推离闭链流形导致绕障成功率回退）。

**当前跨机器人实测覆盖**：
- **Dual UR10e**（12 DoF 固定双臂）：已完成 `free`/`hold`/`upright`、虚拟与场景事务及带物绕障回归；忠实拟合将 RRT→B-spline 拟合种子最大相对位置误差从 `7.00 mm` 压至 `2.47 mm`。
- **Gento Luna V3.0**（22 DoF 轮式人形，含 CoM）：`directions`（12/12）、`rotation`（4/4）、`detour`（2/2）全部通过。
- 其余双臂机器人可直接复用本接口，上线前须使用自身模型与场景重新验证。

---

## 5. 实时避障 MPC（`create_mpc_cfg` 与在线安全护栏）

对于动态障碍物与在线目标跟踪，可直接复用同一个 `BimanualCarryCfg` 构造实时闭环 `ModelPredictiveControl`（同样兼容 CUDA Graph 与事务级负载附着）：

```python
from curobo.model_predictive_control import BimanualCarryCfg, ModelPredictiveControl
from curobo.types import Pose, ToolRelativeTransformTarget

carry_cfg = BimanualCarryCfg(
    tool_frames=("left_tcp", "right_tcp"),
    orientation_policy="hold",
    position_tolerance=0.005,
    orientation_tolerance=0.03,
)
mpc = ModelPredictiveControl(carry_cfg.create_mpc_cfg(
    robot="your_robot.yml",
    scene_model="your_scene.yml",
    collision_cache={"cuboid": 8},
    optimization_dt=0.025,
    warm_start_optimization_num_iters=50,   # 须为 inner_iters(25) 的整数倍
    cold_start_optimization_num_iters=100,
    use_graph_seed=True,                    # 开启闭链 RRT 自动破局
    use_cuda_graph=True,
))

mpc.setup(start, tool_relative_transform_target=relation)
mpc.warmup_graph_seed()
with mpc.attached_payload("attached_object", start, box_spheres):
    mpc.update_goal_tool_poses_with_graph_seed(goal, current_state=start)
    for _ in range(steps):
        mpc.scene_collision_checker.update_obstacle_pose("obs", obs_pose)
        result = mpc.optimize_action_sequence(current)
        if not result.command_valid:
            controller.stop()  # 应用提供的独立停止接口
            break
        # 按 result.action_dt 依次执行 action_sequence 的各个点，然后刷新实测状态。
        # action_buffer 是优化器种子。
        # 原始物理误差：result.pose_task_metrics
```

- 使用搬运配置时，`plan_pose()` 和 `mpc.setup()` 必须提供 `tool_relative_transform_target`，关节顺序须与模型一致。更换抓取关系时重新调用 `setup()`。新目标须与抓稳时的双手关系和姿态策略一致。
- 更新搬运目标时，默认通过内置 IK 求解关节目标并初始化轨迹。IK 按远端目标求解，MPC 仍逐步检查运动约束。IK 失败时，示例使用 `run_ik=False` 更新笛卡尔目标。
- `optimization_dt` 是相邻指令的时间间隔。默认示例每次求解后依次执行 4 个 25 ms 速度指令，反馈位置、速度和加速度。日志中的 `exec_goal_err` 是每轮结束时两手实际位置误差的最大值，`term_pos_err` 是预测终点误差。求解耗时不包含伺服执行时间。
- MPC 的双手相对位姿代价会持续修正小误差。验收和停机仍使用各自的容差。
  `optimization_tolerance_scale` 继续用于 MPC 的单手位姿代价以及 IK 和离线轨迹优化。
- 仿真示例取相邻速度样本的平均值作为每个伺服周期的目标速度。第一段从反馈速度开始。
  制动时直接使用已校验的速度序列。这个转换只用于示例中的伺服器，求解器仍返回原始采样值。
- 无界面示例的 `Grasp` 统计包含预热动作及每个已执行的伺服采样点。
  `peak_command` 和 `peak_executed` 分别表示下发片段和实际执行相对抓取目标的最大位置误差。
  `peak_tracking_error` 表示在参考手坐标系中逐点比较两条轨迹的相对位置后取最大距离。
  三项单位均为毫米，峰值可能出现在不同采样点。
- 默认启用 `enable_safety_guard`。近期窗口内逐项检查物理约束、相对误差和路径姿态。已与场景重叠时，仅允许每个碰撞球的穿透量都不增加且至少一个减小。该判据按球统计，无法区分同一球接触的不同障碍物。
- `deceleration_triggered=True` 表示优化指令被拒绝。控制器根据实测位置、速度和加速度构造同步制动候选，并逐点复检至停止。速度采用三次曲线，时长受 `deceleration_time`、`max_deceleration_time` 和预测窗口限制。未指定时长时，从一个控制节点间隔开始，若复检失败则逐次加倍至上限。单机器人搬运时，若制动起点已与场景碰撞，且前两个采样点由反馈固定，控制器会在首次完整复检失败后要求停机。延长制动时间无法消除起点碰撞。该路径独立于种子生成器的 `deceleration_profile`。
- **优先检查 `stop_required`**。若为真，`action_sequence` 或 `next_action` 为空，应用须调用独立停止接口。禁止继续发送旧指令或使用 `action_buffer`。开启图搜索时连续失败可触发重新播种，`graph_reseed_triggered` 只表示已尝试。验收基于离散采样和当前场景。
- 开启搬运护栏后，`optimize_next_action()` 在返回缓存指令前会按最新场景复检。若使用 `optimize_action_sequence()`，场景在批次执行中发生变化时，调用方应停止使用剩余指令并重新求解。
- 停机后继续传入最新实测状态。求解器保留原目标，重新检查近期窗口，仍有场景穿透时不恢复运动。若停机位置已与障碍物重叠，自动重播种会跳过该起点。应用仍负责确认独立停止已完成及是否允许恢复。
- **可运行示例**：`python -m curobo.examples.guides.bimanual_carry_mpc --attach-box --visualize`（Dual UR10e）与 `python -m curobo.examples.reference.gento_luna_bimanual_carry_mpc --attach-box --visualize`（Gento Luna V3.0 + CoM）。

### 判断本轮能否下发指令

从 `curobo.model_predictive_control` 导入 `MPCStatus` 和 `MPCFailureReason`。
先检查 `result.command_valid`。它表示当前配置允许返回单步指令或指令片段。
关闭护栏会减少检查项。应用仍负责检查控制周期和实测状态的时效性。

| `result.status` | 本轮含义 |
| --- | --- |
| `TRACKING` | 正常跟踪，可以取用指令 |
| `DECELERATING` | 本轮使用通过复检的制动或静止保持指令 |
| `STOP_REQUIRED` | 无可用指令，调用独立停止接口并丢弃旧指令 |
| `RECOVERING` | 停机后首次直接通过检查的优化结果，应用确认允许恢复后再执行 |

状态按求解窗口返回，同一窗口的缓存指令沿用该状态。成功修改目标会清空剩余指令。
位置、速度、加速度或加加速度含 NaN 或无穷值时，两个优化接口都返回
`STOP_REQUIRED` 和 `INVALID_STATE`，保留原目标，等待有效反馈。

`failure_reasons` 是整个批次的位掩码。例如，用
`result.failure_reasons & MPCFailureReason.WORLD_COLLISION` 判断场景碰撞。
制动成功时保留原优化轨迹被拒绝的原因。制动也失败时合并最后一次制动检查的原因。
`TOOL_POSE_PATH` 表示路径姿态策略未通过，`RELATIVE_POSE` 表示双手相对位姿超限。

`feasible` 沿用 `success` 的整段预测约束判定，要求停机时为假。
`goal_converged` 按预测首样本的目标容差判定。
两者均按批次元素返回。目标未到达或预测远端存在碰撞时，近期仍可能有可用指令。
搬运模式下启用的 CoM 和 ZMP 检查覆盖完整预测窗口。

### 拒绝超时指令

为 Python MPC 配置 `solve_timeout_s=0.025` 可将每次请求的预算设为 25 ms。
`ModelPredictiveControlCfg.create()` 和 `carry_cfg.create_mpc_cfg()` 均接受该参数。
默认值为 `None`，关闭超时判定。预算必须是有限正数，单位为秒。

启用后，`optimize_next_action()` 和 `optimize_action_sequence()` 从进入接口开始计时，
等当前 CUDA 流完成后再检查截止时间。用 `result.total_time` 查看本次调用的墙钟耗时（秒）。
`result.solve_time` 保留原 CUDA 事件计时语义。关闭事件计时后，超时检查仍然生效。
预算包含反馈检查、求解和结果整理，不包含调用前的反馈采集、场景更新或返回后的通信与执行。

- 超时时，整个批次返回 `STOP_REQUIRED`，`command_valid` 为假。
  用 `result.failure_reasons & MPCFailureReason.TIMEOUT` 判断超时。
  同时发生的碰撞等失败原因仍保留。单步指令、指令序列和返回的种子均为空。
- 应用须独立停机并丢弃之前取出的剩余指令。连续超时次数记录在
  `result.consecutive_timeouts`，按时返回或调用 `reset_robot()` 后清零。
  计数归零不表示可以下发指令，仍需检查 `command_valid` 和控制器恢复许可。
- 单步缓存的第 `i` 个指令（从 0 开始）还受原求解开始时间加
  `i * optimization_dt + solve_timeout_s` 限制。调用前已过期则用当前反馈重新求解，
  复检期间过期则拒绝该指令。整段接口仅在返回时检查一次，后续调度由调用方负责。

超时判定不会中断 GPU 内核。实机控制器需要独立的超时监控，在求解器迟迟未返回时也能停机。
两个搬运示例均支持 `--solve-timeout-ms 25`。
在正式循环中，示例还会在交给模拟伺服器前按同一预算复查耗时。
无界面示例从反馈处理开始计时，Viser 从调用求解器开始计时。
若求解器返回可用指令但外层耗时已超限，示例会丢弃指令并模拟独立停止。
压力测试从静止反馈重新求解。`dispatch_timeouts` 只统计这类额外拒绝。
无界面示例丢弃仅因超时被拒绝的首次预热结果，
保持初始静止状态并按相同预算重试一次。预热超时单独打印，不计入正式循环的 `timeouts`。
`longest_timeout_streak` 表示正式循环内最长的连续超时次数。

### Gento Luna 负载与质心验证

```bash
python -m curobo.examples.reference.gento_luna_bimanual_carry_mpc --attach-box --payload-mass 2 --body-mode whole-body --com on --stress
```

去掉 `--stress` 可单独验证移动障碍物。比较不同负载时保持场景、步数和初始关节一致。质量单位为 kg，零质量仅添加箱体碰撞几何。确认日志中的总质量和初始质心与预期相符。

启用支撑区域后，`result.com_support_clearance` 提供形状为 `[batch, horizon]` 的余量，单位为米。正值表示在扣除安全边距后的区域内，负值表示越界。未启用该约束时返回 `None`。搬运护栏检查完整预测窗口的质心，包括制动轨迹。无界面示例分别报告已采用轨迹的最小预测余量和所有模拟伺服采样点的最小执行余量。仍需单独检查 `stop_required`。

配置支撑区域的双臂搬运 MPC 默认使用 0.5 的质心居中权重，并在启用关节目标时对中间采样点使用 0.05 的关节目标权重系数。支撑边界和越界判据不变。Gento 示例使用固定基座下的静态质心投影，实际轮地接触、制动距离和动态平衡需另行验证。

### 检查动态支撑余量

在水平地面、固定基座且无额外外力的模型中，可用零力矩点（ZMP）检查运动和制动过程中的支撑余量。Gento Luna 示例使用 `base_Link` 下的地面高度 0 m。

```bash
python -m curobo.examples.reference.gento_luna_bimanual_carry_mpc \
    --attach-box --payload-mass 5 --zmp-plane-height 0 --stress
```

在 Python 中，给已配置支撑区域的 `BimanualCarryCfg.create_mpc_cfg()` 传入 `zmp_plane_height=0.0`。其他机型须按自身基座坐标系设置支撑平面高度。默认值 `None` 关闭该检查。开启时须保留安全护栏。

- `result.zmp_support_clearance` 是每个预测采样点相对于内缩支撑边界的有符号余量，形状为 `[batch, horizon]`，单位为米，正值表示在区域内。关闭时返回 `None`。
- `mpc.compute_zmp(samples)` 返回基座坐标系的 XY，形状为 `[batch, horizon, 2]`。按 MPC 关节顺序提供带名称的位置、速度和加速度，总样本数不得超过一次 MPC 预测窗口。法向力非正或合力矩数据无效时返回 NaN。
- 优化器保留静态质心目标。下发前的护栏用完整连杆树和当前载荷惯性计算基座反力与力矩，逐点拒绝 ZMP 越界或无效的候选，并对制动候选执行相同检查。仍须优先检查 `stop_required`。
- 无界面示例按每个模拟伺服采样点的关节状态单独计算执行余量。模拟独立停止直接清零速度和加速度，最小余量不覆盖真实急停瞬态。

当前实现仅适用于 Python 双臂搬运 MPC，假定重力沿基座负 Z 方向，大小为 9.81 m/s²。模型不计算各轮接触力、滑移或底盘运动。使用前须核对接触平面、支撑区域和惯性参数。

### 在 L-BFGS 中优化动态支撑余量

在上述检查基础上，可以给双臂搬运 MPC 添加可微的 ZMP 边界代价。以下参数用于 Gento Luna 仿真对比。

```bash
python -m curobo.examples.reference.gento_luna_bimanual_carry_mpc \
    --attach-box --payload-mass 5 --zmp-plane-height 0 \
    --zmp-weight 300 --zmp-activation-distance 0.08 --stress
```

Python 接口使用 `carry.create_mpc_cfg(robot=robot, zmp_plane_height=0.0, zmp_weight=300.0, zmp_activation_distance=0.08)`。须先给 `carry` 配置矩形或凸多边形支撑区域。

| 参数 | 默认值 | 行为 |
|---|---:|---|
| `zmp_weight` | 0 | 零值关闭优化代价，保留由 `zmp_plane_height` 启用的硬性检查 |
| `zmp_activation_distance` | 0.05 m | 在已扣除安全边距的边界内侧开始施加惩罚，零值仅惩罚越界 |

每个采样点按各边分别计算超出软边界的倾覆力矩，除以含负载的总重力后取正部平方并加权求和。此形式避免在垂向力接近零时除以垂向力。优化器通过逆动力学将梯度传回关节位置、速度和加速度。支撑区域、制动复检和停机条件保持不变。IK 和 RRT 继续使用原有约束。

比较时把 `--zmp-weight` 改为 0，保持其余设置相同。分别测试常规移动障碍和重复封堵，记录最小执行余量、目标误差、制动次数和延迟。增大激活距离可能影响到达精度，激活距离也不保证实际执行余量达到该值。

### 测试关节反馈延迟和编码器噪声

在无界面示例的原命令后加上 `--feedback-delay-ticks 2 --feedback-noise-std 0.0001`。
默认每个伺服周期为 25 ms，两周期对应 50 ms。延迟范围为 0 到 3 个周期。
位置噪声为固定种子 42 的独立高斯噪声，标准差按关节单位指定，旋转关节为 rad。
再加上 `--raw-feedback`，可用相同的噪声序列直接发送最新收到的延迟样本做对照。
省略扰动参数时，MPC 直接使用仿真状态。

补偿模式假定收到的速度和加速度准确。先用速度将同一批次中已收到的位置样本对齐到最新测量时刻，
取平均后，按已发送的速度目标推算缺失的周期。伺服限幅或外力可导致目标速度与实际速度不一致。
独立停机确认后使用新的静止反馈，丢弃停机前的指令。延迟只作用于 MPC 反馈通道，
本地伺服器、障碍物更新和执行指标仍使用仿真状态。此实验没有模拟指令传输延迟。

`Feedback` 的 `peak_joint_error` 是运动期间输入 MPC 的关节位置与仿真位置之间最大的单关节绝对差。
统计耗时包含反馈补偿。比较时保持步数、载荷和其他参数一致，检查 `Grasp`、支撑余量及恢复次数。

### 重复封堵与恢复测试

```bash
python -m curobo.examples.guides.bimanual_carry_mpc --attach-box --stress --steps 120
```

添加 `--use-graph-seed` 可验证闭链 RRT 模式。测试保留移动障碍物，在从零计数的第 5–19 和 27–33 轮加入第二个障碍物，覆盖初始抓取区域。预期两次停止、两次恢复，封堵期间 `blocked_commands` 与 `blocked_reseeds` 均为零。检查最后一轮的 `exec_goal_err`，确认双手回到原目标。耗时分位数包含停机期间的求解。

压力测试按状态打印 `Latency`。比较 `tracking`（跟踪）、`stop_entry`（进入停机）、
`stopped`（持续停机复检）、`recovering`（恢复）和 `decelerating`（制动）的耗时。
仅显示本轮出现过的状态。`n` 为样本数，`median` 和 `worst` 分别为中位和最大耗时。
计时从反馈处理开始，到求解返回并同步 GPU 为止，排除预热、场景更新与模拟执行。
`over_budget` 统计超过单个伺服周期 `budget_ms` 的次数，仅用于诊断。
该统计从处理模拟反馈开始，计时范围比求解接口更宽。
`Deadline` 行分别统计求解器超时和下发前额外拒绝的次数，预算可独立于伺服周期设置。

压力测试和 Viser 将独立停止模拟为保持当前关节位置并清零运动导数。该假设没有模拟实际制动距离和控制延迟。Viser 在停止期间定期复检，取消勾选 Run MPC 可暂停自动恢复。

**实时避障演示（Dual UR10e + 附着箱体）**：

<img src="../../assets/images/dual_ur10e_bimanual_mpc_avoidance.webp" alt="Dual UR10e bimanual rigid-carry MPC dynamic obstacle avoidance" width="440" />

