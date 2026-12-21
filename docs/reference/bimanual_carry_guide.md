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
    mpc.update_goal_tool_poses(goal, run_ik=False)
    for _ in range(steps):
        mpc.scene_collision_checker.update_obstacle_pose("obs", obs_pose)
        result = mpc.optimize_action_sequence(current)
        # 在线安全护栏诊断：result.deceleration_triggered / result.graph_reseed_triggered
        # 原始物理误差：result.pose_task_metrics
```

- **在线安全护栏**：`create_mpc_cfg()` 默认开启 `enable_safety_guard=True`，在近期下发窗口（`2 * interpolation_steps` 步）内监控碰撞/限位可行性与相对位姿误差（默认阈值 `max(2 * tol, 0.008 m)` / `max(2 * tol, 0.05 rad)`）；越界时仅对外部下发指令执行原地安全保持（`deceleration_triggered=True`），同时保留内部 L-BFGS warm-start 进度（仅在全视野相对误差严重发散 `> 300 mm` 时重置），在 `use_graph_seed=True` 且连续触发 `auto_graph_reseed_after_failures` 次（默认 `3`）时自动调用闭链 RRT 换种子（`graph_reseed_triggered=True`）。
- **可运行示例**：`python -m curobo.examples.guides.bimanual_carry_mpc --attach-box --visualize`（Dual UR10e）与 `python -m curobo.examples.reference.gento_luna_bimanual_carry_mpc --attach-box --visualize`（Gento Luna V3.0 + CoM）。

**实时避障演示（Dual UR10e + 附着箱体）**：

<img src="../../assets/images/dual_ur10e_bimanual_mpc_avoidance.webp" alt="Dual UR10e bimanual rigid-carry MPC dynamic obstacle avoidance" width="440" />

