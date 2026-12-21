<!-- SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# cuRobo

*CUDA Accelerated Robot Library*

**[Documentation](https://nvlabs.github.io/curobo) | [Paper](https://arxiv.org/abs/2611.06913)**

> [!NOTE]
> cuRoboV2 is a significant rewrite and the public API has changed from cuRobo v1.
> If you depend on the v1 API, pin to the [`v0.7.8`](https://github.com/NVlabs/curobo/tree/v0.7.8) tag.

cuRobo is a CUDA-accelerated library for robot motion generation, built on
PyTorch, CUDA, and Warp. It provides GPU-parallel algorithms for
forward/inverse kinematics, collision checking, trajectory optimization,
geometric planning, GPU-native perception, and whole-body motion generation,
scaling from single-arm manipulators to high-DoF humanoids.

Key capabilities:
- **Dynamics-aware trajectory optimization** with B-spline representation enforcing smoothness and torque limits
- **GPU-native ESDF perception** that generates dense signed distance fields from depth images, up to 10x faster than state-of-the-art
- **Scalable whole-body computation** including topology-aware kinematics, differentiable inverse dynamics, and map-reduce self-collision for high-DoF robots
- **Collision-free motion generation** combining IK, geometric planning, and trajectory optimization.

## `dev` 分支扩展功能

相较于上游 `origin/main`，当前 `dev` 分支重点新增并验证了以下四项能力（均兼容 CUDA Graph 与 Python 公开 API）：

1. **可微质心（CoM）防倾覆支撑区约束（`com_support_cfg`）**
   - 支持在规划参考系 XY 平面配置矩形（`support_bounds`）或任意凸多边形（`support_polygon`）+ 内缩安全余量（`margin`），覆盖 IK、TrajOpt（平滑边界惩罚 + 居中引导）、Metrics（硬约束验收）与 RRT 采样投影全阶段。
2. **子集 `tool_frames` 笛卡尔路点规划（`plan_pose_waypoints`）**
   - 在多末端/双臂模型上支持仅为部分 `tool_frames` 指定笛卡尔路点，未指定的手臂保持自由协同避碰，而非强制锁死在起点位姿。
3. **双臂刚性协同搬运规划（`BimanualCarryCfg`）**
   - 面向任意双臂/人形机器人的 Python 公开 API 静态闭链搬运规划与实时闭链 MPC 避障方案，详见下方介绍与 [快速参考指南](docs/reference/bimanual_carry_guide.md) / [完整设计契约](docs/reference/bimanual_carry_contract.md)。
4. **实时双臂刚性搬运 MPC 与在线安全守护（`BimanualCarryCfg.create_mpc_cfg()`）**
   - 将闭链相对位姿约束、路径姿态策略、可选 CoM 支撑区、事务级负载附着与闭链 RRT 重采样完整接入 `ModelPredictiveControl`（`use_cuda_graph=True`），并内置在线安全守护（越界时仅对下发指令执行原地安全保持并保留内部 L-BFGS warm-start 进度、连续失败自动 RRT 重采样、极端发散自动重置）。

### 双臂刚性协同搬运（Bimanual Rigid Carry）

#### 核心能力
- **闭链 6D 相对位姿约束**：从抓稳状态 FK 提取固定相对变换 $T_{LR}^*$（`ToolRelativeTransformTarget`），支持 `symmetric=True` 正反对称验收，消除参考手选择偏差，典型相对位置误差 `< 3 mm`、相对姿态误差 `< 0.02 rad`。
- **三种全过程姿态策略**：支持 `free`（自由旋转）、`hold`（全程保持起点姿态）、`upright`（允许绕指定竖直轴转向，禁止倾倒）；终点始终严格跟踪完整 6D 目标位姿。
- **事务级负载与纯几何附着**：`MotionPlanner.attached_payload()` / `attached_payload_from_scene()` 以 `with` 上下文管理负载生命周期，同时支持**纯几何附着**（`0 kg` 禁入区，防止躯干/手臂穿入双手之间）与**带惯量附着**（平行轴合并质量/质心/惯量）；异常或未 `release()` 自动回滚。
- **闭链流形投影 RRT 与忠实种子拟合**：在避障绕行场景下自动启用闭链流形投影 RRT，并针对搬运任务默认采用更忠实的 B-spline 种子拟合配置（`num_knots=24`、低加速度/时间正则），避免折线转样条时切角偏离毫米级闭链流形。
- **全身平衡与边界安全预检**：可选叠加静态 CoM 支撑区约束；`plan_pose()` 进入 IK 前自动检查起终点一致性与边界合法性，并返回不扣死区、去 padding 的原始物理误差 `result.pose_task_metrics`（`PoseTaskMetrics`）。
- **实时闭链 MPC 动态避障**：通过 `BimanualCarryCfg.create_mpc_cfg()` 一键构建支持 CUDA Graph 的双臂闭链 MPC，在线跟踪目标位姿并协同避让动态障碍物；支持 `mpc.attached_payload()` 事务级负载附着与在线安全守护（`enable_safety_guard`、`max_relative_position_error`、`auto_graph_reseed_after_failures`）。
- **跨机器人通用性**：不绑定特定机器人，已在 **Gento Luna V3.0**（22 DoF 轮式人形，含 CoM）与 **Dual UR10e**（12 DoF 固定双臂）上完成回归验证；公开示例见 [bimanual_carry.py](curobo/examples/guides/bimanual_carry.py)、[gento_luna_bimanual_carry.py](curobo/examples/reference/gento_luna_bimanual_carry.py)、[bimanual_carry_mpc.py](curobo/examples/guides/bimanual_carry_mpc.py) 与 [gento_luna_bimanual_carry_mpc.py](curobo/examples/reference/gento_luna_bimanual_carry_mpc.py)。

#### 功能演示

**1. Gento Luna V3.0：基础协同（纯几何禁入区）与全身 / 仅双臂对比**

| 无负载协同 + 0 kg 纯几何禁入区（`free / hold`） | 仅双臂模式（`--body-mode arms`） | 全身协同模式（`--body-mode whole-body`） |
| :---: | :---: | :---: |
| ![Gento bimanual free carry with geometry-only keepout box](assets/images/gento_bimanual_free_keepout.webp) | ![Gento bimanual arms-only mode](assets/images/gento_bimanual_arms_only.webp) | ![Gento bimanual whole-body mode](assets/images/gento_bimanual_whole_body.webp) |

**2. Gento Luna V3.0：空手横向绕障（CoM 开关对比）与带物绕障（0.5 kg）**

| 空手横向绕障 + CoM 开启（`--com on`） | 空手横向绕障 + CoM 关闭（`--com off`） | 带 0.5 kg 箱体绕障（`loaded`，空手直达无碰撞） |
| :---: | :---: | :---: |
| ![Gento bimanual obstacle detour with CoM on](assets/images/gento_bimanual_obstacle_com_on.webp) | ![Gento bimanual obstacle detour with CoM off](assets/images/gento_bimanual_obstacle_com_off.webp) | ![Gento bimanual loaded box detour](assets/images/gento_bimanual_loaded_detour.webp) |

**3. 跨机器人通用性：Dual UR10e 带 1 kg 虚拟箱体搬运与绕障**

| Dual UR10e 无障碍协同搬运（`clear`） | Dual UR10e 带物绕障（`detour`） |
| :---: | :---: |
| ![Dual UR10e bimanual carry clear](assets/images/dual_ur10e_bimanual_clear.webp) | ![Dual UR10e bimanual carry detour](assets/images/dual_ur10e_bimanual_detour.webp) |

**4. 实时双臂闭链 MPC 动态避障（Dual UR10e + 附着箱体）**

| Dual UR10e 实时闭链 MPC 动态避障（`bimanual_carry_mpc --attach-box --visualize`） |
| :---: |
| <img src="assets/images/dual_ur10e_bimanual_mpc_avoidance.webp" alt="Dual UR10e bimanual rigid-carry MPC dynamic obstacle avoidance" width="440" /> |

#### 当前边界与后续 TODO

当前 v1 双臂搬运为 **Python 公开 API**、**单问题单终点（`batch=1, goalset=1`）**、**运动学 / 单臂近似力矩**版本，以下能力规划在后续迭代中完成：

- [x] **实时双臂闭链 MPC 与在线安全守护**：通过 `BimanualCarryCfg.create_mpc_cfg()` 将闭链约束、CoM 支撑区、负载附着与在线安全守护接入 `ModelPredictiveControl`。
- [ ] **双臂闭链笛卡尔路点规划**：将 `ToolRelativeTransformTarget` 与 `plan_pose_waypoints()` 集成，支持沿指定多段笛卡尔路径保持双臂刚性闭链搬运。
- [ ] **`cpp_runtime` 原生 C++ 部署支持**：在 C++ 运行时与 AOT 导出器中支持相对变换约束、对称验收、路径姿态准则与 CoM 支撑区约束（当前 `export_robot_aot.py` 会显式拒绝导出）。
- [ ] **批量与 Goalset 搬运规划**：放开 `max_batch_size=1`、`num_goalset=1` 与 `multi_env=False` 限制，支持批量并行搬运与多候选抓取目标集。
- [ ] **动态平衡与连续时间验证**：从当前静态 CoM XY 投影与离散稠密采样验收（240/960 Hz）扩展到动态稳定性（如 ZMP）与更严格的连续时间安全校验（注：双臂精确内力与力矩分配定位由下游全身控制层 WBC/QP 承担，规划/MPC 层聚焦运动学轨迹、碰撞几何与质量/质心约束）。

## C++ Runtime

Start with [AGENTS.md](AGENTS.md) for the Python-first integration workflow: validate the
robot and motion quality, allocate collision caches, warm up once, and reuse solvers.

The [`cpp_runtime/`](cpp_runtime/README.md) directory contains backend-neutral
C++ APIs for robot kinematics, goalset inverse kinematics, paired-candidate
time-optimal B-spline seed fitting, joint-space trajectory optimization with
timestep refinement, paired-lane bidirectional RRT over IK solutions, composed
joint-space motion planning, single-pose IK-to-RRT-to-TrajOpt planning, goalset
grasp approach/insertion/lift, single-scene collision data, voxel sphere fitting,
grasped-object attachment, and the block-sparse mapper. Python remains the source
of truth for production cuRobo and Warp kernels, while C++-specific export glue
lives under `cpp_runtime/robot/kernels/`. Generated architecture-specific artifacts
are not committed.

## Citation

If you found this work useful, please cite cuRoboV2-Fast,

```
@misc{curobo_v2_fast,
      title={cuRoboV2-Fast: Fast Torque-Limited Collision-Free Motion Planning},
      author={Balakumar Sundaralingam and Adithyavairavan Murali and Stan Birchfield},
      year={2026},
      eprint={2611.06913},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.06913}
}
```

## Contributing

Contributions are welcome. Bugs: [open an issue](https://github.com/NVlabs/curobo/issues). General usage questions: [GitHub Discussions](https://github.com/NVlabs/curobo/discussions). For pull requests, please read [`CONTRIBUTING.md`](CONTRIBUTING.md). All commits must include a DCO sign-off (`git commit -s`).

## License

cuRobo is released under the [Apache 2.0 license](LICENSE).

The example robot assets bundled in this repository are provided under their respective licenses. See [LICENSE_ASSETS](LICENSE_ASSETS) for details.

| Asset directory | License | Local license file |
| --- | --- | --- |
| [franka_description](curobo/content/assets/robot/franka_description/) | Apache-2.0 | [LICENSE](curobo/content/assets/robot/franka_description/LICENSE) |
| [g1](curobo/content/assets/robot/g1/) | BSD-3-Clause | [LICENSE](curobo/content/assets/robot/g1/LICENSE) |
| [ur_description](curobo/content/assets/robot/ur_description/) | BSD-3-Clause | [LICENSE](curobo/content/assets/robot/ur_description/LICENSE) |

## Third-Party Software

This project will download and install additional third-party open source software projects. Review the license terms of these open source projects before use.

Dependency licenses and attributions are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.**
