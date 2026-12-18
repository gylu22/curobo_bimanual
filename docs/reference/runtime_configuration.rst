.. _runtime_configuration:

Runtime Configuration
=====================

.. automodule:: curobo._src.runtime
   :members:
   :undoc-members:

Inverse dynamics in motion planning
----------------------------------

``MotionPlannerCfg.create(enable_inverse_dynamics=False)`` disables inverse-dynamics
computation and effort constraints throughout IK, path search, trajectory optimization,
dense validation, and time optimization. Collision checking and joint position,
velocity, acceleration, and jerk limits remain active. ``enable_timeopt`` remains
independent and defaults to true. The inverse-dynamics option defaults to true,
preserving existing per-stage settings.

Standalone ``TrajOptSolverCfg.create`` and ``TrajectoryTimeOptCfg`` expose the same
option. Timeopt results return ``torque=None`` when disabled. Such plans do not
provide torque feasibility guarantees and do not require effort limits or inertials
for time optimization.

The native equivalents are ``MotionPlanningConfig::enable_inverse_dynamics``,
``TrajectoryOptimizationConfig::enable_inverse_dynamics``, and
``TrajectoryTimeOptConfig::enable_inverse_dynamics``. Setting the planner option
false overrides every stage's effort-check flag. Standalone native timeopt returns
a null torque pointer and does not load the rollout/dynamics manifest when disabled.
Both Python and native execution retain CUDA graph support.

Relative tool transforms along a path
------------------------------------

Python rollout configs accept ``tool_relative_transform_cfg`` with a fixed
``reference_tool_frame`` and per-tool ``tool_relative_transform_criteria``.
The reference relation must be disabled. Unlisted tools are disabled by default.
The target is supplied through ``plan_pose(tool_relative_transform_target=...)``;
it uses ``inverse(T_planning_reference) * T_planning_tool`` and is independent
of an external world frame. Every solver rollout must contain an enabled
relative-transform term when a target is supplied; missing terms raise an error.

``ToolRelativeTransformCriteria.rigid(position_tolerance=..., orientation_tolerance=...)``
accepts meters and radians. The lower-level ``tolerance`` field uses projected
position and quaternion-vector residual units; for a full unscaled rotation,
its rotational deadband is ``2 * sin(orientation_tolerance / 2)``.

``enforce_path_tolerance=True`` on the relative cost config requires each active
relation to stay inside its configured deadband at every valid sample. Set this
on the metrics convergence term for native, interpolated, and time-optimized
trajectory acceptance. Configure the same relation in optimization costs and
metrics constraints, and in graph-planner constraints when using RRT fallback.
The flag defaults to false, preserving existing soft-cost behavior. Disabled
relations and dense padding do not affect this path-validity check.

``MotionPlanner`` automatically routes strict relative criteria to RRT before
graph seeding. PRM fallback with strict relative criteria is rejected. RRT
currently accepts one shared relative target group; distinct per-problem
relative targets are not supported by its constraint interface. Numerical target
updates preserve the installed RRT buffers. Later graph queries without a
relative target, or with all relative criteria disabled, clear the automatically
installed relative constraint. To switch to an unconstrained task without
changing captured layouts, retain the target and update its criteria with
``ToolRelativeTransformCriteria.disabled()``. Changing target presence to or from
``None`` changes the goal-buffer layout and requires the existing explicit CUDA
graph reset support and another warmup.

These checks apply to discrete samples; they do not certify continuous-time
closure. Relative-transform targets do not define an object's world orientation,
collision geometry, payload sharing, or grasp forces. External world-frame goals
and directions must be transformed into the model's planning frame by the caller.
The C++ runtime and robot exporter do not currently expose these Python relative
task constraints; an ordinary native artifact does not provide this capability.

Orientation holding during transport
------------------------------------

``ToolPoseCriteria.hold_orientation(orientation_tolerance=..., position_tolerance=0.005,
free_rotation_axis=None, device_cfg=...)`` tracks the full terminal pose while
holding its orientation throughout the path. Translation along the path is free.
Tolerances use meters and radians, including conversion to the kernel's angular
residual. Both path and terminal tolerance checks are enabled. To preserve the
initial attitude, the goal orientation must match the initial orientation.

With a nonzero ``free_rotation_axis``, only rotation about that direction is free
along the path. The axis is expressed in the model's planning frame; the factory
uses ``PoseErrorFrame.WORLD`` in the existing API, which does not imply an external
world-to-base transform. Non-unit directions are normalized. The final sample
still tracks the complete goal orientation, including rotation about the free
axis. A zero axis or invalid tolerance raises an error.

For upright transport, let ``a`` be the carried object's axis expressed in the
reference tool frame and ``d`` the desired direction in the planning frame. The
supplied goal rotation must satisfy ``R_goal @ a = d``. Passing ``d`` as
``free_rotation_axis`` then constrains tilt while allowing axial turning; it does
not assume that the tool's own z axis is the object's upright axis. The projected
quaternion residual has norm ``2 * sin(tilt / 2)`` for this task, including large
axial turns. Inversion is rejected for angular tolerances below pi.

The caller transforms an external world direction into the planning frame before
constructing the criteria. These are rotation-only conversions; translations do
not affect directions. A static direction is valid only while that reference
relationship remains fixed. Neither this factory nor the planner estimates
gravity or the object's upright direction from two arbitrary grasp poses.

Place the reference tool's criterion in IK and TrajOpt optimization pose configs
and in the metrics pose convergence config. Combine it with the fixed relative
tool constraint to control the complete two-tool assembly. Other configured tools
retain their own endpoint requirements. Updating pose criteria through
``planner.update_tool_pose_criteria()`` preserves the device buffers.

Before RRT seeding, the planner automatically installs the enforced pose path
fields. Terminal position goals are not applied to intermediate RRT states;
unenforced tools remain free during search. Automatically installed pose path
constraints are cleared when later queries have no enforced pose path criteria.
PRM fallback with an enforced pose path is rejected. These composed transport
policies are currently Python capabilities; C++ runtime task-policy parity has not
been established.

Carried-object collision geometry
--------------------------------

``planner.attachment_manager`` maintains one attached assembly on one named robot
link. The link may be a fixed child of either tool and need not itself be a tool
frame. Its collision sphere capacity and self-collision exceptions are part of
the robot configuration. Exceptions apply to the actual grasp contact links;
other links remain subject to self-collision checking.

``attach_from_scene()`` reads the selected objects' current GPU poses, including
prior ``update_obstacle_pose()`` calls. It fits geometry in the first object's
local frame and transforms it into the named attachment link at the supplied
grasp joint state. An explicit ``world_objects_pose_offset`` overrides that
first object's planning-frame pose. Other selected objects retain their relative
offsets. Across environments, geometry and relative assembly transforms must
match; the assembly's planning-frame pose may differ.

``update(sphere_tensor, joint_states, link_name, world_objects_pose_offset=None)``
accepts float32 spheres ``[N,4]`` in the named link's local frame. It therefore
supports grasp-relative geometry without an estimated object 6D pose. With an
offset, sphere centers are in a common frame F and the offset is the transform
from F to the planning frame. Offset batches may contain one broadcast pose or
one pose per environment. Quaternions use ``wxyz``. Nonfinite inputs, nonpositive
radii, incompatible batches, and capacity overflow are rejected.

Attachment writes preserve model storage shared by IK, RRT, and TrajOpt, including
captured CUDA graphs. Selected scene objects are disabled while attached.
Replacing a scene assembly or changing its environment count requires detaching
it first. ``detach()`` restores reference spheres and re-enables those objects;
it does not compute their release pose. Scene pose updates and attachment changes
must be serialized against solves. Graph-planner seeds must be reset after scene
or attachment changes.

``SceneCollision.get_obstacle_pose(name, env_idx=0)`` returns an independent copy
of the current planning-frame pose. Spheres use the exact zero-length capsule
backend and share ``capsule`` collision cache capacity, including scene loading,
batch loading, reloading, and dynamic additions.

Geometry attachment leaves masses, centers of mass, and inertias unchanged.
Explicit inertial updates replace link properties and require combined unloaded
link and payload properties. Neither attachment nor rigid relative-pose tracking
computes dual-arm load sharing, contact wrench feasibility, or grasp internal
forces. The C++ sphere attachment contract likewise uses object-local geometry
and an explicit object-to-link transform; native transport task constraints still
require separate implementation and validation.

Strict pose-task input checks
----------------------------

``ToolRelativeTransformTarget.goal_from_reference_pose(reference_pose)`` derives
full tool goals from a reference tool pose already expressed in the planning
frame. The reference pose has shape ``[B,3/4]``. A single target group broadcasts
over B; otherwise the group count must match B. The result is a
``GoalToolPose`` with shape ``[B,1,L,1,3/4]`` in target tool order. Relative offsets
rotate with the reference pose. The reference slot must be identity. Inputs are
not modified, and output quaternions are normalized. Slots for additional tools
outside the carried assembly are also derived; their independently specified
goals remain the caller's responsibility. This helper does not estimate grasp
transforms or perform external frame lookup.

``MotionPlanner.plan_pose()`` preflights tasks with enabled strict relative or
pose path criteria before IK. This check supports one measured joint state, one
endpoint, and one relative target group. Named joints are reordered for FK.
Duplicate names, incompatible layouts, non-float32/device-mismatched inputs,
nonfinite values, zero or unnormalized goal quaternions, nonidentity relative
reference slots, and disabled acceptance costs raise errors. A nominal goal that conflicts with the
fixed relative transform raises an error before optimization. A start state that
violates the relative relationship or goal-based path pose policy returns
``None`` and emits a warning identifying that boundary violation. Planning and
graph-attempt telemetry is cleared for the rejected request.

Boundary checks use separate reusable cost buffers and the same kernels and
criteria as trajectory validation. Live criterion updates are copied into those
buffers without changing captured solver layouts. Preflight does not infer a
new relation from a failed request. Soft relative tasks and ordinary pose tasks
retain their previous behavior. This check does not establish endpoint
reachability or path existence. The application still supplies the correct
upright direction and a goal orientation consistent with the object's local
upright axis. Batch planning, standalone IK, and C++ do not expose this new
single-problem planner preflight.

Physical pose-task result metrics
--------------------------------

``TrajOptSolverResult.pose_task_metrics`` contains a ``PoseTaskMetrics`` summary
when strict relative-transform or pose path criteria are active. Ordinary tasks
leave this field as ``None``. The type is available from ``curobo.types``.
Values come from FK already computed during final dense trajectory validation,
after optional timeopt and before seed selection. This applies to both the
timeopt and fixed-timing output paths. No additional IK or FK solve is performed.

All error tensors have shape ``[batch, returned_seeds, tools]`` in
``tool_frames`` order. Positions are meters and rotation angles are radians.
These raw errors retain nonzero values inside optimization deadbands and are
independent of cost weights and axis scales. The original ``position_error`` and
``rotation_error`` result fields retain their existing convergence semantics.

.. list-table:: PoseTaskMetrics fields
   :header-rows: 1
   :widths: 34 66

   * - Field
     - Meaning
   * - ``tool_frames``
     - Names aligned with the last error-tensor dimension.
   * - ``relative_tool_frames`` / ``reference_tool_frame``
     - Enabled followers and their moving reference tool; no robot-specific names.
   * - ``valid_steps``
     - Valid sample counts, including the exact endpoint, shaped ``[batch,seeds]``.
   * - ``max_relative_position_error``
     - Maximum full reference-relative translation error; None without an active relation.
   * - ``max_relative_rotation_error``
     - Maximum shortest full relative rotation angle; None without an active relation.
   * - ``terminal_position_error`` / ``terminal_rotation_error``
     - Full physical error at each lane's valid endpoint; None without a single-goalset target.
   * - ``max_path_rotation_error``
     - Maximum full attitude error or directed-axis tilt, according to the mode below.
   * - ``path_rotation_modes``
     - One of disabled, hold, upright, or unsupported for every configured tool.

The reference and disabled relative/path slots are zero. Full relative errors
also report unconstrained components for projected relative policies; they are
diagnostics and do not redefine feasibility. ``hold`` reports full attitude
angle. ``upright`` reports directed-axis tilt while allowing axial turning,
including large turns and inversion. Supported rotation metrics require unit
axis scales and an identity or symmetric orthogonal rank-two rotation projector.
The projector's error frame is honored. Repeated constant target rotations are
recognized even when the solver expands them over its reference horizon.

Scaled/general rotation metrics and changing target rotations have no unique
hold/upright interpretation here: the mode is ``unsupported`` and its path value
is NaN. Multi-goalset/no-pose targets omit endpoint fields; their path value is
unavailable. Invalid data within the valid horizon or an invalid sample count
reports infinity for applicable diagnostics. Padding is excluded even if it
contains nonfinite values.

Summaries follow the same returned seed indices as the executable trajectories.
They own their tensor storage, support result cloning and first-success batch or
seed merging, and remain unchanged by later planner requests or criterion updates.
Merging metrics requires matching frame ordering, policy modes, and field
availability. None/failed planning results still follow the ordinary result
contract; metric presence does not authorize consuming an unsuccessful trajectory.
These summaries cover sampled states and do not certify continuous-time closure.
C++ result structs and robot artifacts do not provide this Python task summary
or the corresponding transport constraints.

CoM support combined with rigid transport
-----------------------------------------

The Python carry demo composes the existing ``com_support_cfg`` with strict
relative-transform and hold/upright policies. IK and TrajOpt use smooth boundary
and centering costs. Shared metrics use a binary support constraint. The RRT
constraint rollout uses a smooth boundary cost with zero centering weight:
inside-region states have exactly zero cost, and outside-region states retain
projection gradients. The same fixed region and inward margin apply throughout.

``custom/scripts/demo_bimanual_carry.py`` defaults to the separate Gento wheel
support preset. Other robots require an explicit ``--com-support`` YAML region
or ``--com off``. ``--com on`` (default) enables CoM costs and feasibility
checks in all stages; ``--com off`` disables both. ``--disable-com`` remains
a compatibility alias for ``--com off``. The demo checks start CoM and rejects any
outside-region sample in the returned spline's 240 Hz resampling. It reports
minimum signed support clearance in meters and displays the CoM projection.
The region is defined in fixed planning-frame XY with gravity along planning -Z;
contact geometry and inertials must match the intended scene and payload.
This is a sampled static projection condition, without contact-force or dynamic
stability guarantees. It does not add CoM fields to ``PoseTaskMetrics`` or provide
a native export contract. The full input and scope contract is in
:doc:`bimanual_carry_contract`.

Symmetric two-tool relative constraints
---------------------------------------

Set ``symmetric: true`` in every applicable ``tool_relative_transform_cfg`` to
sum forward and inverse relative-transform costs and require both deadbands.
The default is false. Exactly two tool frames and full unit-scaled rigid criteria
are supported. Disabled criteria remain supported. The policy is fixed at
construction; goals and compatible criteria can still update in-place.

``PoseTaskMetrics.relative_symmetric`` identifies symmetric result semantics.
The reported maximum relative translation error is the larger forward/inverse
physical error. Result merging rejects different policy metadata. Python IK,
trajectory metrics, boundary preflight and configured RRT rollouts reuse the
same cost implementation. Native TrajOpt export rejects this Python-only option.
