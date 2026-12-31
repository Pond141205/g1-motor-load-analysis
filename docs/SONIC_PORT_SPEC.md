# SONIC (GEAR-SONIC) deploy loop -> synchronous Python MuJoCo port: spec and test report

Scope: encoder mode `g1` (`encoder_mode_4` + `motion_joint_positions_10frame_step5` + `motion_joint_velocities_10frame_step5`
+ `motion_anchor_orientation_10frame_step5`) -> decoder (`token_state`, `his_*_10frame_step1` x5), 29-DoF G1, no hands.
Nothing here is a G1 motor specification; torques are what a PD law with the SONIC gains asks of an idealised MuJoCo motor
(load benchmark only).

Tags: **VERIFIED** = read in code/yaml (file:line) or measured here. **ASSUMED** = not provable from the files available.
`cpp:N` = `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp:N`; `pp:N` = `include/policy_parameters.hpp:N`;
`mu:N` = `include/math_utils.hpp:N`; `sl:N` = `src/state_logger.cpp:N`; `yaml:N` = `policy/release/observation_config.yaml:N`.

## 0. Two things you must know first (sandbox limits that change what could be tested)

1. **All example reference motions are Git-LFS pointer stubs.** Every `reference/example/*/joint_pos.csv`, `joint_vel.csv`,
   `body_quat.csv` ... is a 3-line, ~130-byte text file starting `version https://git-lfs.github.com/spec/v1`
   (e.g. `squat_001__A359/joint_pos.csv` = 131 bytes; `info.txt`/`metadata.txt` give only shapes/ranges, 424 frames for squat).
   The squat_001__A359 and walking_quip_360_R_002__A428 clips therefore **could not be run**. `sonic_runner.py` detects the stub and
   exits with an explicit error. Tests below use **synthetic** references (hand-made, not SONIC data, not the A359 clips).
   I did not run any walking test (no honest way to fabricate a gait reference).
2. **SONIC's `g1/meshes/*.STL` are LFS pointers too**, so `scene_29dof.xml` does not load as shipped
   (`stl_decoder: number of faces should be between 1 and 200000`). The runner copies `scene_29dof.xml` + `g1_29dof_old.xml` into the
   run output folder and points `meshdir` at `/tmp/claude-0/wbc/model/meshes` (same 36 file names, real STLs from decoupled_wbc).
   Bodies, inertials, joints, damping/armature/frictionloss, actuators and floor friction stay exactly SONIC's. Recorded in
   `manifest.robot.scene_patch`. Collision geometry for non-foot links therefore comes from the WBC STLs (assumed the same Unitree links).

Also: `scene_29dof.xml` does `<include file="g1_29dof_old.xml"/>` (NOT `g1_29dof.xml`). The `_old` file has the `ctrlrange` motors,
`damping 0.05 / armature 0.01 / frictionloss 0.2 (wrist 0.1)`, `pelvis pos z=0.793`, `imu` site at the pelvis origin.
`g1_29dof.xml` (new) has `actuatorfrcrange` only, no armature/damping defaults, imu site on the torso; it is not used by the scene.

## 1. Control loop (what runs each 20 ms tick)

| item | value | status |
|---|---|---|
| control rate | 50 Hz, `control_dt_(0.02)` cpp:2186; thread cpp:2617 | VERIFIED |
| command writer | 500 Hz (`publish_dt_(0.002)` cpp:2185) re-sends the latest `MotorCommand` (cpp:2695-2712). Not a controller. | VERIFIED |
| tick order in CONTROL state | GatherRobotStateToLogger (cpp:3885) -> UpdateHeadingState (3956) -> GatherObservations incl. encoder inference (3960) -> LogPostState (3972) -> CreatePolicyCommand (3979) -> CurrentFrameAdvancement (4069) | VERIFIED |
| robot-side PD | the DDS `motor_cmd` carries `q, dq=0, tau=0, kp, kd` (cpp:2702-2707); the PD law runs in the Unitree motor driver: `tau = kp(q*-q)+kd(0-dq)` | fields VERIFIED, law ASSUMED (not in this repo) |
| sim port | PD recomputed every physics step from current q,dq; policy every `decimation` steps; `dt` must divide 20 ms | by design |
| torque clipping in C++ | none (cpp:3154-3166). Sim clamps at MJCF `ctrlrange` (hardware motor does its own limiting) | VERIFIED |
| action filtering / clipping | none: `q_target = default + action*scale` and nothing else (cpp:3156-3158) | VERIFIED |
| gain scaling | `apply_motor_gain_scales` (cpp:3164, `motor_gain_scaling.cpp:170-181`) multiplies kp/kd only if a CLI flag set it; default none | VERIFIED |
| safety | `body_dq > 35 rad/s` (IsaacLab-order index, positive only) stops control (cpp:2865). Port counts/flags only (does not stop). | VERIFIED |
| startup | INIT: linear ramp from current pose to `default_angles` over 3 s with the policy kp/kd (cpp:2762-2794, `duration_(3.0)` cpp:2189); then WAIT_FOR_CONTROL; operator `start` -> CONTROL. Motion is loaded **paused at frame 0** (`play=false`, cpp:2308-2311), operator presses play later. | VERIFIED |
| state history fed only in CONTROL | `LogFullState` is called only from `GatherRobotStateToLogger`, which is called only at cpp:3885. INIT/WAIT ticks never enter the history. | VERIFIED |

## 2. Joint order, units, conventions

* Hardware / "MuJoCo" order = `G1JointIndex` 0..28 (robot_parameters.hpp:84-112): L hip p/r/y, L knee, L ankle p/r, R same (6-11),
  waist yaw/roll/pitch (12-14), L shoulder p/r/y, elbow, wrist r/p/y (15-21), R same (22-28). The SONIC MJCF actuator order
  equals this order (checked in code: `body_act == arange(29)`). VERIFIED.
* IsaacLab order (policy I/O, motion CSVs, history buffers) interleaves L/R and goes by depth. Derived from the tables
  (`pp:100-104`, checked mutually inverse in `sonic_checks.py`):
  `isaaclab_to_mujoco[mj] = isaac index of MuJoCo joint mj`, `mujoco_to_isaaclab[iso] = MuJoCo index of IsaacLab joint iso`.
  IsaacLab order: LHipP, RHipP, WaistYaw, LHipR, RHipR, WaistRoll, LHipY, RHipY, WaistPitch, LKnee, RKnee, LShP, RShP, LAnkP, RAnkP,
  LShR, RShR, LAnkR, RAnkR, LShY, RShY, LElbow, RElbow, LWristR, RWristR, LWristP, RWristP, LWristY, RWristY. VERIFIED (tables) / derived.
* Conversions used by C++ and by the port:
  * robot state -> policy order: `body_q[i] = hw_q[mujoco_to_isaaclab[i]] - default[mujoco_to_isaaclab[i]]`, `body_dq[i] = hw_dq[mujoco_to_isaaclab[i]]` (cpp:2862-2864). VERIFIED.
  * policy action -> hardware: `q_target[i] = default[i] + action[isaaclab_to_mujoco[i]] * scale[i]` (cpp:3156-3158). VERIFIED.
  * `last_action[i] = action[i]` = RAW policy output, IsaacLab order, **not** scaled, **not** default-relative (cpp:3157). VERIFIED.
* `default_angles`, `g1_action_scale`, `kps`, `kds` are all indexed in hardware (MuJoCo) order (used with `[i]` for hw joint `i`, cpp:3156-3161). VERIFIED.
* Quaternions: **wxyz** everywhere (IMU `quaternion()` commented `qw,qx,qy,qz` cpp:2928; math_utils wxyz; MuJoCo `qpos[3:7]` is wxyz). VERIFIED.
* Units: rad, rad/s, no scaling of any observation (no `ang_vel_scale`, `dof_vel_scale`, normalisation; values are cast double->float only, cpp:3140-3142, 2119-2121). VERIFIED.
* Base state source: **pelvis** IMU in LowState (`ls->imu_state()` cpp:2928-2929: quaternion + gyroscope). The torso IMU (`rt/secondary_imu`) is only logged/published (cpp:2932). Sim: `qpos[3:7]` and `qvel[3:6]` (free-joint angular velocity is in the body frame = gyro; IMU site is at the pelvis origin in `g1_29dof_old.xml`). Gyro frame is body frame: ASSUMED (Unitree IMU convention, not in repo). No IMU noise/bias/latency modelled.

## 3. Observation layout

### 3.1 Dimension arithmetic (all VERIFIED: yaml + registry + ONNX shapes, `sonic_checks.py`)

Registry dims: cpp:1711-1814. Offsets are cumulative over *enabled* entries in YAML order (`InitializeObservationFunctions`, cpp:1818-1906).

Encoder input (ONNX `obs_dict [1,1762]` -> `encoded_tokens [1,64]`), yaml:28-56:

| # | name | dim | offset | filled in `g1` mode |
|---|---|---|---|---|
| 1 | encoder_mode_4 | 4 | 0 | yes: `[mode_id=0, 0, 0, 0]` (cpp:1691-1697, yaml:59-60) |
| 2 | motion_joint_positions_10frame_step5 | 290 = 10x29 | 4 | yes |
| 3 | motion_joint_velocities_10frame_step5 | 290 | 294 | yes |
| 4 | motion_root_z_position_10frame_step5 | 10 | 584 | no (zeros) |
| 5 | motion_root_z_position | 1 | 594 | no |
| 6 | motion_anchor_orientation | 6 | 595 | no |
| 7 | motion_anchor_orientation_10frame_step5 | 60 = 10x6 | 601 | yes |
| 8 | motion_joint_positions_lowerbody_10frame_step5 | 120 = 10x12 | 661 | no |
| 9 | motion_joint_velocities_lowerbody_10frame_step5 | 120 | 781 | no |
| 10 | vr_3point_local_target | 9 | 901 | no |
| 11 | vr_3point_local_orn_target | 12 | 910 | no |
| 12 | smpl_joints_10frame_step1 | 720 = 10x24x3 | 922 | no |
| 13 | smpl_anchor_orientation_10frame_step1 | 60 | 1642 | no |
| 14 | motion_joint_positions_wrists_10frame_step1 | 60 = 10x6 | 1702 | no |

Total `4+290+290+10+1+6+60+120+120+9+12+720+60+60 = 1762` = ONNX input. Non-required observations are **left at 0** in the
full-width vector (cpp:2031, 2090-2114; the mode filter only skips computing them). Non-zero entries in `g1` mode: `4+290+290+60 = 644`.
Note the C++ comment at cpp:1718-1719 ("sum to 1750 ... 1751-dim") refers to a *different* config (sonic_release); this config sums to 1762.

Decoder input (`obs_dict [1,994]` -> `action [1,29]`), yaml:5-23, same offset rule:

| name | dim | offset |
|---|---|---|
| token_state | 64 | 0 |
| his_base_angular_velocity_10frame_step1 | 30 = 10x3 | 64 |
| his_body_joint_positions_10frame_step1 | 290 = 10x29 | 94 |
| his_body_joint_velocities_10frame_step1 | 290 | 384 |
| his_last_actions_10frame_step1 | 290 | 674 |
| his_gravity_dir_10frame_step1 | 30 = 10x3 | 964 |

`64+30+290+290+290+30 = 994`. (The yaml header comment "436 (64+12+116+...)" is stale: it describes 4-frame history; the entries are 10-frame.)

### 3.2 Motion-reference observations (frame-major: `[frame k][29 joints]`, k = 0 current ... 9 = +45 frames = +0.9 s)

* Source: `MotionSequence` joint_positions_/joint_velocities_/body_quaternions_, 50 Hz, **IsaacLab joint order** (docs `observation_config.md` "All joint data uses IsaacLab joint ordering"; reader code uses `isaaclab` indices on them, e.g. cpp:790, 3314; `visualize_motion.py:87` does `joint_pos[:, isaaclab_to_mujoco]`). VERIFIED.
* **Absolute joint angles (rad), not default-relative**: C++ copies them unchanged (cpp:777-781) and `visualize_motion.py:87-91` writes them straight into `qpos[7:36]`. Whether the *encoder was trained* on absolute values cannot be checked here: ASSUMED consistent. (Ablation: feeding default-relative values gave a visibly shallower squat, pelvis z min 0.740 vs 0.651 m; weak evidence.)
* Frame index: `target = current_frame + k*5` (step 5 = 0.1 s), **clamped to the last frame** (hold final pose) (positions cpp:764-770 clamp only while `play`; velocities cpp:842-847 clamp always).
* While `play == false` (paused at start / after a clip finishes): positions and anchor use the **current frame for all 10 slots** (no look-ahead, cpp:763-770, 650-657); **velocities are all zero** (cpp:854-881).
* Velocities: read from `joint_vel.csv` (file contents), IsaacLab order, rad/s. VERIFIED (reader loads it; no finite-difference in C++ for CSV clips).
* Anchor orientation (cpp:616-695, mode 0): for each k: `new_ref = apply_delta_heading (x) ref_root_quat[target_k]`; `base_to_ref = conj(base_quat) (x) new_ref`;
  `R = quat_to_matrix(base_to_ref)` (normalising); output the **first two COLUMNS of R flattened ROW-WISE**:
  `[R00, R01, R10, R11, R20, R21]` (cpp:681-687). `base_quat` is the **newest** history entry's pelvis IMU quaternion, i.e. **current** orientation for all 10 slots. `ref_root_quat` = `body_quat.csv` body index 0 (cpp:659-661; "pelvis" = ASSUMED from `metadata.txt` body index list starting with 0).
* Heading correction (cpp:559-606), delta heading = 0 in the port:
  `apply_delta_heading = heading(init_base_quat) (x) heading_inv(init_ref_root_quat)`, where `heading(q) = normalize((w,0,0,z))` (eps 1e-9; mu:300-302, "world-Z twist", docs 154-159), `heading_inv` = its conjugate (mu:311-314).
  `init_base_quat` = pelvis quaternion at the **first CONTROL tick** (`reinitialize_heading_ = true` at cpp:255, handled in UpdateHeadingState cpp:564-579);
  `init_ref_root_quat` = reference root quat at the current frame at that moment and **refreshed to frame 0 on every tick while `current_frame_ == 0`** (cpp:581-584). On clip end C++ resets (play=false, frame=0, re-init heading) (cpp:3415-3425); the port does not loop.
* Quaternion product is the Hamilton product in an optimised form (mu:174-191); ported literally, equals Hamilton to 4e-16 (`sonic_checks.py`).

### 3.3 History observations (from `StateLogger`)

* Per tick (before inference) one `Entry` is pushed: `base_quat` (4), `base_ang_vel` (3, gyro), `body_q` (29, **IsaacLab order, minus default_angles** = default-relative, cpp:2862), `body_dq` (29, IsaacLab order, cpp:2864), `last_action` (29, raw action of the **previous** tick, zero at start: `last_action{0.0}` cpp:2194, filled cpp:3157, read cpp:2965). So the newest history frame contains the *current* state but the *previous* action. VERIFIED.
* **Frame order is OLDEST FIRST, NEWEST LAST.** Every `GatherHis*` defaults `newest_first=false` (cpp:1454,1502,1547,1592,1613) and the registry never overrides it; `GetLatest(..., newest_first=false)` reverses the newest-first list (sl:231-232, 262-263). `step_size=1` -> consecutive ticks (stride 1 when `sample_dt/dt` is an integer, sl:212-234). VERIFIED.
* Per-frame layout inside the 290-blocks: `[frame][joint]` with 29 joints per frame (cpp:1480-1482). 30-blocks: `[frame][xyz]`.
* `his_gravity_dir` frame = `quat_rotate(conj(base_quat), (0,0,-1))` (cpp:1626-1627; formula mu:132-150 is NOT renormalised). Upright => `(0,0,-1)`. Checked numerically vs `R_y` rotations.
* **Start-up padding quirk (VERIFIED by code + arithmetic, behaviourally important):** the ring starts empty at the first CONTROL tick. Missing frames are filled with `makeZeroEntry_()` (sl:473-499): everything 0 **including `base_quat = (0,0,0,0)`**, placed at the OLD end. Because `quat_rotate` is not normalised, the padded gravity vector is `(0,0,+1)` (not `(0,0,-1)`, not 0): `scale_a = 2*0*0-1 = -1`, `v=(0,0,-1)` -> `(0,0,+1)`. So at tick 1 the history is 9 frames of {gravity (0,0,+1), zero angular velocity, zero joint offset, zero velocity, zero action} followed by one real frame; each tick one more real frame appears; padding is gone after 10 ticks (0.2 s). Whether training saw the same thing: UNKNOWN. Port default `--history-init cpp` reproduces it; `--history-init repeat` (pad with the oldest real entry) is an experiment, not the C++ behaviour.
* Real hardware: first CONTROL tick of a robot standing slack on the gantry (docs `teleoperation.md:55`).

### 3.4 token_state

Encoder output `encoded_tokens [1,64]` copied unchanged (double) to decoder offset 0 (cpp:1673-1688); no normalisation, no smoothing. When no local encoder is loaded, tokens can come from ZMQ/ROS2 (`token_state_data_`, cpp:1650-1652) - not the path here. Encoder is re-run **every tick** from that tick's motion window. Measured: the real encoder's outputs are exactly multiples of 1/16 (values -0.4375 .. 0.3125 seen) i.e. quantised inside the ONNX graph, not by the C++. VERIFIED (measured).
Encoder mode id: `initial_encoder_mode_ = 0` when an encoder is loaded (cpp:2402) = yaml mode `g1` (mode_id 0, yaml:58-63); the C++ may fall back to other modes if gathering fails (cpp:2036-2142) - port has no fallback.

## 4. Action -> joint target, PD gains, defaults (all VERIFIED: pp:40-240)

`omega = 2*pi*10 Hz`, `zeta = 2`. `stiffness = armature*omega^2`, `damping = 2*zeta*armature*omega` (pp:46-59).
armature: 5020 = 0.003609725, 7520_14 = 0.01017752, 7520_22 = 0.025101925, 4010 = 0.00425 (pp:40-43).
`action_scale = 0.25*effort/stiffness` with effort 5020=25, 7520_14=88, 7520_22=139, 4010=5 (pp:62-65, 109-139) - **uses the un-doubled stiffness even where kp is doubled** (ankles, waist roll/pitch).
These effort numbers are *training-side assumptions that fix the action scale*; they are not asserted here as hardware limits.

| joint (hw order) | kp | kd | action_scale [rad/unit] | default [rad] |
|---|---|---|---|---|
| L/R hip pitch | 99.098 | 6.309 | 0.3507 | -0.312 |
| L/R hip roll | 99.098 | 6.309 | 0.3507 | 0 |
| L/R hip yaw | 40.179 | 2.558 | 0.5476 | 0 |
| L/R knee | 99.098 | 6.309 | 0.3507 | 0.669 |
| L/R ankle pitch | 28.501 | 1.814 | 0.4386 | -0.363 |
| L/R ankle roll | 28.501 | 1.814 | 0.4386 | 0 |
| waist yaw | 40.179 | 2.558 | 0.5476 | 0 |
| waist roll / pitch | 28.501 | 1.814 | 0.4386 | 0 |
| shoulder p/r/y, elbow, wrist roll (each side) | 14.251 | 0.907 | 0.4386 | L: 0.2, 0.2, 0, 0.6, 0; R: 0.2, -0.2, 0, 0.6, 0 |
| wrist pitch / yaw (each side) | 16.778 | 1.068 | 0.0745 | 0 |

(float32 in C++; the port rounds kp/kd/q_target through float32.) Full per-joint table: `test_results/checks.json` -> `gains_mj_order`.
Effort-limit mismatch worth knowing for the benchmark: MJCF `ctrlrange` (used for the sim clamp) is hip pitch 88, hip roll 88, hip yaw 88, knee 139, ankle 50, waist yaw 88, waist roll/pitch 50, arms 25, wrist p/y 5;
the action-scale effort assumption is hip pitch **139**, hip roll **139**, ankle **25**, waist roll/pitch **25**. `--effort policy` swaps the clamp to the latter. In all tests below no step in the playback phase reached either clamp, so the choice made no difference there.

## 5. Port decisions that are NOT in the C++ (all flagged)

* No hands, no Dex3, no upper-body override, no planner, no VR/SMPL modes, no operator keys, no heading delta, no mode fallback.
* Start-up: the sim starts exactly at `default_angles`, pelvis lowered until the foot spheres touch (z = 0.759 m), `--init-hold` s of PD at default (default **0**), then `--pause` s (default 1.0) of policy running with `play=false`, then playback. Reason: see 6.3 (a 1 s unsupported hold sags the robot and then the faithful zero-padded start falls). Real hardware stands slack on a gantry.
* Reference end: no rewind; last frame is held (look-ahead clamps as in C++) for `--tail` s (default 1.0) then the run stops.
* Fall = pelvis z < 0.35 m or pelvis up-axis z < 0.5 (`--fall-z`).
* Seeds: `--seed N>0` adds Gaussian noise (std `--init-noise`, 0.01 rad) to initial joint angles; physics is otherwise deterministic.
* No sensor noise, latency, DDS jitter, motor temperature/CRC, `body_dq>35` stop (flagged only).
* Sim physics differs from training (IsaacLab per-motor armature vs MJCF `armature 0.01`, `damping 0.05`, `frictionloss 0.2`) - unknown effect.
* `windows.json`: `t0` = playback start; `settle` window = init hold + paused policy; one command (zero), one "mode" (`sonic_g1_tracking`); the velocity-plateau "steady/transition" split of `g1_window_analysis.py` is meaningless for a reference-tracking run (it simply reports one window).

### MJCF vs decoupled-WBC scene (`/tmp/claude-0/wbc/model/scene_43dof.xml`), compiled and compared per joint/body
Identical for all 29 body joints: ranges, axes, body pos/quat, damping 0.05, armature 0.01, frictionloss, `actuatorfrcrange`, motor `ctrlrange`, actuator order, default timestep 0.002, integrator Euler (0).
Different: (1) WBC has 14 extra hand joints/actuators (nq 50 vs 36); (2) `*_wrist_yaw_link` mass 0.2546 kg (SONIC) vs 0.4574 kg (WBC, hand mounted); total 35.11 vs 36.17 kg; (3) default geom/floor friction 0.5 (SONIC scene) vs 1.0 (WBC); (4) SONIC STLs are LFS stubs (see 0).

## 6. Test results (MuJoCo 4.0.1, onnxruntime CPU fp32; raw: `test_results/`)

### 6.1 (a) Dimension / table checks - PASS (`sonic_checks.py` -> `test_results/checks.json`)
* Built 1762-vector and 994-vector; both ONNX sessions accept them; shapes `[1,64]`, `[1,29]`, outputs finite.
* Permutation tables are mutually inverse; the upper/lower-body tables in pp:76-97 are consistent with them.
* C++-literal `quat_mul` vs Hamilton: max abs diff 4.4e-16. Gravity for a pelvis rotated +30 deg about y = `(0.5, 0, -0.866)`, equals `R_y(-30deg)(0,0,-1)`.
* Zero-pad gravity = `(0,0,+1)` (see 3.3).

### 6.2 (b) Static standing sanity of the real models (fake perfectly still upright robot at the default pose, standing reference)
First tick, target-minus-default max: **0.48 rad with C++ zero padding** (|action|max 1.10) vs **0.14 rad with repeat padding** (|action|max 0.31). After many ticks of this *inconsistent* static feed the loop is not meaningful (|action| up to 1.8); the closed-loop sim below is the real check. Stand reference: the decoder does stay within ~0.14-0.25 rad of default in the consistent case, not at zero (it provides gravity-support offsets).

### 6.3 (c) MuJoCo runs (headless, synchronous PD every physics step)
Used **dt = 0.005 (decimation 4) and dt = 0.002 (decimation 10)**; both divide 20 ms. References: **synthetic** only (0).
`synthetic:stand` = default pose 10 s. `synthetic:squat` / `squat_deep` = knee 0.669 -> 1.22 / 1.55 rad with feet flat and hip/knee ratio of the default stance (1 s hold, 2 s down, 1 s hold, 2 s up, 1 s hold, identity root orientation, central-difference joint velocities). Tracking error = measured absolute joint angle minus reference at the played frame, over the playback phase only. Pause 1.0 s, init-hold 0, tail 1.0 s.

| run | dt | fell | duration (sim s) | pelvis z min / end (m) | joint pos RMS all / lower-12 (rad) | max abs err (rad) | anchor-orientation err mean/max (deg) | recorder |
|---|---|---|---|---|---|---|---|---|
| stand | 5 ms | no | 9.0 | 0.765 / 0.765 | 0.052 / 0.046 | 0.142 | 1.1 / 1.5 | 1800 recs, 0 dropped |
| stand | 2 ms | no | 9.0 | 0.765 / 0.765 | 0.052 / 0.047 | 0.142 | 1.1 / 1.5 | 4500 recs, 0 dropped |
| squat | 5 ms | no | 9.0 | 0.694 / 0.765 | 0.059 / 0.053 | 0.174 | 1.4 / 2.6 | 1796 recs, 0 dropped |
| squat | 2 ms | no | 9.0 | 0.694 / 0.765 | 0.059 / 0.054 | 0.168 | 1.4 / 2.6 | 4490 recs, 0 dropped |
| squat_deep | 5 ms | no | 9.0 | 0.651 / 0.765 | 0.070 / 0.070 | 0.238 | 1.5 / 2.7 | 1796 recs, 0 dropped |
| squat_deep | 2 ms | no | 9.0 | 0.651 / 0.765 | 0.070 / 0.070 | 0.238 | 1.5 / 2.7 | 4490 recs, 0 dropped |
| squat_deep seeds 1,2,3 | 5 ms | no | 9.0 | 0.651 / 0.765 | 0.070-0.071 | 0.239-0.244 | / 2.6-2.7 | 1796 recs, 0 dropped |
| squat_deep, `--effort policy` | 5 ms | no | 9.0 | 0.651 / 0.765 | 0.070 | 0.238 | / 2.7 | 0 dropped |

Recorder quality: `quality.json` state CLOSED, produced == persisted, `dropped = {}`, no missing sequence ranges in every run (counts = sim seconds / dt exactly, e.g. 9.0 s / 5 ms = 1800). `g1_window_analysis.py` reads the runs (needs `--project`); example output in `test_results/squatdeep_dt5000us_window_table.csv`.
dt 5 ms vs 2 ms gives the same tracking numbers to 3 digits; wall time 5 s vs 8 s per 9 s sim.
Caveat on interpretation: the error is dominated by wrists/knees steady offsets (stand: left wrist pitch 0.136, left knee 0.102 rad RMS): the policy's *targets* differ from the reference to carry load with kp 14-99 N m/rad. It tracks the squat (pelvis lowers 7 / 11 cm, knees follow), i.e. the encoder->decoder chain is wired correctly, but synthetic squats are not SONIC training motions, so these numbers do not predict the real A359 clips.
Load numbers (requested PD torque, playback only, NOT a motor spec): stand peak knee 10.0 Nm; squat_deep peak right knee 27.7 / left knee 26.5 Nm; no clamp step in playback.

**Failures and what they were (not hidden):**
1. *Zero-padded history + 1 s unsupported PD hold at default (`--init-hold 1.0`, `--history-init cpp`): fell at 1.62 s sim (0.62 s after control start).* Cause chain, measured: with SONIC's low gains a free-standing robot sags during the hold (pelvis 0.759 -> 0.70 m, joint error 0.41 rad after 1 s), then the C++-faithful zero-padded history (3.3) feeds a wrong gravity direction for the first 10 ticks. Same hold with `repeat` padding: stands (pelvis min 0.764). Init-hold 0 / 0.2 / 0.6 s with C++ padding: all stand (RMS 0.052 / 0.052 / 0.058 rad). So the faithful start is marginal in sim from a sagged pose; from the exact default pose it works.
2. *Start-up transient is not representative load:* with C++ padding the first second (paused policy) has peak requested knee torque 63.9 Nm and hip roll 38.8 Nm vs 24.6 / 12.4 Nm with repeat padding and ~10 Nm in the stand playback. `g1_window_analysis.py` excludes this as the `spawn_settle` window; do not quote whole-run peaks.
3. *Ablations (squat_deep, dt 5 ms):* feeding the reference in MuJoCo order instead of IsaacLab order -> fell at 3.34 s (pelvis 0.36 m, RMS 0.35 rad): the ordering in 2 is load-bearing. Default-relative reference instead of absolute -> did not fall but the squat is much shallower (z min 0.740). Supports, does not prove, the absolute-angle reading.

## 7. What could NOT be verified in this sandbox
* The **planner** (774 MB ONNX not present): locomotion modes, velocity-command -> reference, the 8-frame blend (cpp:3244-3300), idle re-adaptation (cpp:3380-3400). `PlannerReference` is an interface stub only.
* **Real example motions** (LFS stubs): no run of squat_001__A359 / walking_quip_360_R_002__A428 / etc.; absolute-vs-relative joint_pos and "body 0 = pelvis" are inferred, not read from data. No gait/locomotion test at all.
* **TensorRT vs ONNX Runtime**: C++ runs TensorRT engines (CUDA graph) built from these ONNX files, fp32 unless a flag says fp16 (constructor defaults `policy_fp16=false`, yaml `use_fp16: false`; I did not audit the CLI). Numerical differences untested.
* **Real-time behaviour**: control-loop jitter, observation latency (LowState age, cpp:4083), DDS, 500 Hz command resend, motor-driver PD implementation and internal limits, IMU frame/noise/bias, torso IMU.
* **Hands (Dex3)** out of scope; the 29-DoF model has none (WBC model has different wrist masses).
* **Training-side distribution**: whether zero-padded gravity (0,0,+1) was seen in training; IsaacLab-vs-MuJoCo contact/armature differences; training default for `motion_*` being absolute.
* SONIC meshes (LFS) replaced by WBC STLs for collision geometry.
* Start-up on a real gantry (partial support) vs free-standing sim.

## 8. Files
`sonic_runner.py` (runner; `--reference <dir|synthetic:stand|synthetic:squat|synthetic:squat_deep> --dt --seed --viewer --out --name --seconds`, plus `--init-hold --pause --tail --history-init --effort --mesh-fallback --fall-z`),
`sonic_checks.py`, `SONIC_PORT_SPEC.md`, `test_results/*`.
Note: `--out` must be on a filesystem that supports directory fsync; `/mnt/user-data/outputs` (FUSE) raised `OSError 95` inside `ExperimentRecorder`, so runs were written under the scratchpad.
Planner hook: subclass `ReferenceSource` (`joint_pos(f)`, `joint_vel(f)`, `root_quat(f)`, `n_frames`, `on_tick(tick, state, command)`); `main()` already calls `ref.on_tick(...)` before each observation and passes `cmd0` (velocity command placeholder) to the adapter.
