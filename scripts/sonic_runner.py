"""Synchronous MuJoCo runner for NVIDIA GEAR-SONIC (encoder 'g1' mode -> decoder) on Unitree G1 29-DoF.

Port of the 50 Hz Control() loop in
  gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp
(see SONIC_PORT_SPEC.md next to this file for every layout/order decision and its VERIFIED/ASSUMED tag;
 C++ line numbers are quoted in comments as  [cpp:LINE]).

Structure copied from g1_wbc_runner2.py: PD torque recomputed EVERY physics step, policy every
`decimation` steps (20 ms), ExperimentRecorder + MuJoCoTrialAdapter used unchanged, windows.json written
so g1_window_analysis.py can read the run.

Reference source is pluggable (class ReferenceSource). Implemented: CsvMotionReference (the SONIC
reference/<motion>/ CSV folders), SyntheticReference (clearly-labelled test motions), and a
PlannerReference STUB (interface only; the 774 MB planner model is not available here).

Nothing written by this script is a G1 motor specification. Torques are what a PD law with the SONIC gains
asks of an idealised MuJoCo motor clamped at the MJCF ctrlrange; they are a LOAD BENCHMARK only.
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------------------
# 1. Tables copied from policy_parameters.hpp (all quoted by line)           [policy_parameters.hpp]
# --------------------------------------------------------------------------------------------------
JOINTS_MJ = [  # hardware / "MuJoCo" order == G1JointIndex 0..28 [robot_parameters.hpp:84-112]
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint',
    'left_ankle_pitch_joint', 'left_ankle_roll_joint',
    'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint',
    'right_ankle_pitch_joint', 'right_ankle_roll_joint',
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
    'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint',
    'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']

# [policy_parameters.hpp:100-101]  isaaclab_to_mujoco[mj] = IsaacLab index of MuJoCo joint `mj`
ISAACLAB_TO_MUJOCO = np.array([0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8,
                               11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28])
# [policy_parameters.hpp:103-104]  mujoco_to_isaaclab[iso] = MuJoCo index of IsaacLab joint `iso`
MUJOCO_TO_ISAACLAB = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
                               16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])

ARM_5020, ARM_7520_14, ARM_7520_22, ARM_4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425   # :40-43
NAT_FREQ = 10 * 2.0 * 3.1415926535                                                               # :46
ZETA = 2
EFF = {'5020': 25.0, '7520_14': 88.0, '7520_22': 139.0, '4010': 5.0}                              # :62-65
ARM = {'5020': ARM_5020, '7520_14': ARM_7520_14, '7520_22': ARM_7520_22, '4010': ARM_4010}
# motor type per hardware joint (from the comments of g1_action_scale / kps), kp multiplier (ankles, waist roll/pitch x2)
_T = ['7520_22', '7520_22', '7520_14', '7520_22', '5020', '5020'] * 2 + ['7520_14', '5020', '5020'] + \
     ['5020'] * 5 + ['4010'] * 2 + ['5020'] * 5 + ['4010'] * 2
_KMUL = [1, 1, 1, 1, 2, 2] * 2 + [1, 2, 2] + [1] * 14
STIFF = np.array([ARM[t] * NAT_FREQ ** 2 for t in _T])
DAMP = np.array([2.0 * ZETA * ARM[t] * NAT_FREQ for t in _T])
KP = (STIFF * np.array(_KMUL)).astype(np.float32).astype(np.float64)      # kps  [policy_parameters.hpp:143-173] (float32 array in C++)
KD = (DAMP * np.array(_KMUL)).astype(np.float64)                         # kds  [policy_parameters.hpp:177-207]
KD = KD.astype(np.float32).astype(np.float64)
ACTION_SCALE = np.array([0.25 * EFF[t] / (ARM[t] * NAT_FREQ ** 2) for t in _T])   # [policy_parameters.hpp:109-139] NOTE uses un-doubled stiffness
POLICY_EFFORT = np.array([EFF[t] for t in _T])   # effort limit that went into ACTION_SCALE (training-side assumption)
DEFAULT = np.array([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,   # [policy_parameters.hpp:210-240]
                    0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0])
CONTROL_DT = 0.02                    # control_dt_(0.02)            [cpp:2186]
INIT_DURATION = 3.0                  # duration_(3.0) INIT ramp     [cpp:2189]
DQ_SAFETY = 35.0                     # body_dq > 35 stops control   [cpp:2865]
HIST_LEN = 10

# Observation registry dims actually used (name -> dim) [cpp:1711-1814]
REGISTRY = {
    'token_state': 64, 'encoder_mode_4': 4,
    'motion_joint_positions_10frame_step5': 290, 'motion_joint_velocities_10frame_step5': 290,
    'motion_root_z_position_10frame_step5': 10, 'motion_root_z_position': 1,
    'motion_anchor_orientation': 6, 'motion_anchor_orientation_10frame_step5': 60,
    'motion_joint_positions_lowerbody_10frame_step5': 120, 'motion_joint_velocities_lowerbody_10frame_step5': 120,
    'vr_3point_local_target': 9, 'vr_3point_local_orn_target': 12,
    'smpl_joints_10frame_step1': 720, 'smpl_anchor_orientation_10frame_step1': 60,
    'motion_joint_positions_wrists_10frame_step1': 60,
    'his_base_angular_velocity_10frame_step1': 30, 'his_body_joint_positions_10frame_step1': 290,
    'his_body_joint_velocities_10frame_step1': 290, 'his_last_actions_10frame_step1': 290,
    'his_gravity_dir_10frame_step1': 30,
}
G1_MODE_REQUIRED = ['encoder_mode_4', 'motion_joint_positions_10frame_step5',
                    'motion_joint_velocities_10frame_step5', 'motion_anchor_orientation_10frame_step5']  # yaml:59-63


def load_obs_layout(yaml_path):
    """Build encoder/decoder offset tables from observation_config.yaml exactly like
    InitializeObservationFunctions() [cpp:1818-1906]: enabled entries in YAML order, offsets cumulative."""
    import yaml
    cfg = yaml.safe_load(open(yaml_path))
    dec, off = [], 0
    for o in cfg['observations']:
        if o.get('enabled'):
            dec.append((o['name'], off, REGISTRY[o['name']]))
            off += REGISTRY[o['name']]
    dec_total = off
    enc, off = [], 0
    for o in cfg['encoder']['encoder_observations']:
        if o.get('enabled'):
            enc.append((o['name'], off, REGISTRY[o['name']]))
            off += REGISTRY[o['name']]
    modes = {m['name']: m for m in cfg['encoder']['encoder_modes']}
    return {'decoder': dec, 'decoder_total': dec_total, 'encoder': enc, 'encoder_total': off,
            'token_dim': cfg['encoder']['dimension'], 'modes': modes}


# --------------------------------------------------------------------------------------------------
# 2. Quaternion math, literal ports of math_utils.hpp (wxyz)                      [math_utils.hpp]
# --------------------------------------------------------------------------------------------------
def quat_mul(a, b):                 # quat_mul_d [math_utils.hpp:174-191] (the "optimised" form, ported literally)
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)
    return np.array([w, x, y, z])


def quat_conj(q):                    # [math_utils.hpp:334-336]
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_rotate(q, v):               # quat_rotate_d [math_utils.hpp:132-150]; NOT normalised (matters for the zero pad entry)
    w = q[0]
    qv = np.asarray(q[1:4])
    v = np.asarray(v, dtype=np.float64)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(qv, v) * w * 2.0
    c = qv * np.dot(qv, v) * 2.0
    return a + b + c


def quat_unit(q, eps=1e-12):         # [math_utils.hpp:255-259]
    n = max(np.sqrt(np.dot(q, q)), eps)
    return np.asarray(q) / n


def heading_quat(q):                 # calc_heading_quat_d [math_utils.hpp:300-302]  (world-Z twist, eps 1e-9)
    return quat_unit(np.array([q[0], 0.0, 0.0, q[3]]), 1e-9)


def heading_quat_inv(q):             # [math_utils.hpp:311-314]
    h = heading_quat(q)
    return np.array([h[0], 0.0, 0.0, -h[3]])


def quat_to_matrix(q):               # quat_to_rotation_matrix_d [math_utils.hpp:406-]; normalises first
    w, x, y, z = np.asarray(q) / np.sqrt(np.dot(q, q))
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def anchor_6d(base_quat, ref_quat_aligned):
    """[cpp:678-687] 6-D = first two COLUMNS of R(conj(base) * ref) flattened ROW-WISE:
    [R00, R01, R10, R11, R20, R21]."""
    R = quat_to_matrix(quat_mul(quat_conj(base_quat), ref_quat_aligned))
    return np.array([R[0, 0], R[0, 1], R[1, 0], R[1, 1], R[2, 0], R[2, 1]])


# --------------------------------------------------------------------------------------------------
# 3. Reference sources (pluggable)
# --------------------------------------------------------------------------------------------------
class ReferenceSource:
    """What the encoder needs from "the current motion" (MotionSequence in motion_data_reader.hpp):
    per 50 Hz frame f:  joint_pos[29] (IsaacLab order, ABSOLUTE rad), joint_vel[29] (IsaacLab order, rad/s),
    root_quat[4] (wxyz, world frame of the motion; body index 0 = pelvis anchor).
    Frames beyond the end are clamped to the last frame by the CALLER (windows) exactly as the C++ does.

    A planner-driven source implements the same three methods plus `on_tick` (called once per control tick
    BEFORE observations, with the robot state and the commanded mode/velocity) so it can append/blend new
    frames like CurrentFrameAdvancement() does for planner_motion_ [cpp:3184-3300]; it may grow n_frames."""
    name = 'reference'
    n_frames = 0
    meta = {}

    def joint_pos(self, f):       # (29,) isaac order
        raise NotImplementedError

    def joint_vel(self, f):       # (29,) isaac order
        raise NotImplementedError

    def root_quat(self, f):       # (4,) wxyz
        raise NotImplementedError

    def on_tick(self, tick, state, command):   # hook for planner-driven sources; default no-op
        pass


def _is_lfs_pointer(path):
    with open(path, 'rb') as fh:
        return fh.read(40).startswith(b'version https://git-lfs')


class CsvMotionReference(ReferenceSource):
    """reference/<motion>/{joint_pos,joint_vel,body_quat}.csv  (one header row, then one row per 50 Hz frame).
    joint_*: 29 cols IsaacLab order; body_quat: 14 bodies x wxyz, body 0 = pelvis [convert_motions.py:81-88,
    visualize_motion.py:87-88 (uses joint_pos[:, isaaclab_to_mujoco] as qpos => absolute angles)]."""

    def __init__(self, folder):
        folder = Path(folder)
        self.name = folder.name
        for fn in ('joint_pos.csv', 'joint_vel.csv', 'body_quat.csv'):
            p = folder / fn
            if not p.exists():
                raise FileNotFoundError(p)
            if _is_lfs_pointer(p):
                raise RuntimeError(
                    '%s is a Git-LFS POINTER (%d bytes), not motion data. The real CSVs were never downloaded '
                    '(git lfs pull / HuggingFace is blocked in this sandbox). Use --reference synthetic:stand or '
                    'synthetic:squat for pipeline tests, or supply real CSVs.' % (p, p.stat().st_size))
        self._jp = np.loadtxt(folder / 'joint_pos.csv', delimiter=',', skiprows=1, ndmin=2)
        self._jv = np.loadtxt(folder / 'joint_vel.csv', delimiter=',', skiprows=1, ndmin=2)
        bq = np.loadtxt(folder / 'body_quat.csv', delimiter=',', skiprows=1, ndmin=2)
        self._rq = bq[:, 0:4]
        if not (self._jp.shape[0] == self._jv.shape[0] == self._rq.shape[0]) or self._jp.shape[1] != 29:
            raise ValueError('inconsistent CSV shapes %s %s %s' % (self._jp.shape, self._jv.shape, bq.shape))
        self.n_frames = self._jp.shape[0]
        self.meta = {'kind': 'csv', 'folder': str(folder), 'real_motion_data': True}

    def joint_pos(self, f): return self._jp[f]
    def joint_vel(self, f): return self._jv[f]
    def root_quat(self, f): return self._rq[f]


def mj_to_iso(x_mj):
    """MuJoCo/hardware-ordered vector -> IsaacLab order:  iso[i] = mj[mujoco_to_isaaclab[i]]  [cpp:2863]"""
    return np.asarray(x_mj)[MUJOCO_TO_ISAACLAB]


def iso_to_mj(x_iso):
    """IsaacLab-ordered -> MuJoCo/hardware:  mj[i] = iso[isaaclab_to_mujoco[i]]  [cpp:3156]"""
    return np.asarray(x_iso)[ISAACLAB_TO_MUJOCO]


class SyntheticReference(ReferenceSource):
    """SYNTHETIC test motions (NOT SONIC training data, NOT the A359 example clips). Used only because the
    example CSVs in this sandbox are Git-LFS pointers. Root orientation is identity (upright, facing +x)."""

    def __init__(self, kind, depth=1.0):
        self.name = 'synthetic_' + kind
        if kind == 'stand':
            n = 500   # 10 s
            pos_mj = np.tile(DEFAULT, (n, 1))
        elif kind in ('squat', 'squat_deep'):
            depth = 1.6 if kind == 'squat_deep' else depth
            # knee/hip/ankle pitch with feet flat (h + k + a = 0), hip/knee ratio kept at the default stance's
            # (-0.312/0.669) so the hip stays roughly above the ankle. 1 s hold, 2 s down, 1 s hold, 2 s up, 1 s hold.
            hold0, down, hold1, up, hold2 = 50, 100, 50, 100, 50
            n = hold0 + down + hold1 + up + hold2
            s = np.zeros(n)
            i = hold0
            s[i:i + down] = 0.5 - 0.5 * np.cos(np.pi * np.arange(down) / down)
            i += down
            s[i:i + hold1] = 1.0
            i += hold1
            s[i:i + up] = 0.5 + 0.5 * np.cos(np.pi * np.arange(up) / up)
            s = s[:n]
            k = 0.669 + s * (0.55 * depth)
            h = -0.312 + s * (-0.25 * depth)
            a = -(h + k)
            pos_mj = np.tile(DEFAULT, (n, 1))
            for side in (0, 6):
                pos_mj[:, side + 0] = h
                pos_mj[:, side + 3] = k
                pos_mj[:, side + 4] = a
        else:
            raise ValueError(kind)
        n = pos_mj.shape[0]
        self._jp = pos_mj[:, MUJOCO_TO_ISAACLAB]
        # central difference at 50 Hz (the real CSVs ship their own joint_vel.csv; here we must make one)
        vel = np.zeros_like(self._jp)
        vel[1:-1] = (self._jp[2:] - self._jp[:-2]) * 25.0
        self._jv = vel
        self._rq = np.tile(np.array([1.0, 0, 0, 0]), (n, 1))
        self.n_frames = n
        self.meta = {'kind': 'synthetic', 'synthetic': kind, 'real_motion_data': False,
                     'note': 'hand-made test motion; NOT SONIC data; tracking numbers are not predictive of real clips'}

    def joint_pos(self, f): return self._jp[f]
    def joint_vel(self, f): return self._jv[f]
    def root_quat(self, f): return self._rq[f]


class PlannerReference(ReferenceSource):
    """STUB. Planner-driven mode = locomotion-mode id + velocity command -> planner model (localmotion_kplanner*.hpp,
    ~774 MB ONNX, NOT available here) -> 50 Hz motion appended/blended into a rolling buffer (cross-fade over 8 frames
    [cpp:3244-3300]) which then feeds exactly the same encoder observations. To plug it in: subclass this, keep
    joint_pos/joint_vel/root_quat reading the rolling buffer, and do the planner call + blend in on_tick()."""
    name = 'planner'

    def __init__(self, *a, **k):
        raise NotImplementedError('planner model is not available in this sandbox; interface only')


def make_reference(spec):
    if spec.startswith('synthetic:'):
        return SyntheticReference(spec.split(':', 1)[1])
    if spec == 'planner':
        return PlannerReference()
    return CsvMotionReference(spec)


# --------------------------------------------------------------------------------------------------
# 4. History buffer + observation builder  [state_logger.cpp, g1_deploy_onnx_ref.cpp]
# --------------------------------------------------------------------------------------------------
class Entry:
    __slots__ = ('base_quat', 'base_ang_vel', 'body_q', 'body_dq', 'last_action')

    def __init__(self, base_quat, base_ang_vel, body_q, body_dq, last_action):
        self.base_quat, self.base_ang_vel = np.asarray(base_quat, float), np.asarray(base_ang_vel, float)
        self.body_q, self.body_dq, self.last_action = (np.asarray(body_q, float), np.asarray(body_dq, float),
                                                       np.asarray(last_action, float))


def zero_entry():                    # makeZeroEntry_ [state_logger.cpp:473-499]: ALL zeros, incl. base_quat = (0,0,0,0)
    return Entry(np.zeros(4), np.zeros(3), np.zeros(29), np.zeros(29), np.zeros(29))


class StateHistory:
    """In-memory ring of per-tick robot state. Fed ONLY while in CONTROL state [cpp:3885]; the INIT ramp / waiting
    ticks never enter it. GetLatest(n, step) -> OLDEST FIRST (newest last) [state_logger.cpp:199-265 with
    newest_first=false, which every History gatherer passes by default: cpp:1454,1502,1547,1592,1613]; if fewer than
    n entries exist the missing ones are ZERO entries placed at the OLD end."""

    def __init__(self, mode='cpp', cap=10000):
        self.buf = collections.deque(maxlen=cap)
        self.mode = mode           # 'cpp' = zero padding (faithful);  'repeat' = pad with the oldest real entry (EXPERIMENT)

    def push(self, e): self.buf.append(e)

    def latest(self, n, stride=1):
        out = []
        for j in range(n):
            off = j * stride
            if off >= len(self.buf):
                break
            out.append(self.buf[len(self.buf) - 1 - off])
        while len(out) < n:
            out.append(zero_entry() if self.mode == 'cpp' else self.buf[0])
        out.reverse()                # oldest first
        return out


class ObsBuilder:
    def __init__(self, layout, history_mode='cpp'):
        self.L = layout
        self.hist = StateHistory(history_mode)
        self.last_action = np.zeros(29)          # std::array last_action{0.0} [cpp:2194]; IsaacLab order, RAW (unscaled)
        self.heading_init_quat = None            # HeadingState.init_base_quat
        self.init_ref_root_quat = None           # init_ref_data_root_rot_array_
        self.reinit_heading = True               # [cpp:255]
        self.encoder_mode = 0                    # 'g1' mode_id 0  [yaml:59-60], initial_encoder_mode_=0 [cpp:2402]
        self._enc_off = {n: (o, d) for n, o, d in layout['encoder']}
        self._dec_off = {n: (o, d) for n, o, d in layout['decoder']}

    # ---- LogFullState  [cpp:2842-2976] ----
    def log_state(self, base_quat, base_ang_vel, q_mj, dq_mj):
        e = Entry(base_quat, base_ang_vel,
                  q_mj[MUJOCO_TO_ISAACLAB] - DEFAULT[MUJOCO_TO_ISAACLAB],   # default-relative, IsaacLab order [:2862]
                  dq_mj[MUJOCO_TO_ISAACLAB],                                   # IsaacLab order [:2864]
                  self.last_action.copy())                                     # action of the PREVIOUS tick [:2965]
        self.hist.push(e)

    # ---- UpdateHeadingState [cpp:559-585] ----
    def update_heading(self, ref, cur_frame):
        newest = self.hist.buf[-1]
        if self.reinit_heading:
            self.heading_init_quat = newest.base_quat.copy()
            self.reinit_heading = False
            self.init_ref_root_quat = np.array(ref.root_quat(cur_frame))
        if cur_frame == 0:
            self.init_ref_root_quat = np.array(ref.root_quat(0))

    def apply_delta_heading(self):       # ComputeApplyDeltaHeading [cpp:593-606] (delta_heading = 0 always here)
        return quat_mul(heading_quat(self.heading_init_quat), heading_quat_inv(self.init_ref_root_quat))

    # ---- motion gatherers [cpp:740-907, 616-695] ----
    @staticmethod
    def _tf(ref, cur, k, step, play, clamp_always):
        t = cur
        if play or clamp_always:
            t = cur + k * step
            if t >= ref.n_frames:
                t = ref.n_frames - 1
        return t

    def motion_joint_positions(self, ref, cur, play, num=10, step=5):   # [cpp:740-816]
        return np.concatenate([ref.joint_pos(self._tf(ref, cur, k, step, play, False)) for k in range(num)])

    def motion_joint_velocities(self, ref, cur, play, num=10, step=5):  # [cpp:819-907] clamp even when paused, zeros if paused
        out = []
        for k in range(num):
            t = self._tf(ref, cur, k, step, play, True)
            out.append(np.array(ref.joint_vel(t)) if play else np.zeros(29))
        return np.concatenate(out)

    def motion_anchor_orientation(self, ref, cur, play, num=10, step=5):  # [cpp:616-695], orientation_mode 0
        base_quat = self.hist.buf[-1].base_quat
        ad = self.apply_delta_heading()
        out = []
        for k in range(num):
            t = self._tf(ref, cur, k, step, play, False)
            out.append(anchor_6d(base_quat, quat_mul(ad, np.array(ref.root_quat(t)))))
        return np.concatenate(out)

    def encoder_obs(self, ref, cur, play, mode_name='g1'):
        """1762-vector [cpp:2022-2143 + yaml]. Layout = ALL enabled encoder_observations in YAML order; observations not
        required by the active mode stay 0."""
        L = self.L
        buf = np.zeros(L['encoder_total'])
        req = L['modes'][mode_name]['required_observations']
        for name, off, dim in L['encoder']:
            if name not in req:
                continue
            if name == 'encoder_mode_4':
                v = np.zeros(4)
                v[0] = L['modes'][mode_name]['mode_id']
            elif name == 'motion_joint_positions_10frame_step5':
                v = self.motion_joint_positions(ref, cur, play)
            elif name == 'motion_joint_velocities_10frame_step5':
                v = self.motion_joint_velocities(ref, cur, play)
            elif name == 'motion_anchor_orientation_10frame_step5':
                v = self.motion_anchor_orientation(ref, cur, play)
            else:
                raise NotImplementedError('%s belongs to the teleop/smpl modes (out of scope)' % name)
            assert v.shape[0] == dim, (name, v.shape, dim)
            buf[off:off + dim] = v
        return buf

    # ---- history gatherers [cpp:1454-1634] ----
    def decoder_obs(self, token):
        L = self.L
        buf = np.zeros(L['decoder_total'])
        H = self.hist.latest(HIST_LEN, 1)
        for name, off, dim in L['decoder']:
            if name == 'token_state':
                v = np.asarray(token, float)
            elif name == 'his_base_angular_velocity_10frame_step1':
                v = np.concatenate([e.base_ang_vel for e in H])
            elif name == 'his_body_joint_positions_10frame_step1':
                v = np.concatenate([e.body_q for e in H])
            elif name == 'his_body_joint_velocities_10frame_step1':
                v = np.concatenate([e.body_dq for e in H])
            elif name == 'his_last_actions_10frame_step1':
                v = np.concatenate([e.last_action for e in H])
            elif name == 'his_gravity_dir_10frame_step1':
                # gravity_dir = quat_rotate(conj(base_quat), (0,0,-1)) [cpp:1626-1627]; for the (0,0,0,0) zero entry this is (0,0,+1)
                v = np.concatenate([quat_rotate(quat_conj(e.base_quat), [0.0, 0.0, -1.0]) for e in H])
            else:
                raise KeyError(name)
            assert v.shape[0] == dim, (name, v.shape, dim)
            buf[off:off + dim] = v
        return buf


class SonicPolicy:
    def __init__(self, release_dir, history_mode='cpp'):
        import onnxruntime as ort
        rd = Path(release_dir)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.enc = ort.InferenceSession(str(rd / 'model_encoder.onnx'), so, providers=['CPUExecutionProvider'])
        self.dec = ort.InferenceSession(str(rd / 'model_decoder.onnx'), so, providers=['CPUExecutionProvider'])
        self.layout = load_obs_layout(rd / 'observation_config.yaml')
        assert self.enc.get_inputs()[0].shape[1] == self.layout['encoder_total'], 'encoder dim mismatch'
        assert self.dec.get_inputs()[0].shape[1] == self.layout['decoder_total'], 'decoder dim mismatch'
        self.ob = ObsBuilder(self.layout, history_mode)
        self.sha = {n: hashlib.sha256((rd / n).read_bytes()).hexdigest() for n in ('model_encoder.onnx', 'model_decoder.onnx')}
        self.last_token = np.zeros(64)

    def step(self, ref, cur_frame, play, base_quat, base_ang_vel, q_mj, dq_mj):
        """One control tick, in the same order as Control() [cpp:3885-3979]:
        log state -> update heading -> encoder obs -> encoder -> decoder obs -> decoder -> action.
        Returns (target_mj float32->float64, action_iso float32, enc_obs, dec_obs)."""
        ob = self.ob
        ob.log_state(base_quat, base_ang_vel, q_mj, dq_mj)
        ob.update_heading(ref, cur_frame)
        enc_obs = ob.encoder_obs(ref, cur_frame, play)
        token = self.enc.run(None, {'obs_dict': enc_obs[None].astype(np.float32)})[0][0]
        self.last_token = token
        dec_obs = ob.decoder_obs(token.astype(np.float64))
        act = self.dec.run(None, {'obs_dict': dec_obs[None].astype(np.float32)})[0][0]   # IsaacLab order [29]
        ob.last_action = act.astype(np.float64)                                        # raw, IsaacLab order [cpp:3157]
        target = (DEFAULT + act.astype(np.float64)[ISAACLAB_TO_MUJOCO] * ACTION_SCALE).astype(np.float32).astype(np.float64)  # [cpp:3156-3158]
        return target, act, enc_obs, dec_obs


# --------------------------------------------------------------------------------------------------
# 5. Simulation helpers
# --------------------------------------------------------------------------------------------------
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def prepare_scene(scene, mesh_fallback, workdir):
    """If the SONIC STL files are Git-LFS pointers (they are in this sandbox), copy scene_29dof.xml + g1_29dof_old.xml
    into `workdir` and point meshdir at `mesh_fallback` (same file names; the decoupled-WBC copy of the Unitree STLs).
    Bodies, inertials, joints, actuators, friction, damping/armature come from the SONIC MJCF unchanged; ONLY the STL
    geometry source changes. Returns (path_to_load, patch_info)."""
    scene = Path(scene)
    probe = scene.parent / 'meshes' / 'pelvis.STL'
    if probe.exists() and not _is_lfs_pointer(probe):
        return str(scene), {'patched': False}
    if not mesh_fallback or not Path(mesh_fallback, 'pelvis.STL').exists():
        raise SystemExit('SONIC meshes are LFS pointers and no usable --mesh-fallback directory was given')
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    import re
    for fn in ('scene_29dof.xml', 'g1_29dof_old.xml'):
        txt = (scene.parent / fn).read_text()
        if fn == 'g1_29dof_old.xml':
            txt, n = re.subn(r'meshdir="meshes"', 'meshdir="%s"' % Path(mesh_fallback).resolve(), txt)
            assert n == 1, 'meshdir not found'
        (workdir / fn).write_text(txt)
    return str(workdir / 'scene_29dof.xml'), {'patched': True, 'reason': 'SONIC STL files are Git-LFS pointers',
                                              'mesh_fallback_dir': str(Path(mesh_fallback).resolve())}

def lowest_foot_point(model, data, foot_bodies):
    zmin = 1e9
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) in foot_bodies and model.geom_contype[g] != 0:
            if model.geom_type[g] == 2:      # sphere
                zmin = min(zmin, data.geom_xpos[g][2] - model.geom_size[g][0])
            else:
                zmin = min(zmin, data.geom_xpos[g][2])
    return zmin


def main(argv=None):
    here = Path(__file__).resolve().parent
    repo = Path('/tmp/claude-0/sonic/repo/gear_sonic_deploy')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--reference', required=True,
                    help='folder with joint_pos.csv/joint_vel.csv/body_quat.csv, or synthetic:stand | synthetic:squat')
    ap.add_argument('--dt', type=float, default=0.005, help='physics step; must divide 20 ms')
    ap.add_argument('--seed', type=int, default=0, help='0 = deterministic; >0 = gaussian noise on initial joint angles')
    ap.add_argument('--init-noise', type=float, default=0.01)
    ap.add_argument('--viewer', action='store_true')
    ap.add_argument('--viewer-speed', type=float, default=1.0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--seconds', type=float, default=None, help='max seconds of PLAYBACK (default: motion length + tail)')
    ap.add_argument('--project', default='/mnt/user-data/uploads/Theeranon/neural-inspector-live')
    ap.add_argument('--scene', default=str(repo / 'g1' / 'scene_29dof.xml'))
    ap.add_argument('--release-dir', default='/mnt/user-data/uploads/Theeranon/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release')
    ap.add_argument('--init-hold', type=float, default=0.0, help='s of PD hold at default pose before control starts (stands in for INIT ramp)')
    ap.add_argument('--pause', type=float, default=1.0, help='s the policy runs with play=false (frame 0 held) before playback')
    ap.add_argument('--tail', type=float, default=1.0, help='s kept running after the last reference frame (reference clamped to last frame)')
    ap.add_argument('--history-init', choices=['cpp', 'repeat'], default='cpp')
    ap.add_argument('--effort', choices=['mjcf', 'policy'], default='mjcf',
                    help='torque clamp: MJCF ctrlrange (default, as runner2) or the effort limits behind the policy action scale')
    ap.add_argument('--mesh-fallback', default='/tmp/claude-0/wbc/model/meshes', help='STL dir used when SONIC STLs are LFS pointers')
    ap.add_argument('--fall-z', type=float, default=0.35)
    ap.add_argument('--planner-onnx', default=None, help='planner_sonic.onnx (V2); used when --reference planner:<schedule>')
    ap.add_argument('--planner-seed', type=int, default=1234, help='planner random_seed input (deploy default 1234)')
    ap.add_argument('--duration', type=float, default=None, help='playback seconds for planner runs')
    a = ap.parse_args(argv)

    import mujoco
    sys.path.insert(0, str(Path(a.project).resolve()))
    from experiment_recorder import ExperimentRecorder
    from mujoco_trial_adapter import MuJoCoTrialAdapter

    dec = int(round(CONTROL_DT / a.dt))
    if abs(dec * a.dt - CONTROL_DT) > 1e-9:
        raise SystemExit('dt must divide 20 ms')
    if a.viewer and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise SystemExit('VIEWER UNAVAILABLE: no DISPLAY/WAYLAND_DISPLAY in this shell (refusing --viewer)')

    if a.reference.startswith('planner:'):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from planner_reference import PlannerReference
        ref = PlannerReference(a.planner_onnx, a.reference.split(':', 1)[1], MUJOCO_TO_ISAACLAB, seed=a.planner_seed)
    else:
        ref = make_reference(a.reference)
    planner_mode = getattr(ref, 'owns_frame', False)
    policy = SonicPolicy(a.release_dir, a.history_init)

    scene_path, scene_patch = prepare_scene(a.scene, a.mesh_fallback, Path(a.out) / ('_scene_%s' % a.name))
    model = mujoco.MjModel.from_xml_path(scene_path)
    model.opt.timestep = a.dt
    data = mujoco.MjData(model)
    jid = [model.joint(n).id for n in JOINTS_MJ]
    qadr = np.array([model.jnt_qposadr[j] for j in jid])
    dadr = np.array([model.jnt_dofadr[j] for j in jid])
    act_of_joint = {int(model.actuator_trnid[i, 0]): i for i in range(model.nu)}
    body_act = np.array([act_of_joint[j] for j in jid])
    if model.nu != 29 or not np.array_equal(body_act, np.arange(29)):
        raise SystemExit('actuator order != hardware joint order')
    if np.any(np.abs(model.actuator_gear[body_act, 0] - 1) > 1e-12):
        raise SystemExit('gear != 1')
    if a.effort == 'policy':
        model.actuator_ctrlrange[body_act, 0] = -POLICY_EFFORT
        model.actuator_ctrlrange[body_act, 1] = POLICY_EFFORT
    effort = np.minimum(-model.actuator_ctrlrange[body_act, 0], model.actuator_ctrlrange[body_act, 1])
    base = model.body('pelvis').id
    feet = [model.body('left_ankle_roll_link').id, model.body('right_ankle_roll_link').id]

    # ---- initial state: default pose, pelvis lowered until the foot spheres just touch ground ----
    q0 = DEFAULT.copy()
    if a.seed > 0:
        q0 += np.random.default_rng(a.seed).normal(0.0, a.init_noise, 29)
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qpos[2] = 1.0
    data.qpos[qadr] = q0
    mujoco.mj_forward(model, data)
    zmin = lowest_foot_point(model, data, set(feet))
    data.qpos[2] = 1.0 - zmin + 0.002
    mujoco.mj_forward(model, data)
    pelvis_z_init = float(data.qpos[2])

    name = 'sonic_%s_dt%dus_s%d' % (a.name, int(round(a.dt * 1e6)), a.seed)
    run_dir = Path(a.out) / name
    run_dir.mkdir(parents=True, exist_ok=False)
    play_s = a.duration if planner_mode else (ref.n_frames - 1) * CONTROL_DT + a.tail
    if a.seconds is not None:
        play_s = min(play_s, a.seconds)
    total_s = a.init_hold + a.pause + play_s
    manifest = {
        'backend': 'MuJoCo', 'backend_version': mujoco.__version__, 'device': 'cpu', 'session_id': name,
        'checkpoint': {'filename': 'model_encoder.onnx + model_decoder.onnx (GEAR-SONIC release)',
                       'sha256': policy.sha['model_decoder.onnx'], 'selection': 'sonic encoder mode g1 -> decoder',
                       'encoder_sha256': policy.sha['model_encoder.onnx'], 'decoder_sha256': policy.sha['model_decoder.onnx']},
        'model_info': {'architecture': 'ONNX encoder 1762->64, decoder 994->29', 'repo_note': 'NVlabs GR00T-WholeBodyControl gear_sonic_deploy'},
        'robot': {'name': 'Unitree G1 29dof, no hands (gear_sonic_deploy/g1/scene_29dof.xml -> g1_29dof_old.xml)',
                  'joint_names': JOINTS_MJ, 'joint_count': 29, 'assets_source': str(Path(a.scene).resolve()),
                  'scene_sha256': sha(a.scene), 'scene_patch': scene_patch, 'mass_kg': float(model.body_mass.sum()), 'hand_joints_recorded': False},
        'scenario': {'name': a.name, 'reference': ref.name, 'reference_meta': ref.meta,
                     'duration_after_t0_s': play_s, 'terrain_id': 'flat_ground', 'random_seed': a.seed,
                     'seed_meaning': 'gaussian noise on initial joint angles, std %.4f rad; 0 = none' % a.init_noise,
                     'init_hold_s': a.init_hold, 'pause_s': a.pause, 'tail_s': a.tail, 'history_init': a.history_init},
        'control_config': {'control_dt_s': CONTROL_DT, 'control_decimation': dec, 'kp': KP.tolist(), 'kd': KD.tolist(),
                           'action_scale': ACTION_SCALE.tolist(), 'default_angles': DEFAULT.tolist(),
                           'gain_source': 'policy_parameters.hpp (armature*omega^2, omega=2pi*10Hz, zeta=2)'},
        'physics': {'dt_s': a.dt, 'frequency_hz': 1 / a.dt, 'control_dt_s': CONTROL_DT, 'control_decimation': dec,
                    'integrator': int(model.opt.integrator), 'gravity_m_s2': model.opt.gravity.tolist()},
        'torque_capabilities': {'requested_pd_torque': True, 'ctrl_command': True, 'actuator_force': True,
                                'joint_actuation': True, 'electrical_power': False,
                                'source': 'MJCF motors gear=1, clamp = %s; analysis uses qfrc_actuator' % (
                                    'MJCF ctrlrange' if a.effort == 'mjcf' else 'policy effort limits (training-side assumption)')},
        'capture_contract': {'physics_stream': 'every mj_step interval', 'test_or_live': 'SONIC_SYNC_RUNNER_V1'},
        'effort_limits_from_mjcf_ctrlrange_not_datasheet': effort.tolist(),
        'effort_limit_source': a.effort,
        'label': 'PIPELINE / BENCHMARK-CANDIDATE RUN — not a motor specification',
    }
    rec = ExperimentRecorder(run_dir, manifest, total_s + 2, 1024 * 1024 * 1024, physics_records=16384)
    # Direct in-memory copy of every physics/joints record handed to the recorder (same arrays, same values),
    # independent of the recorder's queue/byte limits. Written as timeseries.npz (schema of extract_timeseries.py).
    direct = collections.defaultdict(list)
    _enqueue = rec.enqueue
    def _tap(stream_id, envelope, metadata, arrays):
        if stream_id == 'physics/joints':
            direct['t_ns'].append(int(metadata['interval_start_ns'])); direct['dt_ns'].append(int(metadata['dt_ns']))
            for k_src, k_dst in (('joint_actuation_nm_at_start', 'tau'), ('torque_requested_pd_nm_at_start', 'tau_req'),
                                 ('joint_velocity_start_rad_s', 'w0'), ('joint_velocity_end_rad_s', 'w1'),
                                 ('joint_position_start_rad', 'q'), ('base_qpos_start', 'base'),
                                 ('foot_normal_force_start_n', 'feet')):
                if k_src in arrays:
                    direct[k_dst].append(np.array(arrays[k_src], dtype=np.float64, copy=True))
        return _enqueue(stream_id, envelope, metadata, arrays)
    rec.enqueue = _tap
    adapter = MuJoCoTrialAdapter(mujoco, model, data, rec, qadr, dadr, body_act, base, feet, JOINTS_MJ, a.dt, dec, effort)

    viewer = None
    if a.viewer:
        from mujoco import viewer as mjviewer
        viewer = mjviewer.launch_passive(model, data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = base
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.0, 135.0, -15.0

    init_ticks = int(round(a.init_hold / CONTROL_DT))
    pause_ticks = int(round(a.pause / CONTROL_DT))
    play_ticks = int(round(play_s / CONTROL_DT))
    n_ticks = init_ticks + pause_ticks + play_ticks
    target = DEFAULT.astype(np.float32).astype(np.float64)
    cmd0 = np.zeros(3)
    fell = None
    timeline, cmd_changes, mode_switches = [], [], []
    trace = collections.defaultdict(list)
    t0_ns = None
    sat_count = np.zeros(29)
    tau_peak = np.zeros(29)
    sat_count_play = np.zeros(29)
    tau_peak_play = np.zeros(29)
    dq_viol = {'count': 0, 'first_t': None}
    k, t_wall = 0, time.perf_counter()
    frame = 0
    for tick in range(n_ticks):
        t_ns = int(round(data.time * 1e9))
        phase = 'init' if tick < init_ticks else ('pause' if tick < init_ticks + pause_ticks else 'play')
        play = phase == 'play'
        if phase == 'play' and t0_ns is None:
            t0_ns = t_ns
            rec.add_event('playback_start', t_ns, {'reference': ref.name})
            cmd_changes.append({'t_ns': t_ns, 'cmd': cmd0.tolist(), 'phase': 'run'})
            mode_switches.append({'t_ns': t_ns, 'mode': 'sonic_g1_tracking'})
        state = {'qpos': data.qpos, 'qvel': data.qvel}
        if phase != 'init' and planner_mode:
            ref.t_rel = None if t0_ns is None else (t_ns - t0_ns) / 1e9
            if (tick - init_ticks) % 5 == 0:                 # planner thread at 10 Hz
                ref.planner_tick(data.qpos[qadr].copy())
            if ref.n_frames == 0:
                ref.end_tick(False, data.qpos[qadr].copy())  # first plan becomes available before the first obs
            if ref.reinit_heading:
                policy.ob.reinit_heading = True; ref.reinit_heading = False
            frame = ref.current_frame
        if phase != 'init':
            ref.on_tick(tick, state, cmd0) if not planner_mode else None
            quat = data.qpos[3:7].copy()          # pelvis orientation = IMU orientation (imu site at pelvis origin)
            omega = data.qvel[3:6].copy()         # free-joint angular velocity is in the BODY frame == gyro
            q, dq = data.qpos[qadr].copy(), data.qvel[dadr].copy()
            if np.any(dq[MUJOCO_TO_ISAACLAB] > DQ_SAFETY):      # [cpp:2865] (C++ stops; here: flagged only)
                dq_viol['count'] += 1
                dq_viol['first_t'] = dq_viol['first_t'] if dq_viol['first_t'] is not None else float(data.time)
            target, act, enc_obs, dec_obs = policy.step(ref, frame, play, quat, omega, q, dq)
            err = mj_to_iso(q) - np.array(ref.joint_pos(min(frame, ref.n_frames - 1)))
            # anchor-orientation error: angle between robot base and heading-aligned reference root at this frame
            ad = policy.ob.apply_delta_heading()
            fr = min(frame, ref.n_frames - 1)
            rq = quat_mul(ad, np.array(ref.root_quat(fr)))
            dq_rel = quat_mul(quat_conj(quat), rq)
            ang = 2 * np.arccos(np.clip(abs(dq_rel[0]) / np.linalg.norm(dq_rel), -1, 1))
            trace['t'].append(data.time); trace['frame'].append(frame); trace['is_play'].append(play)
            trace['q_iso'].append(mj_to_iso(q)); trace['ref_iso'].append(np.array(ref.joint_pos(fr)))
            trace['action_iso'].append(act); trace['pelvis_z'].append(data.qpos[2])
            trace['anchor_err_deg'].append(np.degrees(ang)); trace['tilt_up_z'].append(data.xmat[base].reshape(3, 3)[2, 2])
            trace['target_mj'].append(target.copy()); trace['gyro'].append(omega); trace['quat'].append(quat)
            if t0_ns is not None and not planner_mode:
                frame += 1
        else:
            target = DEFAULT.astype(np.float32).astype(np.float64)   # INIT: PD to default [cpp:2762-2794]
            act = np.zeros(29)
        act_mj = iso_to_mj(act)
        rot = data.xmat[base].reshape(3, 3)
        vb = rot.T @ data.qvel[:3]
        timeline.append((t_ns, float(vb[0]), float(vb[1]), float(data.qpos[2])))
        for sub in range(dec):
            q_s, dq_s = data.qpos[qadr], data.qvel[dadr]
            tau = KP * (target - q_s) + KD * (0.0 - dq_s)     # tau = kp(q*-q) + kd(dq*-dq), dq*=0, tau_ff=0 [cpp:3158-3162]
            before = adapter.before_step()
            data.ctrl[body_act] = tau
            ctrl_written = data.ctrl[body_act].copy()
            mujoco.mj_step(model, data)
            adapter.after_step(before, tau, ctrl_written, act_mj, target, cmd0, tick, sub)
            sat_count += (np.abs(tau) >= effort - 1e-8)
            tau_peak = np.maximum(tau_peak, np.abs(tau))
            if play:
                sat_count_play += (np.abs(tau) >= effort - 1e-8)
                tau_peak_play = np.maximum(tau_peak_play, np.abs(tau))
            k += 1
            if viewer is not None and k % dec == 0:
                if not viewer.is_running():
                    viewer = None
                else:
                    viewer.sync()
                    ahead = t_wall + data.time / a.viewer_speed - time.perf_counter()
                    if ahead > 0:
                        time.sleep(ahead)
        if planner_mode and phase != 'init':
            ref.end_tick(play, data.qpos[qadr].copy())   # CurrentFrameAdvancement at end of the control tick
        up = data.xmat[base].reshape(3, 3)[2, 2]
        if data.qpos[2] < a.fall_z or up < 0.5:
            fell = float(data.time)
            rec.add_event('fall', int(round(data.time * 1e9)), {'pelvis_z': float(data.qpos[2]), 'up_z': float(up)})
            break
    wall = time.perf_counter() - t_wall
    if viewer is not None:
        viewer.close()
    quality = rec.close()
    if direct['t_ns']:
        D = {k: np.array(v) for k, v in direct.items()}
        w_mid = 0.5 * (D['w0'] + D['w1'])
        np.savez_compressed(run_dir / 'timeseries.npz', t_ns=D['t_ns'].astype(np.int64), t0_ns=np.int64(t0_ns if t0_ns is not None else 0),
                            names=np.array(JOINTS_MJ), tau=D['tau'], tau_req=D.get('tau_req', D['tau']), w=w_mid, P=D['tau'] * w_mid,
                            q=D['q'], base=D['base'], feet=D.get('feet', np.zeros((len(D['t_ns']), 0))),
                            effort=np.asarray(effort, float), dt_ns=np.int64(D['dt_ns'][0]),
                            source=np.array('direct_tap_of_recorder_physics_records'))

    # ---- metrics ----
    tr_all = {kk: np.array(v) for kk, v in trace.items()}
    msk = tr_all['is_play'].astype(bool) if tr_all else None
    tr = {kk: v[msk] for kk, v in tr_all.items()} if tr_all else {}
    summ = {'run': name, 'reference': ref.name, 'reference_meta': ref.meta, 'dt_s': a.dt, 'decimation': dec,
            'mujoco': mujoco.__version__, 'fell_at_s_sim': fell, 'fell': fell is not None, 'wall_s': wall,
            'sim_s_total': float(data.time), 'pelvis_z_initial': pelvis_z_init,
            'playback_start_s': None if t0_ns is None else t0_ns / 1e9, 'dropped': quality.get('dropped'),
            'recorder_state': quality.get('state'), 'recorder_produced': quality.get('produced'),
            'recorder_persisted': quality.get('persisted'), 'missing_sequence_ranges': quality.get('missing_sequence_ranges'),
            'dq_gt_35_events': dq_viol, 'torque_clamp_steps_per_joint': dict(zip(JOINTS_MJ, sat_count.astype(int).tolist())),
            'requested_tau_peak_nm_per_joint_whole_run': dict(zip(JOINTS_MJ, tau_peak.round(2).tolist())),
            'requested_tau_peak_nm_per_joint_playback_only': dict(zip(JOINTS_MJ, tau_peak_play.round(2).tolist())),
            'torque_clamp_steps_per_joint_playback_only': dict(zip(JOINTS_MJ, sat_count_play.astype(int).tolist())),
            'effort_limit_source': a.effort, 'history_init': a.history_init}
    if tr and len(tr['t']):
        e = tr['q_iso'] - tr['ref_iso']
        rms_j = np.sqrt((e ** 2).mean(0))
        names_iso = [JOINTS_MJ[MUJOCO_TO_ISAACLAB[i]] for i in range(29)]
        lower_iso = [i for i in range(29) if MUJOCO_TO_ISAACLAB[i] < 12]
        summ.update({'playback_ticks_done': int(len(tr['t'])), 'playback_s_done': float(len(tr['t']) * CONTROL_DT),
                     'playback_frames_planned': int(play_ticks),
                     'pelvis_z_min': float(tr['pelvis_z'].min()), 'pelvis_z_mean': float(tr['pelvis_z'].mean()),
                     'pelvis_z_end': float(tr['pelvis_z'][-1]), 'min_up_z': float(tr['tilt_up_z'].min()),
                     'joint_pos_rms_all_rad': float(np.sqrt((e ** 2).mean())),
                     'joint_pos_rms_lower12_rad': float(np.sqrt((e[:, lower_iso] ** 2).mean())),
                     'joint_pos_max_abs_rad': float(np.abs(e).max()),
                     'joint_pos_rms_per_joint_rad': dict(zip(names_iso, rms_j.round(4).tolist())),
                     'anchor_ori_err_deg_mean': float(tr['anchor_err_deg'].mean()), 'anchor_ori_err_deg_max': float(tr['anchor_err_deg'].max()),
                     'action_abs_max': float(np.abs(tr['action_iso']).max()), 'action_abs_mean': float(np.abs(tr['action_iso']).mean())})
        pass
    if tr_all:
        np.savez_compressed(run_dir / 'sonic_trace.npz', **tr_all)
    windows = {'run': name, 't0_ns': t0_ns, 'settle_criterion_met': None, 'end_ns': int(round(data.time * 1e9)),
               'fell_at_s': fell, 'push': None, 'command_changes': cmd_changes, 'mode_switches': mode_switches,
               'timeline_ns_vx_vy_z': timeline, 'dt_s': a.dt, 'seed': a.seed, 'mujoco': mujoco.__version__,
               'reference': ref.name, 'phases': {'init_hold_s': a.init_hold, 'pause_s': a.pause, 'play_s': play_s,
                                                  'note': 'windows.json t0 = playback start; settle window = init hold + paused policy'}}
    if planner_mode:
        windows['planner_schedule'] = [{'t_rel_s': tt, **m} for tt, m in ref.schedule]
        windows['planner_log'] = [{'t_rel_s': tt, 'event': ev, **info} for tt, ev, info in ref.log]
        summ['planner'] = {'n_inference': ref.n_infer, 'n_replans': sum(1 for x in ref.log if x[1] == 'replan'),
                           'schedule': windows['planner_schedule'], 'seed': ref.seed}
    (run_dir / 'windows.json').write_text(json.dumps(windows))
    (run_dir / 'runner_summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps({k_: v for k_, v in summ.items() if not (isinstance(v, dict) and len(v) == 29)}, indent=1))
    return summ


if __name__ == '__main__':
    main()
