"""SONIC kinematic planner as a ReferenceSource for sonic_runner.py (synchronous emulation of the C++ deploy).

Ported from gear_sonic_deploy (paths relative to src/g1/g1_deploy_onnx_ref/):
  include/localmotion_kplanner.hpp          Initialize / InitializeContext / UpdateContextFromMotion / ResampleGeneratedSequence50Hz
  include/localmotion_kplanner_tensorrt.hpp input tensors (version 1-2: 11 inputs; allowed_pred_num_tokens = [0,0,0,1,1,1,0..])
  src/g1_deploy_onnx_ref.cpp                Planner() 10 Hz replan rules [:3575-3800], CurrentFrameAdvancement() blend [:3184-3420]

DIFFERENCES vs the real deploy (ASSUMPTIONS, recorded in the manifest):
  * planner runs SYNCHRONOUSLY every 5 control ticks (0.1 s); the deploy runs it in a 10 Hz thread with real
    inference latency, so the new plan lands at the same control tick here instead of a few ticks later.
  * ONNX Runtime on CPU (fp32) instead of TensorRT fp16.
  * Commands come from a fixed schedule instead of keyboard/gamepad momentum.
"""
import numpy as np

MODES = {'IDLE': 0, 'SLOW_WALK': 1, 'WALK': 2, 'RUN': 3, 'IDEL_SQUAT': 4, 'IDEL_KNEEL_TWO_LEGS': 5, 'IDEL_KNEEL': 6,
         'IDEL_LYING_FACE_DOWN': 7, 'CRAWLING': 8, 'IDEL_BOXING': 9, 'WALK_BOXING': 10, 'LEFT_PUNCH': 11,
         'RIGHT_PUNCH': 12, 'RANDOM_PUNCH': 13, 'ELBOW_CRAWLING': 14, 'LEFT_HOOK': 15, 'RIGHT_HOOK': 16,
         'FORWARD_JUMP': 17, 'STEALTH_WALK': 18, 'INJURED_WALK': 19, 'LEDGE_WALKING': 20, 'OBJECT_CARRYING': 21}
STATIC = {0, 4, 5, 6, 7, 9}
STANDING = {0, 1, 2, 3, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26}
LOWER_BODY_ISO = [0, 1, 3, 4, 6, 7, 9, 10, 13, 14, 17, 18]          # policy_parameters.hpp:96
K_ADAPT_TRIGGER, K_ADAPT_STOP, K_RECOVER_TRIGGER = 0.10, 0.05, 0.045  # cpp:244-246
NJ = 29


def quat_unit(q):
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else q


def quat_slerp(q0, q1, t):                     # quat_slerp_d [math_utils.hpp:339-]
    q0 = np.asarray(q0, float); q1 = np.asarray(q1, float)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1; dot = -dot
    if dot > 0.9995:
        return quat_unit(q0 + t * (q1 - q0))
    th = np.arccos(abs(dot)); s = np.sin(th)
    return (np.sin((1 - t) * th) / s) * q0 + (np.sin(t * th) / s) * q1


def parse_schedule(spec):
    """'0:IDLE;2:SLOW_WALK,0.5;8:WALK;14:RUN,2.0;20:IDLE'  times = s after playback start (t0).
    item = MODE[,speed[,dirx,diry[,facex,facey]]]; speed omitted -> -1 (mode default, as the keyboard sends for WALK)."""
    out = []
    for part in spec.split(';'):
        part = part.strip()
        if not part:
            continue
        t, rest = part.split(':', 1)
        f = rest.split(',')
        mode = MODES[f[0].strip().upper()]
        speed = float(f[1]) if len(f) > 1 and f[1] != '' else -1.0
        mv = [float(f[2]), float(f[3]), 0.0] if len(f) > 3 else [1.0, 0.0, 0.0]
        face = [float(f[4]), float(f[5]), 0.0] if len(f) > 5 else [1.0, 0.0, 0.0]
        if mode in STATIC:
            mv, speed = [0.0, 0.0, 0.0], -1.0
        height = -1.0  # standing modes: keyboard forces -1 [keyboard_handler.hpp:261]
        out.append((float(t), {'mode': mode, 'move': mv, 'face': face, 'speed': speed, 'height': height}))
    out.sort(key=lambda x: x[0])
    return out


class PlannerReference:
    owns_frame = True
    name = 'planner'

    def __init__(self, onnx_path, schedule, M2I, version=2, default_height=0.788740, look_ahead=2, seed=1234, threads=2):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
        self.in_names = [i.name for i in self.sess.get_inputs()]
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.M2I = np.asarray(M2I)
        self.version, self.default_height, self.look_ahead = version, default_height, look_ahead
        self.schedule = parse_schedule(schedule) if isinstance(schedule, str) else schedule
        self.seed = seed
        self.ctx = np.zeros((4, 7 + NJ), np.float32)
        self.inp = {'target_vel': np.array([-1.0], np.float32), 'mode': np.array([0], np.int64),
                    'movement_direction': np.zeros((1, 3), np.float32), 'facing_direction': np.array([[1, 0, 0]], np.float32),
                    'random_seed': np.array([seed], np.int64), 'height': np.array([-1.0], np.float32),
                    'has_specific_target': np.zeros((1, 1), np.int64),
                    'specific_target_positions': np.zeros((1, 4, 3), np.float32),
                    'specific_target_headings': np.zeros((1, 4), np.float32),
                    'allowed_pred_num_tokens': np.array([[0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]], np.int64)}
        self.jp = np.zeros((0, NJ)); self.jv = np.zeros((0, NJ)); self.pos = np.zeros((0, 3)); self.quat = np.zeros((0, 4))
        self.current_frame = 0
        self.initialized = False
        self.pending = None          # (jp, jv, pos, quat, gen_frame)
        self.gen_frame = 0
        self.last_ms = {'mode': 0, 'move': [0.0, 0.0, 0.0], 'face': [1.0, 0.0, 0.0], 'speed': 0.0, 'height': 0.0}
        self.replan_counter = 0.0
        self.reinit_heading = False
        self.readapt_stored = False; self.readapt_state = 'IDLE'; self.readapt_orig = np.zeros(NJ)
        self.t_rel = None
        self.log = []                # (t_rel, event, info)
        self.n_infer = 0
        self.meta = {'kind': 'planner', 'onnx': str(onnx_path), 'version': version, 'seed': seed,
                     'schedule': [(t, dict(m)) for t, m in self.schedule], 'sync_emulation': True,
                     'allowed_pred_num_tokens': self.inp['allowed_pred_num_tokens'].tolist()}

    # ---------------- ReferenceSource API ----------------
    @property
    def n_frames(self):
        return len(self.jp)

    def joint_pos(self, f): return self.jp[f]
    def joint_vel(self, f): return self.jv[f]
    def root_quat(self, f): return self.quat[f]

    def command(self):
        ms = {'mode': 0, 'move': [0.0, 0.0, 0.0], 'face': [1.0, 0.0, 0.0], 'speed': -1.0, 'height': -1.0}
        if self.t_rel is None:
            return ms
        for t, m in self.schedule:
            if self.t_rel + 1e-9 >= t:
                ms = m
        return ms

    # ---------------- planner core ----------------
    def _run(self):
        feeds = {'context_mujoco_qpos': self.ctx[None].astype(np.float32)}
        for k, v in self.inp.items():
            if k in self.in_names:
                feeds[k] = v
        out = self.sess.run(None, feeds)
        self.n_infer += 1
        qpos = np.asarray(out[0], np.float64).reshape(-1, 7 + NJ)
        n = int(np.asarray(out[1]).reshape(-1)[0])
        if n > 64 or n <= 1 or np.isnan(qpos[:n]).any():
            raise RuntimeError('planner output invalid: n=%d nan=%s' % (n, np.isnan(qpos[:max(n, 1)]).any()))
        return self._resample(qpos[:n], n)

    def _resample(self, q, n30):                          # ResampleGeneratedSequence50Hz
        T = int(np.floor(n30 / 30.0 * 50))
        jp = np.zeros((T, NJ)); pos = np.zeros((T, 3)); quat = np.zeros((T, 4))
        for f in range(T):
            f30 = f / 50.0 * 30
            f0 = int(np.floor(f30)); f1 = min(f0 + 1, n30 - 1)
            w0 = 1.0 - (f30 - f0); w1 = 1.0 - w0
            pos[f] = w0 * q[f0, :3] + w1 * q[f1, :3]
            quat[f] = quat_slerp(q[f0, 3:7], q[f1, 3:7], f30 - f0)
            jp[f] = w0 * q[f0, 7 + self.M2I] + w1 * q[f1, 7 + self.M2I]
        jv = np.zeros_like(jp)
        jv[:-1] = (jp[1:] - jp[:-1]) * 50.0
        jv[-1] = jv[-2]
        return jp, jv, pos, quat

    def _set_inputs(self, ms):
        self.inp['mode'][0] = ms['mode']
        self.inp['target_vel'][0] = ms['speed']
        self.inp['height'][0] = ms['height']
        self.inp['movement_direction'][0] = ms['move']
        self.inp['facing_direction'][0] = ms['face']

    def _context_from_motion(self):                     # UpdateContextFromMotion
        gt = self.gen_frame / 50.0
        n = self.n_frames
        for k in range(4):
            f50 = (gt + k / 30.0) * 50.0
            f0 = min(int(np.floor(f50)), n - 1); f1 = min(f0 + 1, n - 1)
            w0 = 1.0 - (f50 - f0); w1 = 1.0 - w0
            self.ctx[k, 3:7] = quat_slerp(self.quat[f0], self.quat[f1], f50 - f0)
            self.ctx[k, :3] = w0 * self.pos[f0] + w1 * self.pos[f1]
            self.ctx[k, 7 + self.M2I] = w0 * self.jp[f0] + w1 * self.jp[f1]

    def planner_tick(self, q_mj):
        """Planner() body; call at 10 Hz."""
        if not self.initialized:                        # Initialize()
            self._set_inputs({'mode': 0, 'move': [0, 0, 0], 'face': [1, 0, 0], 'speed': -1.0, 'height': -1.0})
            self.inp['random_seed'][0] = self.seed
            self.gen_frame = 0
            for k in range(4):                          # InitializeContext
                self.ctx[k, :3] = [0.0, 0.0, self.default_height]
                self.ctx[k, 3:7] = [1, 0, 0, 0]
                self.ctx[k, 7:] = q_mj
            self.pending = self._run() + (0,)
            self.initialized = True
            self.log.append((self.t_rel, 'init', {}))
            return
        if self.n_frames == 0:
            return
        ms = self.command(); last = self.last_ms
        under_static = ms['mode'] in STATIC
        face_ch = list(ms['face']) != list(last['face'])
        h_ch = ms['height'] != last['height']
        mode_ch = ms['mode'] != last['mode']
        spd_ch = ms['speed'] != last['speed']
        dir_ch = list(ms['move']) != list(last['move'])
        interval = 0.1 if ms['mode'] == 3 else (0.2 if ms['mode'] == 8 else (1.0 if ms['mode'] in (11, 12, 13, 15, 16) else 1.0))
        self.replan_counter += 0.1
        time_to = False
        if self.replan_counter >= interval - 1e-9:
            self.replan_counter = 0.0; time_to = True
        need = mode_ch or face_ch or h_ch or (not under_static and (spd_ch or dir_ch or (time_to and ms['speed'] != 0)))
        if not need:
            return
        self.last_ms = {k: (list(v) if isinstance(v, list) else v) for k, v in ms.items()}
        self._set_inputs(ms)
        self.gen_frame = self.current_frame + self.look_ahead
        self._context_from_motion()
        self.pending = self._run() + (self.gen_frame,)
        self.log.append((self.t_rel, 'replan', {'mode': ms['mode'], 'speed': ms['speed'], 'why': 'mode' if mode_ch else ('timer' if time_to else 'cmd')}))

    def end_tick(self, play, q_mj):
        """CurrentFrameAdvancement(): blend pending plan, then advance the cursor."""
        if self.pending is not None:
            jp, jv, pos, quat, fgen = self.pending
            self.pending = None
            first = self.n_frames == 0
            if first:
                self.jp, self.jv, self.pos, self.quat = jp, jv, pos, quat
                ok = True
            else:
                cur = self.current_frame
                L = fgen - cur + len(jp)
                ok = L > 0
                if ok:
                    bs = max(0, fgen - cur)
                    njp = np.zeros((L, NJ)); njv = np.zeros((L, NJ)); npos = np.zeros((L, 3)); nq = np.zeros((L, 4))
                    for f in range(L):
                        fo = min(max(f + cur, 0), self.n_frames - 1)
                        fn = min(max(f + cur - fgen, 0), len(jp) - 1)
                        wn = min(max((f - bs) / 8.0, 0.0), 1.0); wo = 1.0 - wn
                        njp[f] = wo * self.jp[fo] + wn * jp[fn]
                        njv[f] = wo * self.jv[fo] + wn * jv[fn]
                        npos[f] = wo * self.pos[fo] + wn * pos[fn]
                        nq[f] = quat_slerp(self.quat[fo], quat[fn], wn)
                    self.jp, self.jv, self.pos, self.quat = njp, njv, npos, nq
            if ok:
                self.current_frame = 0
                self.readapt_stored = False
                if first:
                    self.reinit_heading = True
        if self.n_frames > 0 and play:
            nf = self.current_frame + 1
            if nf >= self.n_frames:
                nf = self.n_frames - 1
                if self.command()['mode'] == 0:          # idle re-adaptation [cpp:3341-3400]
                    q_iso = np.asarray(q_mj)[self.M2I]
                    if not self.readapt_stored:
                        self.readapt_orig[LOWER_BODY_ISO] = self.jp[nf, LOWER_BODY_ISO]
                        self.readapt_stored = True; self.readapt_state = 'IDLE'
                    err = np.mean(np.abs(self.jp[nf, LOWER_BODY_ISO] - q_iso[LOWER_BODY_ISO]))
                    s = self.readapt_state
                    if s == 'IDLE':
                        s = 'ADAPTING' if err > K_ADAPT_TRIGGER else ('RECOVERING' if err < K_RECOVER_TRIGGER else s)
                    elif s == 'ADAPTING' and err < K_ADAPT_STOP:
                        s = 'IDLE'
                    elif s == 'RECOVERING' and err > K_ADAPT_TRIGGER:
                        s = 'ADAPTING'
                    self.readapt_state = s
                    if s == 'ADAPTING':
                        self.jp[nf, LOWER_BODY_ISO] = 0.98 * self.jp[nf, LOWER_BODY_ISO] + 0.02 * q_iso[LOWER_BODY_ISO]
                    elif s == 'RECOVERING':
                        self.jp[nf, LOWER_BODY_ISO] = 0.98 * self.jp[nf, LOWER_BODY_ISO] + 0.02 * self.readapt_orig[LOWER_BODY_ISO]
            self.current_frame = nf
