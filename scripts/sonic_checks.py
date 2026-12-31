"""Offline checks for the SONIC port (no simulation). Writes test_results/checks.json and prints a summary.
 (a) table / dimension / ONNX-shape checks, (b) static sanity checks of the real ONNX models."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sonic_runner as S

REL = '/mnt/user-data/uploads/Theeranon/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release'
OUT = Path(__file__).resolve().parent / 'test_results'
OUT.mkdir(exist_ok=True)
res = {}


def hamilton(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


# ---- (a1) permutation tables ----
inv_ok = bool(np.array_equal(S.ISAACLAB_TO_MUJOCO[S.MUJOCO_TO_ISAACLAB], np.arange(29)) and
              np.array_equal(S.MUJOCO_TO_ISAACLAB[S.ISAACLAB_TO_MUJOCO], np.arange(29)))
iso_names = [S.JOINTS_MJ[S.MUJOCO_TO_ISAACLAB[i]] for i in range(29)]
res['joint_tables'] = {'mutually_inverse_permutations': inv_ok, 'isaaclab_joint_order_derived': iso_names}
# tables from other parts of policy_parameters.hpp must agree with the permutation
up_iso_in_mj = [12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
up_iso_in_iso = [2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
res['joint_tables']['upper_body_table_consistent'] = bool(
    all(S.MUJOCO_TO_ISAACLAB[i] == m for i, m in zip(up_iso_in_iso, up_iso_in_mj)))
lo_iso_in_mj = [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]
lo_iso_in_iso = [0, 1, 3, 4, 6, 7, 9, 10, 13, 14, 17, 18]
res['joint_tables']['lower_body_table_consistent'] = bool(
    all(S.MUJOCO_TO_ISAACLAB[i] == m for i, m in zip(lo_iso_in_iso, lo_iso_in_mj)))

# ---- (a2) gains ----
res['gains_mj_order'] = {n: {'kp': round(float(S.KP[i]), 4), 'kd': round(float(S.KD[i]), 4),
                             'action_scale_rad': round(float(S.ACTION_SCALE[i]), 5), 'default_rad': float(S.DEFAULT[i]),
                             'policy_effort_assumption_nm': float(S.POLICY_EFFORT[i])} for i, n in enumerate(S.JOINTS_MJ)}

# ---- (a3) quaternion port vs Hamilton ----
rng = np.random.default_rng(0)
mx = 0.0
for _ in range(1000):
    a, b = rng.normal(size=4), rng.normal(size=4)
    a /= np.linalg.norm(a); b /= np.linalg.norm(b)
    mx = max(mx, np.abs(S.quat_mul(a, b) - hamilton(a, b)).max())
res['quat_mul_cpp_form_vs_hamilton_max_abs_diff'] = mx
# gravity of upright identity and of the zero pad entry
res['gravity_upright'] = S.quat_rotate(S.quat_conj(np.array([1, 0, 0, 0.])), [0, 0, -1]).tolist()
res['gravity_zero_pad_entry'] = S.quat_rotate(S.quat_conj(np.zeros(4)), [0, 0, -1]).tolist()
# a pelvis pitched 30 deg about +y (nose down): gravity in body frame must have +x component? (check sign convention)
th = np.radians(30)
q_pitch = np.array([np.cos(th / 2), 0, np.sin(th / 2), 0])
res['gravity_for_pelvis_rotated_+30deg_about_y'] = S.quat_rotate(S.quat_conj(q_pitch), [0, 0, -1]).round(4).tolist()
res['gravity_expected_Ry(-30deg)@(0,0,-1)'] = (np.array([[np.cos(-th), 0, np.sin(-th)], [0, 1, 0], [-np.sin(-th), 0, np.cos(-th)]]) @ [0, 0, -1]).round(4).tolist()

# ---- (a4) layouts and dimension arithmetic ----
L = S.load_obs_layout(Path(REL) / 'observation_config.yaml')
res['encoder_layout'] = [{'name': n, 'offset': o, 'dim': d, 'filled_in_g1_mode': n in S.G1_MODE_REQUIRED} for n, o, d in L['encoder']]
res['decoder_layout'] = [{'name': n, 'offset': o, 'dim': d} for n, o, d in L['decoder']]
res['encoder_total'] = L['encoder_total']
res['decoder_total'] = L['decoder_total']
res['g1_mode_nonzero_dims'] = sum(d for n, o, d in L['encoder'] if n in S.G1_MODE_REQUIRED)

# ---- (a5) ONNX accepts the vectors ----
pol = S.SonicPolicy(REL)
ref_stand = S.SyntheticReference('stand')
ob = pol.ob
# one fake tick with an upright, still robot at the default pose
q_mj = S.DEFAULT.copy()
ob.log_state(np.array([1.0, 0, 0, 0]), np.zeros(3), q_mj, np.zeros(29))
ob.update_heading(ref_stand, 0)
enc = ob.encoder_obs(ref_stand, 0, True)
tok = pol.enc.run(None, {'obs_dict': enc[None].astype(np.float32)})[0]
dec = ob.decoder_obs(tok[0].astype(np.float64))
act = pol.dec.run(None, {'obs_dict': dec[None].astype(np.float32)})[0]
res['onnx'] = {'encoder_input_shape_expected': pol.enc.get_inputs()[0].shape, 'encoder_obs_len_built': int(enc.shape[0]),
               'encoder_output_shape': list(tok.shape), 'decoder_input_shape_expected': pol.dec.get_inputs()[0].shape,
               'decoder_obs_len_built': int(dec.shape[0]), 'decoder_output_shape': list(act.shape),
               'token_finite': bool(np.isfinite(tok).all()), 'action_finite': bool(np.isfinite(act).all())}

# ---- (b) sanity of the real models on a static standing observation ----
def static_decoder_action(ref, hist_mode, ticks):
    p = S.SonicPolicy(REL, hist_mode)
    out = None
    for t in range(ticks):
        tgt, a, e, d = p.step(ref, 0, False, np.array([1.0, 0, 0, 0]), np.zeros(3), S.DEFAULT.copy(), np.zeros(29))
        out = (tgt, a, e, d)
    return out


sanity = {}
for hist_mode in ('cpp', 'repeat'):
    for ticks in (1, 10, 50):
        tgt, a, e, d = static_decoder_action(ref_stand, hist_mode, ticks)
        dev = tgt - S.DEFAULT
        sanity['hist=%s ticks=%d' % (hist_mode, ticks)] = {
            'action_abs_max': float(np.abs(a).max()), 'action_abs_mean': float(np.abs(a).mean()),
            'target_minus_default_abs_max_rad': float(np.abs(dev).max()),
            'target_minus_default_per_joint_rad': dict(zip(S.JOINTS_MJ, dev.round(4).tolist())),
            'requested_tau_if_robot_exactly_at_default_nm': dict(zip(S.JOINTS_MJ, (S.KP * dev).round(2).tolist()))}
res['static_standing_decoder_sanity'] = sanity

# sensitivity of the action to the zero-pad gravity quirk: same state, but first-tick history padded with (0,0,+1) gravity
tgt1, a1, _, d1 = static_decoder_action(ref_stand, 'cpp', 1)
tgtR, aR, _, dR = static_decoder_action(ref_stand, 'repeat', 1)
res['first_tick_cpp_pad_vs_repeat_pad'] = {'action_diff_abs_max': float(np.abs(a1 - aR).max()),
                                          'gravity_in_first_9_frames_cpp': d1[L['decoder'][5][1]:L['decoder'][5][1] + 6].tolist()}
# token statistics
res['token_stats_stand'] = {'mean': float(tok.mean()), 'std': float(tok.std()), 'abs_max': float(np.abs(tok).max())}

(OUT / 'checks.json').write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ('joint_tables', 'quat_mul_cpp_form_vs_hamilton_max_abs_diff', 'gravity_upright',
                                      'gravity_zero_pad_entry', 'gravity_for_pelvis_rotated_+30deg_about_y',
                                      'gravity_expected_Ry(-30deg)@(0,0,-1)', 'encoder_total', 'decoder_total',
                                      'g1_mode_nonzero_dims', 'onnx', 'first_tick_cpp_pad_vs_repeat_pad', 'token_stats_stand')},
                 indent=1, default=str))
for k, v in sanity.items():
    print(k, 'action_abs_max=%.3f mean=%.3f target-default max=%.3f rad' % (v['action_abs_max'], v['action_abs_mean'],
                                                                               v['target_minus_default_abs_max_rad']))
