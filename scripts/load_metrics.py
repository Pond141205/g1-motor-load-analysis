#!/usr/bin/env python3
"""Mechanical load metrics + CSV export for SONIC runs (G1 load benchmark). Mechanical only — no electrical model.

Definitions (also written into every CSV header via the README):
  tau   = qfrc_actuator at the joint (N m), sampled at the start of each physics step, zero-order hold.
  omega = (omega_start + omega_end)/2 over the step (rad/s).
  P     = tau * omega (W). P > 0: actuator drives the joint. P < 0: joint returns mechanical power
          ("negative mechanical power"; NOT battery regeneration — electrical losses not modelled).
  P_sys = sum over all 29 joints at the same instant (W). Joint-to-joint cancellation is included.
  Sustained peak over window w: max over time of the moving average of |tau| (or P) over w (10/50/100/500 ms).
  Time-above-threshold: total and longest contiguous time with |tau| >= x% of MJCF ctrlrange (not a datasheet value).
  Regen event (ASSUMPTION thresholds): contiguous P<0 interval with peak >= 20 W or energy >= 0.5 J.

Phases (t = s after playback start t0; spawn/settle before t0 is excluded everywhere):
  planner runs: idle_pre [0, t_go) | start_transition [t_go, t_steady) | steady [t_steady, t_stop) |
                stop_transition [t_stop, t_settled) | idle_post [t_settled, end)
     t_steady  = first time the 1 s moving average of forward speed stays within 10 % of the plateau speed
                 (mean speed over [t_stop-3, t_stop)) — ASSUMPTION
     t_settled = first time after t_stop that the 1 s moving average speed < 0.05 m/s — ASSUMPTION
  clip runs:    clip [0, clip_end) | tail [clip_end, end)
"""
import csv, json, sys
from pathlib import Path
import numpy as np

WINDOWS_MS = (10, 50, 100, 500)
THR = (0.5, 0.8, 1.0)
KNEE_REF_NM = 120.0     # Unitree G1 EDU published max knee torque (reference line only; sim clamp = MJCF ctrlrange)


def movavg(x, n):
    if n <= 1:
        return x.astype(float)
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x], 0), 0)
    return (c[n:] - c[:-n]) / n


def segs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def load_run(run):
    run = Path(run)
    z = np.load(run / 'timeseries.npz')
    w = json.loads((run / 'windows.json').read_text())
    s = json.loads((run / 'runner_summary.json').read_text())
    t = (z['t_ns'] - z['t0_ns']) / 1e9
    m = t >= 0
    dt = float(z['dt_ns']) / 1e9
    base = z['base'][m]
    # forward speed in the heading frame (planner runs walk along +x; use horizontal speed magnitude)
    vxy = np.zeros(m.sum())
    vxy[1:] = np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1) / dt
    r = {'run': run.name, 'dir': str(run), 't': t[m], 'dt': dt, 'names': [str(n) for n in z['names']],
         'tau': z['tau'][m], 'w': z['w'][m], 'P': z['P'][m], 'q': z['q'][m], 'base': base, 'speed': vxy,
         'feet': z['feet'][m] if z['feet'].size else None, 'limit': z['effort'], 'windows': w, 'summary': s}
    r['phases'] = phases(r)
    return r


def phases(r):
    t, w = r['t'], r['windows']
    end = float(t[-1])
    sched = w.get('planner_schedule')
    if not sched:
        meta = r['summary'].get('reference_meta', {})
        clip_end = end - float(w.get('phases', {}).get('tail_s', 1.0) or 0)
        return [('clip', 0.0, clip_end), ('tail', clip_end, end)]
    go = next((x['t_rel_s'] for x in sched if x['mode'] != 0), None)
    stop = next((x['t_rel_s'] for x in sched if x['mode'] == 0 and go is not None and x['t_rel_s'] > go), end)
    n1 = max(1, int(round(1.0 / r['dt'])))
    sp = movavg(r['speed'], n1)                 # value i = mean over [i, i+n1)
    ts = t[:len(sp)] + 0.5                      # centre of the 1 s window
    plateau = r['speed'][(t >= stop - 3) & (t < stop)].mean() if go is not None else 0.0
    t_steady = None
    if go is not None and plateau > 0.05:
        ok = (np.abs(sp - plateau) <= 0.1 * plateau) & (ts >= go) & (ts < stop)
        idx = np.flatnonzero(ok)
        t_steady = float(ts[idx[0]]) if len(idx) else None
    t_set = None
    if stop < end:
        idx = np.flatnonzero((sp < 0.05) & (ts >= stop))
        t_set = float(ts[idx[0]]) if len(idx) else end
    out = [('idle_pre', 0.0, go if go is not None else end)]
    if go is not None:
        if t_steady is None:
            out.append(('locomotion_no_plateau', go, stop))
        else:
            out += [('start_transition', go, t_steady), ('steady', t_steady, stop)]
        if stop < end:
            out += [('stop_transition', stop, t_set), ('idle_post', t_set, end)]
    return [(n, a, b) for n, a, b in out if b - a > 1e-6]


def joint_metrics(r, a, b):
    t, dt = r['t'], r['dt']
    m = (t >= a) & (t < b)
    tau, w, P = r['tau'][m], r['w'][m], r['P'][m]
    lim = r['limit']
    T = m.sum() * dt
    out = []
    for j, n in enumerate(r['names']):
        at, aw, p = np.abs(tau[:, j]), np.abs(w[:, j]), P[:, j]
        d = {'joint': n, 'ctrlrange_Nm': float(lim[j]), 'duration_s': round(T, 4),
             'tau_peak_Nm': float(at.max()), 't_tau_peak_s': float(t[m][np.argmax(at)]),
             'tau_rms_Nm': float(np.sqrt((tau[:, j] ** 2).mean())),
             'omega_max_rad_s': float(aw.max()), 'omega_rms_rad_s': float(np.sqrt((w[:, j] ** 2).mean())),
             'P_pos_peak_W': float(max(p.max(), 0)), 'P_neg_peak_W': float(max(-p.min(), 0)),
             't_P_neg_peak_s': float(t[m][np.argmin(p)]),
             'P_pos_mean_W': float(p.clip(0).sum() * dt / T) if T else 0.0,
             'E_drive_J': float(p.clip(0).sum() * dt), 'E_neg_J': float(-p.clip(max=0).sum() * dt)}
        for wm in WINDOWS_MS:
            n_ = max(1, int(round(wm / 1000 / dt)))
            if n_ < len(at):
                d['tau_sust_%dms_Nm' % wm] = float(movavg(at, n_).max())
                d['P_pos_sust_%dms_W' % wm] = float(movavg(p, n_).max())
                d['P_neg_sust_%dms_W' % wm] = float(max(-movavg(p, n_).min(), 0))
        for th in THR:
            s_, e_ = segs(at >= th * lim[j] * (0.999 if th == 1.0 else 1.0))
            dur = (e_ - s_) * dt
            d['time_ge_%d%%_s' % int(th * 100)] = float(dur.sum())
            d['longest_ge_%d%%_ms' % int(th * 100)] = float(dur.max() * 1000) if len(dur) else 0.0
            d['count_ge_%d%%' % int(th * 100)] = int(len(dur))
        if 'knee' in n:
            s_, e_ = segs(at >= KNEE_REF_NM)
            dur = (e_ - s_) * dt
            d['time_ge_120Nm_ref_s'] = float(dur.sum()); d['longest_ge_120Nm_ref_ms'] = float(dur.max() * 1000) if len(dur) else 0.0
        neg = [(s_, e_) for s_, e_ in zip(*segs(p < 0)) if (-p[s_:e_].min() >= 20 or -p[s_:e_].sum() * dt >= 0.5)]
        d['regen_events'] = len(neg)
        d['regen_longest_ms'] = float(max(((e_ - s_) * dt * 1000 for s_, e_ in neg), default=0.0))
        out.append(d)
    return out


def system_metrics(r, a, b):
    t, dt = r['t'], r['dt']
    m = (t >= a) & (t < b)
    Ps = r['P'][m].sum(1)
    T = m.sum() * dt
    d = {'duration_s': round(T, 4), 'P_sys_pos_peak_W': float(Ps.max()), 'P_sys_neg_peak_W': float(max(-Ps.min(), 0)),
         'P_sys_mean_W': float(Ps.mean()), 'E_sys_pos_J': float(Ps.clip(0).sum() * dt), 'E_sys_neg_J': float(-Ps.clip(max=0).sum() * dt),
         'E_joint_drive_sum_J': float(r['P'][m].clip(0).sum() * dt), 'E_joint_neg_sum_J': float(-r['P'][m].clip(max=0).sum() * dt),
         'frac_time_sys_neg': float((Ps < 0).mean())}
    for wm in WINDOWS_MS:
        n_ = max(1, int(round(wm / 1000 / dt)))
        if n_ < len(Ps):
            ma = movavg(Ps, n_)
            d['P_sys_pos_sust_%dms_W' % wm] = float(ma.max()); d['P_sys_neg_sust_%dms_W' % wm] = float(max(-ma.min(), 0))
    s_, e_ = segs(Ps < 0)
    d['sys_neg_longest_ms'] = float(((e_ - s_) * dt).max() * 1000) if len(s_) else 0.0
    if r['speed'] is not None and T:
        d['mean_speed_m_s'] = float(r['speed'][m].mean())
    return d


def events(r):
    t, dt, P, tau, lim = r['t'], r['dt'], r['P'], r['tau'], r['limit']
    rows = []
    for j, n in enumerate(r['names']):
        p = P[:, j]
        for s_, e_ in zip(*segs(p < 0)):
            pk = -p[s_:e_].min(); E = -p[s_:e_].sum() * dt
            if pk >= 20 or E >= 0.5:
                rows.append({'joint': n, 'type': 'neg_power(regen_mech)', 't_start_s': t[s_], 'duration_ms': (e_ - s_) * dt * 1000,
                             'peak': pk, 'peak_unit': 'W', 't_peak_s': t[s_ + np.argmin(p[s_:e_])], 'energy_J': E})
        at = np.abs(tau[:, j])
        for th in THR:
            for s_, e_ in zip(*segs(at >= th * lim[j] * (0.999 if th == 1.0 else 1.0))):
                rows.append({'joint': n, 'type': 'tau>=%d%%ctrlrange' % int(th * 100), 't_start_s': t[s_],
                             'duration_ms': (e_ - s_) * dt * 1000, 'peak': at[s_:e_].max(), 'peak_unit': 'Nm',
                             't_peak_s': t[s_ + np.argmax(at[s_:e_])], 'energy_J': ''})
    Ps = P.sum(1)
    for s_, e_ in zip(*segs(Ps < 0)):
        pk = -Ps[s_:e_].min(); E = -Ps[s_:e_].sum() * dt
        if pk >= 20 or E >= 0.5:
            rows.append({'joint': 'SYSTEM_SUM', 'type': 'neg_power(regen_mech)', 't_start_s': t[s_], 'duration_ms': (e_ - s_) * dt * 1000,
                         'peak': pk, 'peak_unit': 'W', 't_peak_s': t[s_ + np.argmin(Ps[s_:e_])], 'energy_J': E})
    rows.sort(key=lambda x: (x['t_start_s'], x['joint']))
    return rows


def phase_of(r, tt):
    for n, a, b in r['phases']:
        if a <= tt < b:
            return n
    return r['phases'][-1][0]


def write_timeseries_csv(r, path, rate_hz=1000):
    """Block-mean resample to rate_hz (preserves energy; peaks: see events/summary which use full-rate data)."""
    dt = r['dt']; k = max(1, int(round(1.0 / rate_hz / dt)))
    n = (len(r['t']) // k) * k
    blk = lambda x: x[:n].reshape(n // k, k, *x.shape[1:]).mean(1)
    t = r['t'][:n].reshape(-1, k)[:, 0]
    tau, w, P = blk(r['tau']), blk(r['w']), blk(r['P'])
    Ps = P.sum(1); bz = blk(r['base'][:, 2]); sp = blk(r['speed'])
    names = [x.replace('_joint', '') for x in r['names']]
    hdr = ['t_s', 'phase', 'speed_m_s', 'pelvis_z_m', 'P_sys_W'] + ['tau_%s_Nm' % x for x in names] + \
          ['omega_%s_rad_s' % x for x in names] + ['P_%s_W' % x for x in names]
    with open(path, 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(hdr)
        for i in range(len(t)):
            wr.writerow([f'{t[i]:.4f}', phase_of(r, t[i]), f'{sp[i]:.4f}', f'{bz[i]:.4f}', f'{Ps[i]:.2f}'] +
                        [f'{v:.3f}' for v in tau[i]] + [f'{v:.4f}' for v in w[i]] + [f'{v:.2f}' for v in P[i]])


def write_rows(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r_ in rows[1:]:
        for k_ in r_:
            if k_ not in keys:
                keys.append(k_)
    with open(path, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, keys)
        wr.writeheader()
        for r_ in rows:
            wr.writerow({k_: (f'{v:.4f}' if isinstance(v, float) else v) for k_, v in r_.items()})


def export_scenario(scenario, run_dirs, out_dir):
    out = Path(out_dir) / scenario
    out.mkdir(parents=True, exist_ok=True)
    jrows, srows, runs_meta = [], [], []
    for rd in run_dirs:
        r = load_run(rd)
        seed = r['summary'].get('reference_meta', {}).get('seed') if False else r['windows'].get('seed')
        tag = 's%s' % seed
        write_timeseries_csv(r, out / f'timeseries_{scenario}_{tag}.csv')
        write_rows(out / f'events_{scenario}_{tag}.csv', events(r))
        for ph, a, b in r['phases'] + [('all_after_t0', 0.0, float(r['t'][-1]) + r['dt'])]:
            for d in joint_metrics(r, a, b):
                jrows.append({'scenario': scenario, 'seed': seed, 'phase': ph, 't_from_s': a, 't_to_s': b, **d})
            srows.append({'scenario': scenario, 'seed': seed, 'phase': ph, 't_from_s': a, 't_to_s': b, **system_metrics(r, a, b)})
        s = r['summary']
        runs_meta.append({'scenario': scenario, 'seed': seed, 'run': r['run'], 'fell': s['fell'], 'fell_at_s': s['fell_at_s_sim'],
                          'pelvis_z_min_m': s['pelvis_z_min'], 'timeseries_samples': len(r['t']),
                          'timeseries_source': str(np.load(Path(rd) / 'timeseries.npz').get('source', 'recorder_sqlite')),
                          'recorder_sqlite_missing_ranges(not used)': json.dumps(s.get('missing_sequence_ranges')),
                          'dt_s': r['dt'], 'mujoco': s['mujoco'], 'phases': json.dumps([(n, round(a, 3), round(b, 3)) for n, a, b in r['phases']])})
    write_rows(out / f'summary_joints_{scenario}.csv', jrows)
    write_rows(out / f'summary_system_{scenario}.csv', srows)
    write_rows(out / f'runs_{scenario}.csv', runs_meta)
    # across-seed aggregate (median / max) per phase x joint
    agg = []
    keyset = [k for k in jrows[0] if k not in ('scenario', 'seed', 'phase', 't_from_s', 't_to_s', 'joint', 'ctrlrange_Nm') and not k.startswith('t_')]
    for ph in sorted({x['phase'] for x in jrows}):
        for jn in r['names']:
            sel = [x for x in jrows if x['phase'] == ph and x['joint'] == jn]
            row = {'scenario': scenario, 'phase': ph, 'joint': jn, 'n_seeds': len(sel), 'ctrlrange_Nm': sel[0]['ctrlrange_Nm']}
            for k in keyset:
                v = np.array([x.get(k, np.nan) for x in sel], float)
                row[k + '_median'] = float(np.nanmedian(v)); row[k + '_max'] = float(np.nanmax(v))
            agg.append(row)
    write_rows(out / f'summary_joints_{scenario}_across_seeds.csv', agg)
    return out


if __name__ == '__main__':
    scen, outd = sys.argv[1], sys.argv[2]
    print(export_scenario(scen, sys.argv[3:], outd))
