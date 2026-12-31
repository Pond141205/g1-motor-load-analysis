#!/usr/bin/env python3
"""Extract physics-rate time series from a recorder run into one .npz (numpy decode, fast).

Power: P = qfrc_actuator(start, ZOH) * (w_start + w_end)/2  -- same convention as g1_window_analysis.py
Mechanical joint power only. P<0 = joint returns mechanical power (NOT battery regen).
Usage: extract_timeseries.py RUN_DIR [OUT.npz]
"""
import json, sqlite3, sys
from pathlib import Path
import numpy as np

run = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else run / 'timeseries.npz'
man = json.loads((run / 'manifest.json').read_text())
db = sqlite3.connect(str(run / 'recording.sqlite'))
cur = db.execute("select metadata_json, arrays_blob, arrays_layout_json from samples "
                 "where stream_id='physics/joints' order by sequence")
first = cur.fetchone()
meta0 = json.loads(first[0]); lay = json.loads(first[2])
names = meta0['joint_names']
want = ['joint_position_start_rad', 'joint_velocity_start_rad_s', 'joint_velocity_end_rad_s',
        'base_qpos_start', 'joint_actuation_nm_at_start', 'torque_requested_pd_nm_at_start',
        'foot_normal_force_start_n']
want = [k for k in want if k in lay]
rows_t, rows = [], {k: [] for k in want}

def take(m, blob, layout):
    rows_t.append(int(m['interval_start_ns']))
    for k in want:
        s = layout[k]
        rows[k].append(np.frombuffer(blob, dtype=s['dtype'], count=int(np.prod(s['shape'])), offset=s['offset']))

take(meta0, first[1], lay)
for m, b, l in cur:
    lj = json.loads(l) if l != first[2] else lay
    take(json.loads(m), b, lj)

t = np.array(rows_t, dtype=np.int64)
A = {k: np.vstack(v) for k, v in rows.items()}
w = 0.5 * (A['joint_velocity_start_rad_s'] + A['joint_velocity_end_rad_s'])
tau = A['joint_actuation_nm_at_start']
P = tau * w
eff = man.get('effort_limits_from_mjcf_ctrlrange_not_datasheet')
if isinstance(eff, dict):
    eff = [eff[n] for n in names]
win = json.loads((run / 'windows.json').read_text())
np.savez_compressed(out, t_ns=t, t0_ns=np.int64(win['t0_ns']), names=np.array(names), tau=tau,
                    tau_req=A.get('torque_requested_pd_nm_at_start', tau), w=w, P=P,
                    q=A['joint_position_start_rad'], base=A['base_qpos_start'],
                    feet=A.get('foot_normal_force_start_n', np.zeros((len(t), 0))),
                    effort=np.array(eff, dtype=float), dt_ns=np.int64(meta0['dt_ns']))
print(out, len(t), 'samples', 'dt_ns', meta0['dt_ns'])
