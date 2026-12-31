#!/usr/bin/env python3
"""Report figures for one scenario (mechanical loads). Usage: make_figures.py SCENARIO OUT_DIR RUN_DIR [RUN_DIR ...]
First RUN_DIR is the representative run for time-series plots; all runs are used for seed-spread plots."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_metrics import load_run, movavg, KNEE_REF_NM

KEY = ['left_hip_pitch_joint', 'left_hip_roll_joint', 'left_knee_joint', 'left_ankle_pitch_joint',
       'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_knee_joint', 'right_ankle_pitch_joint',
       'waist_pitch_joint', 'left_shoulder_pitch_joint']
PH_COL = {'idle_pre': '#eeeeee', 'start_transition': '#fde9c9', 'steady': '#dff0d8', 'stop_transition': '#fde9c9',
          'idle_post': '#eeeeee', 'clip': '#e3ecfa', 'tail': '#eeeeee', 'locomotion_no_plateau': '#f6d5d5'}
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 130})


def shade(ax, r):
    for n, a, b in r['phases']:
        ax.axvspan(a, b, color=PH_COL.get(n, '#f4f4f4'), zorder=0, lw=0)


def envelope(t, x, bin_s=0.005):
    k = max(1, int(round(bin_s / (t[1] - t[0]))))
    n = (len(t) // k) * k
    tt = t[:n].reshape(-1, k)[:, 0]
    xx = x[:n].reshape(-1, k)
    return tt, xx.min(1), xx.max(1)


def fig_timeseries(r, scen, out):
    t = r['t']; names = r['names']
    js = [j for j in KEY if j in names]
    fig, axs = plt.subplots(len(js), 3, figsize=(13, 1.6 * len(js)), sharex=True)
    for i, jn in enumerate(js):
        j = names.index(jn)
        for c, (arr, lab) in enumerate([(r['tau'][:, j], 'tau [N m]'), (r['w'][:, j], 'omega [rad/s]'), (r['P'][:, j], 'P [W]')]):
            ax = axs[i, c]; shade(ax, r)
            tt, lo, hi = envelope(t, arr)
            if c == 2:
                ax.fill_between(tt, np.maximum(lo, 0), np.maximum(hi, 0), color='#2f5dcc', lw=0.5, edgecolor='#2f5dcc')
                ax.fill_between(tt, np.minimum(lo, 0), np.minimum(hi, 0), color='#d1495b', lw=0.5, edgecolor='#d1495b')
                ax.plot(tt, np.maximum(hi, 0), color='#2f5dcc', lw=0.5); ax.plot(tt, np.minimum(lo, 0), color='#d1495b', lw=0.5)
            else:
                ax.fill_between(tt, lo, hi, color='#2f5dcc', lw=0)
                ax.plot(tt, hi, color='#2f5dcc', lw=0.5); ax.plot(tt, lo, color='#2f5dcc', lw=0.5)
            if c == 0:
                L = r['limit'][j]
                for s in (1, -1):
                    ax.axhline(s * L, color='k', lw=0.8); ax.axhline(s * 0.8 * L, color='k', lw=0.6, ls='--')
                if 'knee' in jn:
                    ax.axhline(KNEE_REF_NM, color='#c98a00', lw=0.8, ls=':'); ax.axhline(-KNEE_REF_NM, color='#c98a00', lw=0.8, ls=':')
                ax.set_ylabel(jn.replace('_joint', '') + '\n' + lab, fontsize=8)
            else:
                ax.set_ylabel(lab, fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel('t after playback start [s]')
    fig.suptitle(f'{scen} — {r["run"]} — per-joint tau / omega / P (min-max per 5 ms; solid = MJCF ctrlrange, dashed = 80 %, dotted = 120 N m knee ref)', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(out / f'fig_{scen}_timeseries.png'); plt.close(fig)


def fig_system(r, scen, out):
    t = r['t']; Ps = r['P'].sum(1)
    fig, axs = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    ax = axs[0]; shade(ax, r)
    tt, lo, hi = envelope(t, Ps)
    ax.fill_between(tt, np.maximum(lo, 0), np.maximum(hi, 0), color='#2f5dcc', lw=0, label='P_sys > 0 (net drive)')
    ax.fill_between(tt, np.minimum(lo, 0), np.minimum(hi, 0), color='#d1495b', lw=0, label='P_sys < 0 (net mechanical return)')
    ax.plot(tt, np.maximum(hi, 0), color='#2f5dcc', lw=0.5); ax.plot(tt, np.minimum(lo, 0), color='#d1495b', lw=0.5)
    ax.set_ylabel('sum of joint P at same time [W]'); ax.legend(loc='upper right', fontsize=8)
    ax = axs[1]; shade(ax, r)
    ax.plot(t[::20], r['speed'][::20], lw=0.6, color='#555'); ax.set_ylabel('pelvis horiz. speed [m/s]')
    ax.set_xlabel('t after playback start [s]')
    fig.suptitle(f'{scen} — whole-robot mechanical power (phases shaded)', fontsize=9)
    fig.tight_layout(); fig.savefig(out / f'fig_{scen}_system.png'); plt.close(fig)


def fig_torque_speed(r, scen, out):
    names = r['names']; js = [j for j in KEY[:8] if j in names]
    fig, axs = plt.subplots(2, 4, figsize=(13, 6))
    for ax, jn in zip(axs.flat, js):
        j = names.index(jn)
        ax.hexbin(r['w'][:, j], r['tau'][:, j], gridsize=60, bins='log', cmap='Blues', mincnt=1)
        L = r['limit'][j]
        ax.axhline(L, color='k', lw=0.8); ax.axhline(-L, color='k', lw=0.8)
        if 'knee' in jn:
            ax.axhline(KNEE_REF_NM, color='#c98a00', lw=0.8, ls=':'); ax.axhline(-KNEE_REF_NM, color='#c98a00', lw=0.8, ls=':')
        ax.set_title(jn.replace('_joint', ''), fontsize=9); ax.set_xlabel('omega [rad/s]'); ax.set_ylabel('tau [N m]')
    fig.suptitle(f'{scen} — torque-speed operating points (all physics steps after t0, log density)', fontsize=9)
    fig.tight_layout(); fig.savefig(out / f'fig_{scen}_torque_speed.png'); plt.close(fig)


def fig_peak_duration(runs, scen, out):
    """max of moving-average |tau| (and P) vs window length — a 'how long must the peak be held' curve."""
    wins = np.unique(np.round(np.logspace(np.log10(0.0002), np.log10(2.0), 30), 4))
    names = runs[0]['names']; js = [j for j in KEY[:8] if j in names]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for jn in js:
        j = names.index(jn)
        curT, curN = [], []
        for wv in wins:
            vt, vn = [], []
            for r in runs:
                n = max(1, int(round(wv / r['dt'])))
                if n >= len(r['t']):
                    continue
                vt.append(movavg(np.abs(r['tau'][:, j]), n).max())
                vn.append(max(-movavg(r['P'][:, j], n).min(), 0))
            curT.append(np.max(vt) if vt else np.nan); curN.append(np.max(vn) if vn else np.nan)
        axs[0].semilogx(wins * 1000, curT, label=jn.replace('_joint', ''))
        axs[1].semilogx(wins * 1000, curN, label=jn.replace('_joint', ''))
    axs[0].set_xlabel('averaging window [ms]'); axs[0].set_ylabel('max sustained |tau| [N m]')
    axs[1].set_xlabel('averaging window [ms]'); axs[1].set_ylabel('max sustained negative P [W]')
    axs[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f'{scen} — peak vs duration (max over {len(runs)} seed(s), after t0)', fontsize=9)
    fig.tight_layout(); fig.savefig(out / f'fig_{scen}_peak_duration.png'); plt.close(fig)


def fig_seed_spread(runs, scen, out):
    names = runs[0]['names']; js = [j for j in KEY[:8] if j in names]
    tp = np.array([[np.abs(r['tau'][:, names.index(j)]).max() for j in js] for r in runs])
    pn = np.array([[max(-r['P'][:, names.index(j)].min(), 0) for j in js] for r in runs])
    x = np.arange(len(js))
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, d, lab in [(axs[0], tp, 'peak |tau| [N m]'), (axs[1], pn, 'peak negative P [W]')]:
        ax.bar(x, np.median(d, 0), color='#9db4e8', label='median over seeds')
        ax.scatter(np.repeat(x, d.shape[0]), d.T.ravel(), s=10, color='#1d1d1b', zorder=3, label='each seed')
        ax.set_xticks(x); ax.set_xticklabels([j.replace('_joint', '') for j in js], rotation=45, ha='right', fontsize=7)
        ax.set_ylabel(lab)
    axs[0].legend(fontsize=7)
    fig.suptitle(f'{scen} — seed-to-seed spread ({len(runs)} seeds, after t0)', fontsize=9)
    fig.tight_layout(); fig.savefig(out / f'fig_{scen}_seed_spread.png'); plt.close(fig)


if __name__ == '__main__':
    scen, outd = sys.argv[1], Path(sys.argv[2]); outd.mkdir(parents=True, exist_ok=True)
    runs = [load_run(d) for d in sys.argv[3:]]
    fig_timeseries(runs[0], scen, outd); fig_system(runs[0], scen, outd); fig_torque_speed(runs[0], scen, outd)
    fig_peak_duration(runs, scen, outd); fig_seed_spread(runs, scen, outd)
    print('ok', outd)
