"""Rebuild CSV files from the data embedded in extras/explorer/index.html.
usage: python3 scripts/export_explorer_csv.py extras/explorer/index.html data"""
import base64, csv, gzip, json, pathlib, re, sys
import numpy as np

html = open(sys.argv[1], encoding='utf-8').read()
out = pathlib.Path(sys.argv[2]); out.mkdir(exist_ok=True)


def blob(i):
    return gzip.decompress(base64.b64decode(re.search(rf'id="{i}"[^>]*>([^<]*)<', html).group(1)))


D = json.loads(blob('dJson'))
B = np.frombuffer(blob('dBin'), '<i2')
arr = lambda r: B[r[0]:r[0] + r[1]]
SCALE = {'tau': (10, 'Nm', 1), 'w': (100, 'rad_s', 2), 'P': (1, 'W', 0)}
NAME = {'tau': 'tau', 'w': 'omega', 'P': 'P'}


def table(path, cols):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(zip(*cols.values()))


def write(path, head, rows, gz=False):
    with (gzip.open if gz else open)(path, 'wt', newline='') as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)


for s in D['scen']:
    c = s['id']
    table(out / f'summary_system_{c}.csv', s['sys'])
    table(out / f'summary_joints_{c}_across_seeds.csv', s['acr'])
    write(out / f'runs_{c}.csv', ['scenario', 'seed', 'fell', 'pelvis_z_min_m'],
          [[c, r['seed'], r['fell'], r['zmin']] for r in s['seeds']])
    write(out / f'events_{c}.csv',
          ['scenario', 'seed', 'joint', 'type', 't_start_s', 'duration_ms', 'peak_W_or_Nm', 't_peak_s', 'energy_J'],
          [[c, r['seed'], *e, *[''] * (7 - len(e))] for r in s['seeds'] for e in r['ev']])
    for r in s['seeds']:
        n = r['nb']; t = (np.arange(n) * D['bin_s']).round(3)
        head = ['t_bin_start_s', 'pelvis_speed_m_s', 'P_sys_min_W', 'P_sys_max_W']
        cols = [t, arr(r['spd']) / 1000, arr(r['Psys'][0]), arr(r['Psys'][1])]
        for j, q in r['j'].items():
            for k, (sc, u, dp) in SCALE.items():
                if k in q:
                    for m, a in zip(('min', 'max'), q[k]):
                        head.append(f'{NAME[k]}_{m}_{j.removesuffix("_joint")}_{u}')
                        v = arr(a); cols.append(v if sc == 1 else (v / sc).round(dp))
        assert all(len(x) == n for x in cols)
        write(out / f'envelope10ms_{c}_s{r["seed"]}.csv.gz', head, zip(*cols), True)
