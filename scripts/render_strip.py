#!/usr/bin/env python3
"""Render a strip of sim frames at given times (kinematic replay of recorded qpos). Usage:
MUJOCO_GL=egl render_strip.py TIMESERIES.npz SCENE.xml OUT.png t1,t2,... [label]"""
import sys
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
ts, scene, out, times = sys.argv[1], sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4].split(',')]
label = sys.argv[5] if len(sys.argv) > 5 else ''
W, H = 300, 360
z = np.load(ts)
m = mujoco.MjModel.from_xml_path(scene); m.vis.global_.offwidth = max(m.vis.global_.offwidth, W); m.vis.global_.offheight = max(m.vis.global_.offheight, H)
d = mujoco.MjData(m)
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, str(n))] for n in z['names']]
t = (z['t_ns'] - z['t0_ns']) / 1e9
r = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.elevation, cam.azimuth = 2.4, -10, 120
canvas = Image.new('RGB', (W * len(times), H + 34), 'white')
dr = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
except Exception:
    font = ImageFont.load_default()
for k, tt in enumerate(times):
    i = int(np.clip(np.searchsorted(t, tt), 0, len(t) - 1))
    d.qpos[:7] = z['base'][i]; d.qpos[adr] = z['q'][i]
    mujoco.mj_forward(m, d)
    cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.65]
    r.update_scene(d, cam)
    canvas.paste(Image.fromarray(r.render()), (k * W, 34))
    dr.text((k * W + 10, 7), f't = {t[i]:.1f} s', fill='black', font=font)
canvas.save(out)
print(out)
