#!/usr/bin/env python3
"""Render an MP4 of a run (kinematic replay of recorded qpos, tracking camera). t=0 = playback start.
Usage: MUJOCO_GL=egl render_video.py TIMESERIES.npz SCENE.xml OUT.mp4 [fps=30] [W=480] [H=400]"""
import sys, subprocess
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
ts, scene, out = sys.argv[1:4]
fps = int(sys.argv[4]) if len(sys.argv) > 4 else 30
W = int(sys.argv[5]) if len(sys.argv) > 5 else 480
H = int(sys.argv[6]) if len(sys.argv) > 6 else 400
z = np.load(ts)
m = mujoco.MjModel.from_xml_path(scene)
m.vis.global_.offwidth = max(m.vis.global_.offwidth, W); m.vis.global_.offheight = max(m.vis.global_.offheight, H)
d = mujoco.MjData(m)
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, str(n))] for n in z['names']]
t = (z['t_ns'] - z['t0_ns']) / 1e9
r = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.elevation, cam.azimuth = 2.6, -10, 120
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
except Exception:
    font = ImageFont.load_default()
T = np.arange(0, t[-1] + 1e-9, 1 / fps)
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                       '-c:v', 'libx264', '-preset', 'slow', '-crf', '28', '-pix_fmt', 'yuv420p', '-g', str(fps // 2), '-movflags', '+faststart', out],
                      stdin=subprocess.PIPE)
look = None
for tt in T:
    i = int(np.clip(np.searchsorted(t, tt), 0, len(t) - 1))
    d.qpos[:7] = z['base'][i]; d.qpos[adr] = z['q'][i]
    mujoco.mj_forward(m, d)
    tgt = np.array([d.qpos[0], d.qpos[1], 0.65])
    look = tgt if look is None else look + 0.25 * (tgt - look)   # smooth follow
    cam.lookat[:] = look
    r.update_scene(d, cam)
    im = Image.fromarray(r.render()); ImageDraw.Draw(im).text((10, 8), f't = {tt:5.2f} s', fill='white', font=font)
    ff.stdin.write(im.tobytes())
ff.stdin.close(); ff.wait()
print(out, len(T), 'frames')
