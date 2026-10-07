#!/usr/bin/env python3
"""Is the 10 fps broadcast tracking piecewise-linear (interpolated) or noisy?

For detected and extrapolated player-frames in play: the turning angle
between consecutive velocity vectors, run lengths of near-straight motion,
exact-zero second differences, and the fraction of frames whose heading
is within the cmin cone of the previous frame.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import BALL_ID
from movesync.io.skillcorner_football import load_match, HZ

m = load_match(sys.argv[1], verbose=False)
seg = m.segments[1]
rows = seg.ids != BALL_ID
x, y = seg.x[rows].astype(np.float64), seg.y[rows].astype(np.float64)
det = seg.detected[rows]
alive = seg.alive
vx, vy = np.diff(x, axis=1), np.diff(y, axis=1)            # forward differences (frame k -> k+1)
ax, ay = np.diff(vx, axis=1), np.diff(vy, axis=1)
sp = np.hypot(vx, vy)
# turning angle between consecutive velocity vectors
dot = (vx[:, :-1] * vx[:, 1:] + vy[:, :-1] * vy[:, 1:]) / (sp[:, :-1] * sp[:, 1:])
ok = np.isfinite(dot) & alive[None, 1:-1] & (sp[:, :-1] > 0.05) & (sp[:, 1:] > 0.05)
d_both = det[:, 1:-1] & det[:, :-2] & det[:, 2:]
for name, mask in (("detected", ok & d_both), ("extrapolated", ok & ~d_both)):
    v = dot[mask]
    ang = np.degrees(np.arccos(np.clip(v, -1, 1)))
    print(f"{name:12s} n={v.size:8,d}  turn angle deg: p50={np.median(ang):5.1f} p90={np.percentile(ang,90):5.1f}  "
          f"share dot>=0.99 (<8.1 deg)={np.mean(v>=0.99):.3f}  share dot>=0.9999={np.mean(v>=0.9999):.3f}  "
          f"exact-zero accel share={np.mean((np.abs(ax[mask])<1e-9)&(np.abs(ay[mask])<1e-9)):.3f}")
# run lengths of straight motion (dot >= 0.99) among detected frames
straight = (dot >= 0.99) & ok & d_both
runs = []
for r in range(straight.shape[0]):
    s = straight[r].astype(np.int8)
    d = np.diff(np.concatenate([[0], s, [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    runs.extend(ends - starts)
runs = np.asarray(runs)
print(f"straight runs (detected): n={runs.size:,} median={np.median(runs)/HZ:.2f}s p90={np.percentile(runs,90)/HZ:.2f}s "
      f"share of straight frames in runs>=1s: {runs[runs>=HZ].sum()/runs.sum():.2f}; >=2s: {runs[runs>=2*HZ].sum()/runs.sum():.2f}")
# per-frame position jitter: residual from a local linear fit over 5 frames
from numpy.lib.stride_tricks import sliding_window_view as swv
res = []
for arr in (x, y):
    w = swv(arr, 5, axis=1)                     # (N, T-4, 5)
    t = np.arange(5) - 2
    mean = w.mean(-1, keepdims=True)
    slope = ((w - mean) * t).sum(-1) / (t ** 2).sum()
    fit = mean[..., 0] + slope * 0
    res.append(w[..., 2] - fit)
jit = np.hypot(res[0], res[1])
jm = np.isfinite(jit) & det[:, 2:-2] & alive[None, 2:-2]
print(f"position jitter vs 5-frame linear fit (detected, in play): p50={np.nanmedian(jit[jm]):.3f} m p90={np.nanpercentile(jit[jm],90):.3f} m")
