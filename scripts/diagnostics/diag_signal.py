#!/usr/bin/env python3
"""Which motion signal is specific in smoothed broadcast tracking?

Compares, against the circular-shift null, the synchrony detector applied to
  * velocity direction   (the 2020 definition),
  * acceleration direction (only direction/speed changes carry signal),
  * velocity direction with a stricter min speed (running only),
over a few windows and thresholds. One period, random pair sample.
Usage: python scripts/diag_signal.py <sport> <match_dir> [--period 1]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from movesync import SyncConfig, BALL_ID
from movesync.core import coupling_kernel
from movesync.surrogate import sample_pairs
from movesync.tracking import moving_average


def unit(vx, vy, mag_min, detected=None):
    mag = np.hypot(vx, vy)
    valid = np.isfinite(mag) & (mag > mag_min)
    if detected is not None:
        valid &= detected
    ux = np.zeros(vx.shape, np.float32); uy = np.zeros(vy.shape, np.float32)
    np.divide(vx, mag, out=ux, where=valid, casting="unsafe"); np.divide(vy, mag, out=uy, where=valid, casting="unsafe")
    return ux, uy, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sport"); ap.add_argument("match_dir"); ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--pairs", type=int, default=60); ap.add_argument("--shifts", type=int, default=2)
    a = ap.parse_args()
    if a.sport == "football":
        from movesync.io.skillcorner_football import HZ, load_match; m = load_match(a.match_dir, verbose=False)
    else:
        from movesync.io.skillcorner_basketball import HZ, load_game; m = load_game(a.match_dir, verbose=False)
    seg = m.segments[a.period]
    rows = np.where(seg.ids != BALL_ID)[0]
    x, y, det = seg.x[rows].astype(np.float64), seg.y[rows].astype(np.float64), seg.detected[rows]
    usable = np.isfinite(x) & det
    dt = 1 / HZ
    vx, vy = np.gradient(x, dt, axis=1), np.gradient(y, dt, axis=1)
    ax, ay = np.gradient(vx, dt, axis=1), np.gradient(vy, dt, axis=1)
    vxs, vys = moving_average(vx, int(0.5 * HZ)), moving_average(vy, int(0.5 * HZ))
    axs, ays = np.gradient(vxs, dt, axis=1), np.gradient(vys, dt, axis=1)
    signals = {
        "vel": (vx, vy, 0.0), "vel_run>2": (vx, vy, 2.0),
        "acc>0.3": (ax, ay, 0.3), "acc>0.6": (ax, ay, 0.6), "acc>1.0": (ax, ay, 1.0),
        "acc_smooth0.5>0.3": (axs, ays, 0.3), "acc_smooth0.5>0.6": (axs, ays, 0.6),
    }
    rng = np.random.default_rng(9)
    pairs = sample_pairs(len(rows), a.pairs, rng)
    i, j = pairs[:, 0], pairs[:, 1]
    t_len = x.shape[1]
    out = []
    for name, (sx, sy, mn) in signals.items():
        ux, uy, valid = unit(sx, sy, mn, det)
        for w in (1.0, 2.0, 3.0):
            for cmin in (0.9, 0.95, 0.99):
                cfg = SyncConfig(hz=HZ, window_s=w, cmin=cmin, tau_max_s=2.0)
                def s_of(ux_, uy_, v_, us_):
                    c, t_, d_ = coupling_kernel(ux_, uy_, v_, pairs, cfg)
                    base = us_[i] & us_[j] & seg.alive[None, :]
                    sync = d_ & (c >= cmin) & base
                    return sync.sum() / base.sum()
                s_real = s_of(ux, uy, valid, usable)
                nulls = []
                for _ in range(a.shifts):
                    sh = rng.integers(int(300 * HZ), t_len - int(300 * HZ))
                    ux2, uy2, v2, us2 = ux.copy(), uy.copy(), valid.copy(), usable.copy()
                    for arr, src in ((ux2, ux), (uy2, uy), (v2, valid), (us2, usable)):
                        arr[j] = np.roll(src[j], sh, axis=1)
                    nulls.append(s_of(ux2, uy2, v2, us2))
                s_null = float(np.mean(nulls))
                out.append(dict(signal=name, window_s=w, cmin=cmin, s_real=s_real, s_null=s_null,
                                excess=s_real - s_null, specificity=1 - s_null / s_real if s_real else np.nan,
                                valid_share=float(valid[usable].mean())))
    df = pd.DataFrame(out); pd.set_option("display.width", 200)
    print(df.sort_values("specificity", ascending=False).round(4).to_string(index=False))
    df.to_csv(Path("outputs/pilot") / a.sport / str(m.match_id) / f"diag_signal_p{a.period}.csv", index=False)


if __name__ == "__main__":
    main()
