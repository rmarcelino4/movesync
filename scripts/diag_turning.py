#!/usr/bin/env python3
"""Turn-conditioned synchrony: does restricting the detector to frames where
BOTH agents change direction remove the chance synchrony of parallel
straight runs while keeping the genuine coupling?

turning_i(t) = angle between u_i(t - h) and u_i(t + h) >= theta
pair mask = turning_i & turning_j (& ball in play)

Reports real vs circular-shift null S inside that mask for a few windows.
Usage: python scripts/diag_turning.py football <match_dir> [--period 1]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig, BALL_ID
from movesync.core import headings, coupling_kernel
from movesync.surrogate import sample_pairs


def turning_mask(ux, uy, valid, h, cos_theta):
    n, t = ux.shape
    m = np.zeros((n, t), dtype=bool)
    a = slice(0, t - 2 * h); b = slice(2 * h, t)
    dot = ux[:, a] * ux[:, b] + uy[:, a] * uy[:, b]
    ok = valid[:, a] & valid[:, b]
    m[:, h:t - h] = ok & (dot <= cos_theta)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sport"); ap.add_argument("match_dir"); ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--pairs", type=int, default=60)
    a = ap.parse_args()
    if a.sport == "football":
        from movesync.io.skillcorner_football import HZ, load_match; m = load_match(a.match_dir, verbose=False)
    else:
        from movesync.io.skillcorner_basketball import HZ, load_game; m = load_game(a.match_dir, verbose=False)
    seg = m.segments[a.period]
    rows = np.where(seg.ids != BALL_ID)[0]
    x, y, det = seg.x[rows], seg.y[rows], seg.detected[rows]
    rng = np.random.default_rng(5)
    pairs = sample_pairs(len(rows), a.pairs, rng)
    out = []
    for w in (1.0, 2.0, 3.0):
        for theta in (0, 20, 40, 60):
            for hs in (0.5, 1.0):
                cfg = SyncConfig(hz=HZ, window_s=w, cmin=0.99, tau_max_s=2.0)
                ux, uy, valid = headings(x, y, HZ, 0, 0.0, det)
                usable = np.isfinite(x) & det
                h = int(hs * HZ)
                tm = turning_mask(ux, uy, valid, h, np.cos(np.radians(theta))) if theta > 0 else np.ones_like(valid)
                def s_of(ux_, uy_, v_, us_, tm_):
                    c, t_, d_ = coupling_kernel(ux_, uy_, v_, pairs, cfg)
                    i, j = pairs[:, 0], pairs[:, 1]
                    base = us_[i] & us_[j] & tm_[i] & tm_[j] & seg.alive[None, :]
                    sync = d_ & (c >= cfg.cmin) & base
                    return sync.sum() / base.sum() if base.sum() else np.nan, int(base.sum())
                s_real, n_real = s_of(ux, uy, valid, usable, tm)
                shift = rng.integers(int(300 * HZ), ux.shape[1] - int(300 * HZ))
                j = pairs[:, 1]
                ux2, uy2, v2, us2, tm2 = (arr.copy() for arr in (ux, uy, valid, usable, tm))
                for arr, src in ((ux2, ux), (uy2, uy), (v2, valid), (us2, usable), (tm2, tm)):
                    arr[j] = np.roll(src[j], shift, axis=1)
                s_null, _ = s_of(ux2, uy2, v2, us2, tm2)
                out.append(dict(window_s=w, theta=theta, half_span_s=hs, s_real=s_real, s_null=s_null,
                                excess=s_real - s_null, specificity=1 - s_null / s_real if s_real else np.nan,
                                frames_share=n_real / (usable[pairs[:,0]] & usable[pairs[:,1]] & seg.alive[None,:]).sum()))
                print(out[-1])
    df = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    df.to_csv(Path("outputs/pilot") / a.sport / str(m.match_id) / f"diag_turning_p{a.period}.csv", index=False)


if __name__ == "__main__":
    main()
