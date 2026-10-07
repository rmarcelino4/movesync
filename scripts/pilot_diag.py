#!/usr/bin/env python3
"""Diagnostics after a weak pilot: why is chance synchrony so high?

  * speed distribution of detected players during play (walking share);
  * heading persistence for several smoothing / min_speed settings;
  * factorial surrogate scan over window, tau_max, cmin, min_speed on one
    period with a modest pair sample.

Usage: python scripts/pilot_diag.py football <match_dir> [--period 1]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig, BALL_ID                 # noqa: E402
from movesync.core import headings                       # noqa: E402
from movesync.surrogate import heading_persistence, scan  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sport", choices=["football", "basketball"])
    ap.add_argument("match_dir")
    ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--out", default="outputs/pilot")
    a = ap.parse_args()
    if a.sport == "football":
        from movesync.io.skillcorner_football import HZ, load_match
        m = load_match(a.match_dir)
    else:
        from movesync.io.skillcorner_basketball import HZ, load_game
        m = load_game(a.match_dir)
    seg = m.segments[a.period]
    out = Path(a.out) / a.sport / str(m.match_id)
    out.mkdir(parents=True, exist_ok=True)

    # 1. speeds of detected players while the ball is in play
    rows = seg.ids != BALL_ID
    x, y = seg.x[rows].astype(np.float64), seg.y[rows].astype(np.float64)
    vx = np.gradient(x, 1 / HZ, axis=1); vy = np.gradient(y, 1 / HZ, axis=1)
    sp = np.hypot(vx, vy)
    m_ok = np.isfinite(sp) & seg.detected[rows] & seg.alive[None, :]
    s = sp[m_ok]
    print(f"speed (m/s) of detected players in play: n={s.size:,} "
          f"p10={np.percentile(s,10):.2f} p50={np.percentile(s,50):.2f} p90={np.percentile(s,90):.2f} "
          f"share<0.5={np.mean(s<0.5):.2f} share<1={np.mean(s<1):.2f} share<2={np.mean(s<2):.2f}")
    # position increments: are positions quantised / interpolated?
    dx = np.diff(x, axis=1)[np.isfinite(np.diff(x, axis=1))]
    print(f"|dx| per frame: p50={np.median(np.abs(dx)):.3f} m, zero-share={np.mean(dx==0):.3f}, "
          f"distinct values in 1e4 sample={len(np.unique(np.round(dx[:10000],4)))}")

    # 2. heading persistence
    for sm, ms in [(0, 0), (0, 1.0), (0.5, 0), (1.0, 0), (0, 2.0)]:
        cfg = SyncConfig(hz=HZ, smooth_s=sm, min_speed=ms)
        print(f"persistence(cmin=0.99) smooth={sm}s min_speed={ms}: {heading_persistence(seg, cfg):.2f} s")

    # 3. factorial scan
    base = SyncConfig(hz=HZ)
    configs = [dict(window_s=w, tau_max_s=tm, cmin=c, min_speed=v)
               for w in (2.0, 4.0, 6.0, 8.0, 12.0) for tm in (0.0, 1.0, 2.0, 4.0)
               for c in (0.98, 0.99, 0.995) for v in (0.0, 1.0, 2.0)]
    t0 = time.time()
    df = scan(seg, base, {"configs": configs}, n_pairs=a.pairs, n_shifts=1, mask=seg.alive,
              rng=np.random.default_rng(11))
    print(f"scan of {len(configs)} configs in {time.time()-t0:.0f}s")
    df.to_csv(out / f"diag_scan_p{a.period}.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.sort_values("specificity", ascending=False)
            [["window_s", "tau_max_s", "cmin", "min_speed", "s_real", "s_null", "specificity", "ratio"]]
            .head(25).round(4).to_string(index=False))
    print("\nby tau_max:"); print(df.groupby("tau_max_s")[["s_real", "s_null", "specificity"]].mean().round(4).to_string())
    print("\nby window:"); print(df.groupby("window_s")[["s_real", "s_null", "specificity"]].mean().round(4).to_string())
    print("\nby min_speed:"); print(df.groupby("min_speed")[["s_real", "s_null", "specificity"]].mean().round(4).to_string())
    print("\nby cmin:"); print(df.groupby("cmin")[["s_real", "s_null", "specificity"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
