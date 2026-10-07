#!/usr/bin/env python3
"""Week-1 feasibility pilot: is pairwise synchrony detectable in broadcast
tracking, and with which parameters?

For one match (football or basketball):
  1. load, report alive / detected fractions;
  2. surrogate specificity over a grid of windows x smoothing x min_speed
     (real vs circular-shift null), per period;
  3. heading persistence (lower bound for the window);
  4. with the base config, S_ij by relation (teammates / opponents) during
     ball-in-play.

Usage: python scripts/pilot.py football <match_dir> [--out outputs/pilot]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig                         # noqa: E402
from movesync.aggregate import pair_table, run_match    # noqa: E402
from movesync.context import standard_contexts          # noqa: E402
from movesync.surrogate import heading_persistence, scan  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sport", choices=["football", "basketball"])
    ap.add_argument("match_dir")
    ap.add_argument("--out", default="outputs/pilot")
    ap.add_argument("--pairs", type=int, default=60)
    a = ap.parse_args()
    t0 = time.time()
    if a.sport == "football":
        from movesync.io.skillcorner_football import HZ, load_match
        m = load_match(a.match_dir)
    else:
        from movesync.io.skillcorner_basketball import HZ, load_game
        m = load_game(a.match_dir)
    print(f"loaded in {time.time()-t0:.1f}s"); print(m.summary().to_string())
    out = Path(a.out) / a.sport / str(m.match_id)
    out.mkdir(parents=True, exist_ok=True)
    m.summary().to_csv(out / "segments.csv", index=False)

    base = SyncConfig(hz=HZ, window_s=2.0, cmin=0.99, smooth_s=0.0, min_speed=0.0)
    configs = [dict(window_s=w, smooth_s=s, min_speed=v)
               for w in (1.0, 2.0, 3.0, 4.0) for s in (0.0, 0.5) for v in (0.0, 0.5)]
    rows = []
    for per, seg in m.segments.items():
        t1 = time.time()
        df = scan(seg, base, {"configs": configs}, n_pairs=a.pairs, n_shifts=2, mask=seg.alive,
                  rng=np.random.default_rng(7))
        df["persistence_s"] = heading_persistence(seg, base)
        rows.append(df)
        print(f"period {per}: scan done in {time.time()-t1:.0f}s")
    scan_df = pd.concat(rows, ignore_index=True)
    scan_df.to_csv(out / "surrogate_scan.csv", index=False)
    summ = scan_df.groupby(["window_s", "smooth_s", "min_speed"])[["s_real", "s_null", "specificity", "ratio"]].mean()
    print("\nSurrogate scan (mean over periods):"); print(summ.round(4).to_string())

    cps = run_match(m, base)
    ctx = {per: standard_contexts(seg, list(m.teams)) for per, seg in m.segments.items()}
    pairs = pair_table(m, cps, base, ctx)
    pairs.to_parquet(out / "pairs_base.parquet", index=False)
    al = pairs[pairs.context == "alive"]
    print("\nS_ij by relation (ball in play, base config):")
    print(al.groupby("relation").s_ij.describe()[["count", "mean", "50%", "75%", "max"]].round(4).to_string())
    (out / "config_base.json").write_text(json.dumps(base.to_dict(), indent=1))
    print(f"\nall done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
