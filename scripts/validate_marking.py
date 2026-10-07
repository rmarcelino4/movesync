#!/usr/bin/env python3
"""Basketball: can movement synchrony recover who is guarding whom?

Ground truth: SkillCorner `matchups` (defender -> attacker, frame intervals).
For every matchup interval long enough, the inferred defender of that
attacker is the one with (a) the highest synchrony share S, (b) the highest
mean directional correlation, (c) the smallest mean distance (proximity
baseline). Reports accuracy per criterion, by interval length and by whether
the assigned defender was also the nearest.

Usage: python scripts/validate_marking.py <game_dir> [--window 2 --cmin 0.99 --tau 2 --min-speed 0]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig
from movesync.core import pairwise
from movesync.io.skillcorner_basketball import HZ, load_game
from movesync.marking import score_against_matchups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game_dir"); ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--cmin", type=float, default=0.99); ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--min-speed", type=float, default=0.0); ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--min-frames", type=int, default=50); ap.add_argument("--out", default="outputs/marking")
    a = ap.parse_args()
    t0 = time.time()
    m = load_game(a.game_dir)
    cfg = SyncConfig(hz=HZ, window_s=a.window, cmin=a.cmin, tau_max_s=a.tau, min_speed=a.min_speed, smooth_s=a.smooth)
    mu = m.meta["events"]["matchups"]
    team_of = dict(zip(m.players.player_id, m.players.team_id))
    teams = sorted(m.teams)
    rows = []
    for per, seg in sorted(m.segments.items()):
        cp = pairwise(seg, cfg)
        for att, dfn in ((teams[0], teams[1]), (teams[1], teams[0])):
            r = score_against_matchups(cp, seg, team_of, mu, att, dfn, cfg, min_frames=a.min_frames)
            if len(r):
                r["att_team"] = att
                rows.append(r)
        print(f"period {per} done ({time.time()-t0:.0f}s)")
    df = pd.concat(rows, ignore_index=True)
    df["seconds"] = (df.end_frame - df.start_frame) / HZ
    df["assigned_is_nearest"] = df.by_dist == df.assigned
    out = Path(a.out) / str(m.match_id); out.mkdir(parents=True, exist_ok=True)
    tag = f"w{a.window}_c{a.cmin}_t{a.tau}_v{a.min_speed}_s{a.smooth}"
    df.to_csv(out / f"matchup_validation_{tag}.csv", index=False)
    n = len(df)
    print(f"\n{n} matchup intervals >= {a.min_frames/HZ:.0f} s  (config {tag})")
    print(f"accuracy  by synchrony share S : {df.correct_sync.mean():.3f}")
    print(f"accuracy  by mean correlation  : {df.correct_c.mean():.3f}")
    print(f"accuracy  by proximity         : {df.correct_dist.mean():.3f}")
    print(f"chance (1 / n_defenders)       : {(1/df.n_defenders).mean():.3f}")
    print("\nby interval length (s):")
    df["len_bin"] = pd.cut(df.seconds, [0, 4, 8, 16, 1e9], labels=["2-4", "4-8", "8-16", ">16"])
    print(df.groupby("len_bin", observed=True)[["correct_sync", "correct_c", "correct_dist"]].mean().round(3).join(df.groupby("len_bin", observed=True).size().rename("n")).to_string())
    print("\nwhen the assigned defender is NOT the nearest (the informative cases):")
    sub = df[~df.assigned_is_nearest]
    print(f"  n={len(sub)}  sync {sub.correct_sync.mean():.3f}  mean_c {sub.correct_c.mean():.3f}  proximity 0.000")
    print("\nS of assigned vs best other defender: median", round(df.s_assigned.median(), 3), "vs", round(df.s_best.median(), 3))


if __name__ == "__main__":
    main()
