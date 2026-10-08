#!/usr/bin/env python3
"""Basketball: does the ball handler move the others?

Using `touches` (who has the ball, frame intervals) and the frame-level
coupling of one game: inside each touch, lead share of the ball handler vs
each teammate and vs each defender; also screener vs handler inside `picks`
(a 2 s window around the pick frame). Chance = 0.5.
Usage: python scripts/explore_basketball_ball.py <game_dir>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from movesync import SyncConfig, BALL_ID
from movesync.core import pairwise
from movesync.io.skillcorner_basketball import HZ, load_game


def lead_stats(cp, k, a0, a1, focal_is_i):
    m = cp.sync(0.99)[k, a0:a1 + 1] & cp.together[k, a0:a1 + 1]
    n = int(m.sum())
    if n == 0:
        return n, np.nan, np.nan
    tau = cp.tau[k, a0:a1 + 1][m].astype(float) / HZ
    tau = tau if focal_is_i else -tau
    return n, float((tau > 0).mean()), float(tau.mean())


def main():
    m = load_game(sys.argv[1], verbose=False)
    cfg = SyncConfig(hz=HZ, window_s=2.0, cmin=0.99, tau_max_s=2.0)
    ev = m.meta["events"]; touches, picks = ev["touches"], ev["picks"]
    team_of = dict(zip(m.players.player_id, m.players.team_id))
    rows, prow = [], []
    for per, seg in sorted(m.segments.items()):
        cp = pairwise(seg, cfg)
        idx = {(int(i), int(j)): k for k, (i, j) in enumerate(cp.pairs)}
        for _, t in touches[touches.period == per].iterrows():
            a0, a1 = int(t.startFrame) - seg.frame0, int(t.endFrame) - seg.frame0
            if a1 - a0 < int(1.0 * HZ):
                continue
            h = int(t.playerId)
            for (i, j), k in idx.items():
                if h not in (i, j) or BALL_ID in (i, j):
                    continue
                o = j if i == h else i
                n, hl, tm = lead_stats(cp, k, a0, a1, i == h)
                if n:
                    rows.append(dict(period=per, touch=t.id, handler=h, other=o, teammate=team_of.get(o) == team_of.get(h),
                                     is_defender=(o == t.defenderId) if pd.notna(t.defenderId) else False,
                                     sync=n, handler_leads=hl, tau_mean=tm, dribbles=t.numDribbles))
        for _, p in picks[picks.period == per].iterrows():
            f = int(p.frame) - seg.frame0; a0, a1 = max(f - int(1.5 * HZ), 0), min(f + int(1.5 * HZ), seg.n_frames - 1)
            bh, sc = int(p.ballhandlerId), int(p.screenerId)
            key = (min(bh, sc), max(bh, sc))
            if key in idx:
                n, hl, tm = lead_stats(cp, idx[key], a0, a1, key[0] == bh)
                if n:
                    prow.append(dict(period=per, pick=p.id, sync=n, handler_leads_screener=hl, tau_mean=tm, bhr_def=p.bhrDefType, scr_def=p.scrDefType))
    df = pd.DataFrame(rows)
    def summ(d, label):
        w = d.sync
        print(f"{label:40s} n={len(d):5d} sync={int(w.sum()):6d}  handler leads={np.average(d.handler_leads, weights=w):.3f}  mean tau(handler+)={np.average(d.tau_mean, weights=w):+.3f} s")
    summ(df[df.teammate], "handler vs teammates")
    summ(df[~df.teammate & ~df.is_defender], "handler vs other defenders")
    summ(df[df.is_defender], "handler vs own defender")
    summ(df[df.teammate & (df.dribbles >= 2)], "handler (>=2 dribbles) vs teammates")
    summ(df[df.teammate & (df.dribbles == 0)], "handler (no dribble) vs teammates")
    if prow:
        pdf = pd.DataFrame(prow)
        print(f"\npicks: n={len(pdf)} sync={int(pdf.sync.sum())}  handler leads screener={np.average(pdf.handler_leads_screener, weights=pdf.sync):.3f}  mean tau(handler+)={np.average(pdf.tau_mean, weights=pdf.sync):+.3f} s")
    out = Path("outputs/explore/basketball"); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"handler_lead_{m.match_id}.csv", index=False)


if __name__ == "__main__":
    main()
