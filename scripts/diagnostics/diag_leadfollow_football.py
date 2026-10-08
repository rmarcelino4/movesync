#!/usr/bin/env python3
"""Football analogue of the lead/follow test, without marking labels.

Within each phase of play (ball in play, >= min_s seconds), every player of
the team in possession is paired with the nearest opponent by mean distance
(a proximity proxy of marking, which in basketball recovered 92% of the
assigned matchups). Inside the synchronous frames of those dyads, does the
attacker lead the defender? Compared with the other opponent pairs and split
by defensive phase type.
Usage: python scripts/diag_leadfollow_football.py <match_dir> [--window 2 --cmin 0.99 --tau 2 --min-s 5]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from movesync import SyncConfig, BALL_ID
from movesync.core import pairwise
from movesync.io.skillcorner_football import HZ, load_match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("match_dir"); ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--cmin", type=float, default=0.99); ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--min-s", type=float, default=5.0)
    a = ap.parse_args()
    m = load_match(a.match_dir, verbose=False)
    cfg = SyncConfig(hz=HZ, window_s=a.window, cmin=a.cmin, tau_max_s=a.tau)
    team_of = dict(zip(m.players.player_id, m.players.team_id))
    rows = []
    for per, seg in sorted(m.segments.items()):
        cp = pairwise(seg, cfg)
        sync, tog, dist = cp.sync(cfg.cmin), cp.together, cp.distance
        ph = seg.extra["phases"]
        for _, r in ph.iterrows():
            a0, a1 = int(r.frame_start) - seg.frame0, int(r.frame_end) - seg.frame0
            if (a1 - a0) < a.min_s * HZ:
                continue
            att_team = int(r.team_in_possession_id)
            # opponent pairs with their mean distance in the phase
            cand = []
            for k, (i, j) in enumerate(cp.pairs):
                i, j = int(i), int(j)
                if BALL_ID in (i, j) or team_of.get(i) == team_of.get(j):
                    continue
                t = tog[k, a0:a1 + 1]
                if t.sum() < 0.5 * (a1 - a0):
                    continue
                att, dfn = (i, j) if team_of.get(i) == att_team else (j, i)
                cand.append((att, dfn, k, float(np.nanmean(dist[k, a0:a1 + 1][t])), att == i))
            if not cand:
                continue
            cd = pd.DataFrame(cand, columns=["att", "dfn", "k", "mdist", "att_is_i"])
            nearest = cd.loc[cd.groupby("att").mdist.idxmin(), ["att", "dfn"]]
            near_set = set(map(tuple, nearest.to_numpy()))
            for att, dfn, k, mdist, att_is_i in cand:
                msk = sync[k, a0:a1 + 1] & tog[k, a0:a1 + 1]
                n = int(msk.sum())
                if n == 0:
                    continue
                tau = cp.tau[k, a0:a1 + 1][msk].astype(float) / HZ
                tau_att = tau if att_is_i else -tau
                rows.append(dict(period=per, phase=r.team_out_of_possession_phase_type, att=att, dfn=dfn,
                                 nearest=(att, dfn) in near_set, mdist=mdist, sync_frames=n,
                                 frames=int(tog[k, a0:a1 + 1].sum()),
                                 att_leads=float((tau_att > 0).mean()), def_leads=float((tau_att < 0).mean()),
                                 tau_mean=float(tau_att.mean())))
    df = pd.DataFrame(rows)
    def summ(d, label):
        w = d.sync_frames
        print(f"{label:34s} pairs={len(d):6d} sync={int(w.sum()):7d}  att leads={np.average(d.att_leads, weights=w):.3f}  "
              f"def leads={np.average(d.def_leads, weights=w):.3f}  mean tau(att+)={np.average(d.tau_mean, weights=w):+.3f} s  "
              f"S={w.sum()/d.frames.sum():.3f}  mdist={np.average(d.mdist, weights=w):.1f} m")
    summ(df[df.nearest], "nearest-opponent dyads")
    summ(df[~df.nearest], "other opponent pairs")
    print("\nnearest-opponent dyads by defensive phase:")
    for ph_name, d in df[df.nearest].groupby("phase"):
        if d.sync_frames.sum() > 200:
            summ(d, f"  {ph_name}")
    print("\nnearest dyads by distance band:")
    for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 99)):
        d = df[df.nearest & (df.mdist >= lo) & (df.mdist < hi)]
        if len(d):
            summ(d, f"  {lo}-{hi} m")
    out = Path("outputs/marking") / "football" / str(m.match_id); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"leadfollow_w{a.window}_c{a.cmin}_t{a.tau}.csv", index=False)


if __name__ == "__main__":
    main()
