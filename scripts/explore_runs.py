#!/usr/bin/env python3
"""Does the lead/follow asymmetry sharpen when we keep only long synchronous
runs (likely genuine) instead of every synchronous frame (chance-diluted)?

One football match, teammate pairs of the defending team (opponent in
possession, ball in play): lead share of the first-named role by run length
class, plus mean |tau| by role pair.
Usage: python scripts/explore_runs.py <match_dir>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig, BALL_ID
from movesync.core import pairwise
from movesync.io.skillcorner_football import HZ, load_match
from explore_leadership import GROUP


def runs_of(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.where(d == 1)[0], np.where(d == -1)[0]


def main():
    m = load_match(sys.argv[1], verbose=False)
    cfg = SyncConfig(hz=HZ, window_s=2.0, cmin=0.99, tau_max_s=2.0)
    team_of = dict(zip(m.players.player_id, m.players.team_id))
    role_of = {int(r.player_id): GROUP.get(r.role, "?") for r in m.players.itertuples()}
    rows = []
    for per, seg in sorted(m.segments.items()):
        cp = pairwise(seg, cfg); sync = cp.sync(cfg.cmin) & cp.together & seg.alive[None, :]
        for k, (i, j) in enumerate(cp.pairs):
            i, j = int(i), int(j)
            if BALL_ID in (i, j) or team_of.get(i) != team_of.get(j):
                continue
            defending = sync[k] & (seg.possession != team_of[i]) & (seg.possession >= 0)
            s, e = runs_of(defending)
            for a, b in zip(s, e):
                tau = cp.tau[k, a:b].astype(float) / HZ
                ri, rj = role_of.get(i, "?"), role_of.get(j, "?")
                first_is_i = ri <= rj
                t = tau if first_is_i else -tau
                rows.append(dict(period=per, pair=f"{min(ri, rj)}-{max(ri, rj)}", length_s=(b - a) / HZ,
                                 n=b - a, first_leads=int((t > 0).sum()), second_leads=int((t < 0).sum()),
                                 abs_tau=float(np.abs(tau).mean()), cmax=float(cp.cmax[k, a:b].mean())))
    df = pd.DataFrame(rows)
    df["cls"] = pd.cut(df.length_s, [0, 0.5, 1, 2, 4, 1e9], labels=["<0.5s", "0.5-1s", "1-2s", "2-4s", ">4s"])
    pd.set_option("display.width", 200)
    print("share of synchronous frames by run length (defending teammates):")
    g = df.groupby("cls", observed=True).agg(runs=("n", "size"), frames=("n", "sum"), abs_tau=("abs_tau", "mean"), cmax=("cmax", "mean"))
    g["frame_share"] = g.frames / g.frames.sum(); print(g.round(3).to_string())
    print("\nlead share of first-named role, by pair and run-length class (frames-weighted):")
    tab = {}
    for (pair, cls), d in df.groupby(["pair", "cls"], observed=True):
        tot = d.first_leads.sum() + d.second_leads.sum()
        if tot >= 150:
            tab[(pair, cls)] = d.first_leads.sum() / tot
    t = pd.Series(tab).unstack(level=1)
    allp = df.groupby("pair").apply(lambda d: d.first_leads.sum() / max(1, d.first_leads.sum() + d.second_leads.sum()), include_groups=False)
    t["all"] = allp
    t["frames"] = df.groupby("pair").n.sum()
    print(t[t.frames > 3000].sort_values("all").round(3).to_string())
    print("\nmean |tau| (s) by pair:"); print(df.groupby("pair").apply(lambda d: np.average(d.abs_tau, weights=d.n), include_groups=False)[t.frames > 3000].round(2).sort_values().to_string())


if __name__ == "__main__":
    main()
