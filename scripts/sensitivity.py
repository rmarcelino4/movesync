#!/usr/bin/env python3
"""Sensitivity of the headline numbers to the detector parameters.

Grid over window T (1, 2, 3 s), threshold C_MIN (0.98, 0.99, 0.995) and delay
range tau_max (1, 2, 4 s). For each configuration:
  football  (5 matches with the most repeated players, all periods): role
            asymmetry = mean lead share of centre backs minus strikers vs
            teammates; within-match split-half r of the player lead share;
  basketball (3 games): attacker-vs-assigned-defender lead share.
Usage: python scripts/sensitivity.py [--n-football 6 --n-basketball 3]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig, BALL_ID
from movesync.core import pairwise, pair_scores
from movesync.io.skillcorner_football import ROLE_GROUPS as GROUP, season_role_groups as season_roles

import os
DATA_F = Path(os.environ.get("SKILLCORNER_FOOTBALL", Path(__file__).resolve().parents[2] / "opendata-master" / "data"))
DATA_B = Path(os.environ.get("SKILLCORNER_BASKETBALL", Path(__file__).resolve().parents[2] / "opendata-basketball-main" / "data"))
GRID = [dict(window_s=w, cmin=c, tau_max_s=t) for w in (1.0, 2.0, 3.0) for c in (0.98, 0.99, 0.995) for t in (1.0, 2.0, 4.0)]


def football_stats(matches, cfgs):
    from movesync.io.skillcorner_football import HZ, load_match
    fallback = season_roles(DATA_F / "aggregates" / "aus1league_physicalaggregates_20242025.csv")
    out = {k: [] for k in range(len(cfgs))}
    for d in matches:
        m = load_match(d, verbose=False)
        team_of = dict(zip(m.players.player_id, m.players.team_id))
        role_of = {int(r.player_id): (GROUP.get(r.role) or fallback.get(int(r.player_id), "?")) for r in m.players.itertuples()}
        for ci, over in enumerate(cfgs):
            cfg = SyncConfig(hz=HZ).replace(**over)
            acc = {}
            for per, seg in m.segments.items():
                cp = pairwise(seg, cfg); sc = pair_scores(cp, cfg, seg.alive)
                for k, (i, j) in enumerate(cp.pairs):
                    i, j = int(i), int(j)
                    if BALL_ID in (i, j) or team_of.get(i) != team_of.get(j):
                        continue
                    for f, l, fo in ((i, sc["lead_i_frames"][k], sc["lead_j_frames"][k]), (j, sc["lead_j_frames"][k], sc["lead_i_frames"][k])):
                        v = acc.setdefault((f, per), np.zeros(2)); v += [l, fo]
            rows = [dict(match=m.match_id, player=f, period=per, role=role_of.get(f, "?"), ls=v[0] / v.sum())
                    for (f, per), v in acc.items() if v.sum() >= 100]
            out[ci].append(pd.DataFrame(rows))
    res = []
    for ci, over in enumerate(cfgs):
        df = pd.concat(out[ci])
        full = df.groupby(["match", "player", "role"]).ls.mean().reset_index()
        cb, st = full[full.role == "CB"].ls.mean(), full[full.role == "ST"].ls.mean()
        piv = df.pivot_table(index=["match", "player"], columns="period", values="ls").dropna()
        r = np.corrcoef(piv[1], piv[2])[0, 1] if len(piv) > 10 else np.nan
        res.append(dict(**over, cb_minus_st=cb - st, cb=cb, st=st, splithalf_r=r, n_player_matches=len(full)))
    return pd.DataFrame(res)


def basketball_stats(games, cfgs):
    from movesync.io.skillcorner_basketball import HZ, load_game
    res = {ci: np.zeros(2) for ci in range(len(cfgs))}
    for d in games:
        m = load_game(d, verbose=False)
        mu = m.meta["events"]["matchups"]
        for ci, over in enumerate(cfgs):
            cfg = SyncConfig(hz=HZ).replace(**over)
            for per, seg in m.segments.items():
                cp = pairwise(seg, cfg); sync = cp.sync(cfg.cmin) & cp.together
                idx = {(int(i), int(j)): k for k, (i, j) in enumerate(cp.pairs)}
                for r in mu[mu.period == per].itertuples():
                    a, b = int(r.offPlayerId), int(r.defPlayerId); key = (min(a, b), max(a, b))
                    k = idx.get(key)
                    if k is None:
                        continue
                    a0, a1 = max(int(r.startFrame) - seg.frame0, 0), min(int(r.endFrame) - seg.frame0, seg.n_frames - 1)
                    msk = sync[k, a0:a1 + 1]
                    tau = cp.tau[k, a0:a1 + 1][msk]
                    if key[0] != a:
                        tau = -tau
                    res[ci] += [(tau > 0).sum(), (tau < 0).sum()]
    return pd.DataFrame([dict(**over, attacker_leads=res[ci][0] / res[ci].sum()) for ci, over in enumerate(cfgs)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-football", type=int, default=6); ap.add_argument("--n-basketball", type=int, default=3)
    ap.add_argument("--include-extrapolated", action="store_true", help="base configuration only, with require_detected=False")
    a = ap.parse_args()
    grid = GRID if not a.include_extrapolated else [dict(window_s=2.0, cmin=0.99, tau_max_s=2.0, require_detected=False),
                                                    dict(window_s=2.0, cmin=0.99, tau_max_s=2.0, require_detected=True)]
    t0 = time.time()
    fm = sorted(d for d in (DATA_F / "matches").glob("*") if d.is_dir() and not d.name.startswith("."))[: a.n_football]
    bg = sorted(d for d in (DATA_B / "matches").glob("*") if d.is_dir() and not d.name.startswith("."))[: a.n_basketball]
    f = football_stats(fm, grid); print(f"football done ({time.time()-t0:.0f}s)")
    b = basketball_stats(bg, grid); print(f"basketball done ({time.time()-t0:.0f}s)")
    keys = [k for k in ("window_s", "cmin", "tau_max_s", "require_detected") if k in f]
    df = f.merge(b, on=keys)
    out = Path("outputs/analysis"); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / ("sensitivity_extrapolated.csv" if a.include_extrapolated else "sensitivity.csv"), index=False)
    pd.set_option("display.width", 200); print(df.round(3).to_string(index=False))
    print("\nranges: cb_minus_st", df.cb_minus_st.min().round(3), df.cb_minus_st.max().round(3),
          "| splithalf_r", df.splithalf_r.min().round(3), df.splithalf_r.max().round(3),
          "| attacker_leads", df.attacker_leads.min().round(3), df.attacker_leads.max().round(3))


if __name__ == "__main__":
    main()
