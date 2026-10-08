#!/usr/bin/env python3
"""Basketball: who moves whom, across the 10 ACB games (frame-level).

Dyads with a known relationship from the Game Intelligence tables:
  * matchups      : attacker vs the defender assigned to them;
  * touches       : ball handler vs own defender, vs teammates, vs other defenders;
                    split by catch (no dribble) vs dribbling touches;
  * picks         : ball handler vs screener in a +-1.5 s window around the pick;
  * drives        : driver vs their defender during the drive;
  * closeouts     : ball handler vs the closing defender during the closeout.
For each dyad class and run-length filter (all runs / >= 1 s / >= 2 s): share of
synchronous frames in which the first-named agent leads (chance 0.5), mean
signed delay, with a bootstrap CI clustered by game.
Usage: python scripts/analysis_basketball.py <matches_root> [--out outputs/analysis/basketball]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig, BALL_ID
from movesync.core import pairwise, run_lengths
from movesync.io.skillcorner_basketball import HZ, load_game

RUNS = {"r0": 0, "r1": int(1 * HZ), "r2": int(2 * HZ)}


def _ok(*vals):
    return all(v is not None and not (isinstance(v, float) and np.isnan(v)) for v in vals)


def dyad_rows(cp, seg, idx, a, b, f0, f1, label, extra, runs, sync):
    """Rows for agent a (first-named) vs b in frames [f0, f1] of this segment."""
    if not _ok(a, b, f0, f1):
        return []
    a, b, f0, f1 = int(a), int(b), int(f0), int(f1)
    key = (min(a, b), max(a, b))
    k = idx.get(key)
    if k is None:
        return []
    a0, a1 = max(f0 - seg.frame0, 0), min(f1 - seg.frame0, seg.n_frames - 1)
    if a1 <= a0:
        return []
    out = []
    for tag, mr in RUNS.items():
        m = sync[k, a0:a1 + 1]
        if mr > 1:
            m = m & (runs[k, a0:a1 + 1] >= mr)
        n = int(m.sum())
        if n == 0:
            continue
        tau = cp.tau[k, a0:a1 + 1][m].astype(float) / HZ
        if key[0] != a:
            tau = -tau
        out.append(dict(label=label, run=tag, sync=n, a_leads=int((tau > 0).sum()), b_leads=int((tau < 0).sum()),
                        tau_sum=float(tau.sum()), **extra))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--out", default="outputs/analysis/basketball")
    a = ap.parse_args()
    cfg = SyncConfig(hz=HZ, window_s=2.0, cmin=0.99, tau_max_s=2.0)
    rows = []
    t0 = time.time()
    for gdir in sorted(Path(a.root).glob("*")):
        if not gdir.is_dir() or gdir.name.startswith("."):
            continue
        if not (gdir / f"{gdir.name}_tracking_data.jsonl.gz").exists():
            continue
        m = load_game(gdir, verbose=False)
        ev = m.meta["events"]
        team_of = dict(zip(m.players.player_id, m.players.team_id))
        for per, seg in sorted(m.segments.items()):
            cp = pairwise(seg, cfg)
            sync = cp.sync(cfg.cmin) & cp.together
            runs = run_lengths(sync)
            idx = {(int(i), int(j)): k for k, (i, j) in enumerate(cp.pairs)}
            g = dict(game=m.match_id, period=per)
            for r in ev["matchups"][ev["matchups"].period == per].itertuples():
                rows += dyad_rows(cp, seg, idx, r.offPlayerId, r.defPlayerId, r.startFrame, r.endFrame,
                                  "attacker vs assigned defender", g, runs, sync)
            for r in ev["touches"][ev["touches"].period == per].itertuples():
                if r.endFrame - r.startFrame < HZ:
                    continue
                h = int(r.playerId); kind = "catch" if (r.numDribbles or 0) == 0 else "dribble"
                for pid in cp.ids:
                    pid = int(pid)
                    if pid in (h, BALL_ID):
                        continue
                    if team_of.get(pid) == team_of.get(h):
                        lab = "ball handler vs teammate"
                    elif pd.notna(r.defenderId) and pid == r.defenderId:
                        lab = "ball handler vs own defender"
                    else:
                        lab = "ball handler vs other defender"
                    rows += dyad_rows(cp, seg, idx, h, pid, r.startFrame, r.endFrame, lab, dict(g, kind=kind), runs, sync)
            for r in ev["picks"][ev["picks"].period == per].itertuples():
                f = int(r.frame)
                rows += dyad_rows(cp, seg, idx, r.ballhandlerId, r.screenerId, f - int(1.5 * HZ), f + int(1.5 * HZ),
                                  "ball handler vs screener (pick)", g, runs, sync)
                if True:
                    rows += dyad_rows(cp, seg, idx, r.screenerId, r.screenerDefId, f - int(1.5 * HZ), f + int(1.5 * HZ),
                                      "screener vs screener's defender (pick)", g, runs, sync)
            for r in ev["drives"][ev["drives"].period == per].itertuples():
                if True:
                    rows += dyad_rows(cp, seg, idx, r.ballhandlerId, r.ballhandlerDefId, r.startFrame, r.endFrame,
                                      "driver vs own defender (drive)", g, runs, sync)
            for r in ev["closeouts"][ev["closeouts"].period == per].itertuples():
                if True:
                    rows += dyad_rows(cp, seg, idx, r.ballhandlerId, r.ballhandlerDefId, r.startFrame, r.endFrame,
                                      "ball handler vs closing defender (closeout)", g, runs, sync)
        print(f"game {m.match_id} done ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "dyad_rows.csv", index=False)

    # summary with game-clustered bootstrap CI
    rng = np.random.default_rng(3)
    def summarise(d):
        games = d.game.unique()
        def stat(s):
            den = s.a_leads.sum() + s.b_leads.sum()
            return s.a_leads.sum() / den if den else np.nan, s.tau_sum.sum() / s.sync.sum()
        est = stat(d)
        boots = []
        for _ in range(1000):
            pick = rng.choice(games, len(games), replace=True)
            boots.append(stat(pd.concat([d[d.game == gm] for gm in pick]))[0])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        return pd.Series(dict(n_dyads=len(d), n_games=len(games), sync_frames=int(d.sync.sum()), a_leads=est[0],
                              ci_low=lo, ci_high=hi, mean_tau_s=est[1]))
    keys = ["label", "run"] + (["kind"] if "kind" in df else [])
    df["kind"] = df.get("kind", pd.Series(index=df.index, dtype=object)).fillna("")
    summ = df.groupby(["label", "kind", "run"]).apply(summarise, include_groups=False).reset_index()
    summ.to_csv(out / "dyad_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ[summ.run == "r2"].round(3).to_string(index=False))
    print("\n(all runs, r0):"); print(summ[summ.run == "r0"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
