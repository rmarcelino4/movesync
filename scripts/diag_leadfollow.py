#!/usr/bin/env python3
"""Lead/follow inside assigned defender-attacker dyads (basketball).

If synchrony between a defender and the attacker they guard is genuine, the
attacker should lead (positive delay from the attacker's side) with a short
reaction lag; chance synchrony gives a symmetric delay distribution. Compares
assigned dyads with the other defender-attacker pairs on court, within the
`matchups` intervals, and with a circular-shift null.
Usage: python scripts/diag_leadfollow.py <game_dir> [--window 2 --cmin 0.99 --tau 2]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig, BALL_ID
from movesync.core import pairwise, headings, coupling_kernel
from movesync.io.skillcorner_basketball import HZ, load_game


def collect(cp, seg, team_of, mu, cfg, null_shift=0):
    """Per matchup interval and defender-attacker pair: sync frames, attacker-lead frames, taus."""
    sync = cp.sync(cfg.cmin); tog = cp.together
    rows = []
    pair_index = {(int(a), int(b)): k for k, (a, b) in enumerate(cp.pairs)}
    for _, r in mu[mu.period == seg.period].iterrows():
        a0, a1 = int(r.startFrame) - seg.frame0, int(r.endFrame) - seg.frame0
        if a1 - a0 < 50:
            continue
        att, dfn = int(r.offPlayerId), int(r.defPlayerId)
        att_team = team_of.get(att)
        for (i, j), k in pair_index.items():
            if BALL_ID in (i, j) or att not in (i, j):
                continue
            other = j if i == att else i
            if team_of.get(other) == att_team:
                continue
            m = sync[k, a0:a1 + 1] & tog[k, a0:a1 + 1]
            n = int(m.sum())
            if n == 0:
                continue
            tau = cp.tau[k, a0:a1 + 1][m].astype(float) / cfg.hz
            tau_att = tau if i == att else -tau            # > 0: attacker leads
            rows.append(dict(matchup_id=r.id, attacker=att, defender=other, assigned=(other == dfn),
                             sync_frames=n, att_leads=float((tau_att > 0).mean()), def_leads=float((tau_att < 0).mean()),
                             tau_mean=float(tau_att.mean()), tau_abs_median=float(np.median(np.abs(tau_att))),
                             frames=int(tog[k, a0:a1 + 1].sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game_dir"); ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--cmin", type=float, default=0.99); ap.add_argument("--tau", type=float, default=2.0)
    a = ap.parse_args()
    m = load_game(a.game_dir, verbose=False)
    cfg = SyncConfig(hz=HZ, window_s=a.window, cmin=a.cmin, tau_max_s=a.tau)
    mu = m.meta["events"]["matchups"]
    team_of = dict(zip(m.players.player_id, m.players.team_id))
    parts = []
    for per, seg in sorted(m.segments.items()):
        cp = pairwise(seg, cfg)
        parts.append(collect(cp, seg, team_of, mu, cfg))
    df = pd.concat(parts, ignore_index=True)
    w = df.sync_frames
    def summ(d, label):
        w = d.sync_frames
        print(f"{label:28s} n_pairs={len(d):6d} sync_frames={int(w.sum()):8d}  "
              f"attacker leads={np.average(d.att_leads, weights=w):.3f}  defender leads={np.average(d.def_leads, weights=w):.3f}  "
              f"mean tau(att+)={np.average(d.tau_mean, weights=w):+.3f} s  median|tau|={np.average(d.tau_abs_median, weights=w):.2f} s  "
              f"S={w.sum()/d.frames.sum():.3f}")
    summ(df[df.assigned], "assigned dyads")
    summ(df[~df.assigned], "other opponent pairs")
    # delay histogram for assigned dyads (weighted by sync frames)
    print("\nassigned dyads, share of attacker-lead by |tau| band (s):")
    d = df[df.assigned]
    for lo, hi in ((0, 0.2), (0.2, 0.6), (0.6, 1.2), (1.2, 2.1)):
        s = d[(d.tau_abs_median >= lo) & (d.tau_abs_median < hi)]
        if len(s):
            print(f"  |tau| in [{lo},{hi}): pairs={len(s):5d} attacker leads={np.average(s.att_leads, weights=s.sync_frames):.3f}")
    out = Path("outputs/marking") / str(m.match_id); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"leadfollow_w{a.window}_c{a.cmin}_t{a.tau}.csv", index=False)


if __name__ == "__main__":
    main()
