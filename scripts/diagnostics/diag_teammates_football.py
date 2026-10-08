#!/usr/bin/env python3
"""Football: teammate synchrony of the DEFENDING team by phase and role.

Within each phase of play (>= min_s s), for teammate pairs of the team out of
possession vs the team in possession: synchrony share S, and (role-ordered)
lead share. Also the circular-shift null for the defending-team pairs per
phase type, to report chance-corrected S.
Usage: python scripts/diag_teammates_football.py <match_dir>
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from movesync import SyncConfig, BALL_ID
from movesync.core import pairwise, headings, coupling_kernel
from movesync.io.skillcorner_football import HZ, load_match

GROUP = {"GK": "GK", "LCB": "CB", "RCB": "CB", "CB": "CB", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
         "LDM": "DM", "RDM": "DM", "DM": "DM", "CDM": "DM", "LCM": "CM", "RCM": "CM", "CM": "CM", "AM": "AM", "CAM": "AM",
         "LM": "WM", "RM": "WM", "LW": "W", "RW": "W", "CF": "ST", "ST": "ST", "LF": "ST", "RF": "ST"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("match_dir"); ap.add_argument("--min-s", type=float, default=5.0)
    a = ap.parse_args()
    m = load_match(a.match_dir, verbose=False)
    cfg = SyncConfig(hz=HZ, window_s=2.0, cmin=0.99, tau_max_s=2.0)
    team_of = dict(zip(m.players.player_id, m.players.team_id))
    role_of = {int(r.player_id): GROUP.get(r.role, r.role) for r in m.players.itertuples()}
    rows = []
    for per, seg in sorted(m.segments.items()):
        cp = pairwise(seg, cfg); sync, tog = cp.sync(cfg.cmin), cp.together
        # null: shifted copy of the whole segment (same pairs)
        rng = np.random.default_rng(per)
        rows_idx = np.where(seg.ids != BALL_ID)[0]
        ux, uy, valid = headings(seg.x[rows_idx], seg.y[rows_idx], HZ, 0, 0.0, seg.detected[rows_idx])
        sh = rng.integers(int(300 * HZ), seg.n_frames - int(300 * HZ))
        j = cp.pair_rows[:, 1]
        ux2, uy2, v2 = ux.copy(), uy.copy(), valid.copy()
        for arr, src in ((ux2, ux), (uy2, uy), (v2, valid)):
            arr[np.unique(j)] = np.roll(src[np.unique(j)], sh, axis=1)
        c2, t2, d2 = coupling_kernel(ux2, uy2, v2, cp.pair_rows, cfg)
        sync_null = d2 & (c2 >= cfg.cmin)
        for _, r in seg.extra["phases"].iterrows():
            a0, a1 = int(r.frame_start) - seg.frame0, int(r.frame_end) - seg.frame0
            if (a1 - a0) < a.min_s * HZ:
                continue
            att_team = int(r.team_in_possession_id)
            for k, (i, jj) in enumerate(cp.pairs):
                i, jj = int(i), int(jj)
                if BALL_ID in (i, jj) or team_of.get(i) != team_of.get(jj):
                    continue
                t = tog[k, a0:a1 + 1]
                if t.sum() < 0.5 * (a1 - a0):
                    continue
                msk = sync[k, a0:a1 + 1] & t
                n = int(msk.sum())
                tau = cp.tau[k, a0:a1 + 1][msk].astype(float) / HZ
                ri, rj = role_of.get(i, "?"), role_of.get(jj, "?")
                rows.append(dict(period=per, phase=r.team_out_of_possession_phase_type, defending=team_of.get(i) != att_team,
                                 role_i=ri, role_j=rj, sync=n, null=int((sync_null[k, a0:a1 + 1] & t).sum()),
                                 frames=int(t.sum()), i_leads=int((tau > 0).sum()), j_leads=int((tau < 0).sum())))
    df = pd.DataFrame(rows)
    g = df.groupby(["defending", "phase"]).agg(sync=("sync", "sum"), null=("null", "sum"), frames=("frames", "sum"))
    g["S"] = g.sync / g.frames; g["S_null"] = g.null / g.frames; g["excess"] = g.S - g.S_null; g["ratio"] = g.S / g.S_null
    pd.set_option("display.width", 200)
    print("teammate synchrony by side and defensive phase (S, chance-corrected):")
    print(g[g.frames > 5000].round(3).to_string())
    # role-pair lead share for defending team, pooled over phases
    d = df[df.defending].copy()
    d["pair"] = [tuple(sorted(p)) for p in zip(d.role_i, d.role_j)]
    # orient leads so that lead_first refers to the alphabetically first role
    d["lead_first"] = np.where(d.role_i <= d.role_j, d.i_leads, d.j_leads)
    d["lead_second"] = np.where(d.role_i <= d.role_j, d.j_leads, d.i_leads)
    rp = d.groupby("pair").agg(sync=("sync", "sum"), frames=("frames", "sum"), lead_first=("lead_first", "sum"), lead_second=("lead_second", "sum"))
    rp["S"] = rp.sync / rp.frames; rp["first_leads"] = rp.lead_first / (rp.lead_first + rp.lead_second)
    print("\ndefending-team role pairs (S and share led by the first-named role):")
    print(rp[rp.sync > 1500].sort_values("S", ascending=False).round(3).to_string())
    out = Path("outputs/marking") / "football" / str(m.match_id); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "teammates_by_phase.csv", index=False)


if __name__ == "__main__":
    main()
