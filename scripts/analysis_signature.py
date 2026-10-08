#!/usr/bin/env python3
"""Football: the individual leadership signature.

Profile per player-match (ball in play, all synchronous runs by default):
  lead|team, lead|opp               lead share vs teammates / opponents
  lead|team_off, lead|team_def      vs teammates in own / opponent possession
  lead|opp_off, lead|opp_def        vs opponents in own / opponent possession
  s|team, s|opp                     mean synchrony share (for contrast: weakly specific)
Analyses:
  1. ICC(2,1) per dimension, 3 appearances, bootstrap CI (players);
  2. ICC of the teammate lead share as a function of appearances used (2..5);
  3. identifiability: gallery = appearance 1, query = appearance 2; z-score
     within appearance; nearest neighbour (euclidean over the lead
     dimensions); top-1 / top-5 / median rank vs chance;
  4. within- vs between-player correlation of the profile.
Usage: python scripts/analysis_signature.py [--run r0] [--out outputs/analysis/football]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from movesync.leadership import player_profile, icc21
from analysis_football import load_all

LEAD_DIMS = ["lead|team", "lead|opp", "lead|team_off", "lead|team_def", "lead|opp_off", "lead|opp_def"]


def profiles(pairs, run):
    base = player_profile(pairs, "alive", run)
    teams = sorted(set(pairs.team_i[pairs.team_i >= 0]))
    off, deff = [], []
    for t in teams:
        p = player_profile(pairs, f"poss_{t}", run, min_sync=50)
        off.append(p[p.team_id == t]); deff.append(p[p.team_id != t])
    off, deff = pd.concat(off), pd.concat(deff)

    def piv(df, tag):
        d = df.pivot_table(index=["match_id", "player_id"], columns="partners", values="lead_share")
        d.columns = [f"lead|{'team' if c == 'teammates' else 'opp'}{tag}" for c in d.columns]
        return d
    meta = base.groupby(["match_id", "player_id"]).agg(name=("name", "first"), team_id=("team_id", "first"))
    prof = meta.join(piv(base, "")).join(piv(off, "_off")).join(piv(deff, "_def"))
    pa = pairs[(pairs.context == "alive") & (pairs.relation != "ball")]
    both = pd.concat([pa.rename(columns={"id_i": "player_id"})[["match_id", "player_id", "relation", "s_ij"]],
                      pa.rename(columns={"id_j": "player_id"})[["match_id", "player_id", "relation", "s_ij"]]])
    sdf = both.groupby(["match_id", "player_id", "relation"]).s_ij.mean().unstack("relation")
    sdf.columns = [f"s|{'team' if c == 'teammates' else 'opp'}" for c in sdf.columns]
    prof = prof.join(sdf).reset_index()
    prof["appearance"] = prof.groupby("player_id").match_id.rank(method="first").astype(int)
    return prof


def icc_ci(mat, n_boot=2000, seed=1):
    rng = np.random.default_rng(seed)
    b = [icc21(mat[rng.integers(0, len(mat), len(mat))]) for _ in range(n_boot)]
    return icc21(mat), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def complete(prof, col, n_app):
    p = prof[prof.appearance <= n_app][["player_id", "appearance", col]].dropna()
    c = p.groupby("player_id").size()
    p = p[p.player_id.isin(c[c == n_app].index)]
    return p.pivot(index="player_id", columns="appearance", values=col).to_numpy(float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="r0"); ap.add_argument("--out", default="outputs/analysis/football")
    ap.add_argument("--root", default="outputs/football"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    pairs, roles, teams = load_all(Path(a.root))
    prof = profiles(pairs, a.run)
    prof["role"] = prof.player_id.map(roles).fillna("?")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    prof.to_csv(out / f"signature_profiles_{a.run}{a.tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(prof)} player-matches, {prof.player_id.nunique()} players; >=3 appearances: {(prof.groupby('player_id').appearance.max()>=3).sum()}")

    rows = []
    for col in LEAD_DIMS + ["s|team", "s|opp"]:
        mat = complete(prof, col, 3)
        if len(mat) >= 10:
            icc, lo, hi = icc_ci(mat)
            rows.append(dict(dimension=col, n_players=len(mat), icc=icc, ci_low=lo, ci_high=hi,
                             between_sd=mat.mean(1).std(ddof=1), within_sd=np.sqrt(mat.var(1, ddof=1).mean())))
    icc_df = pd.DataFrame(rows); icc_df.to_csv(out / f"signature_icc_{a.run}{a.tag}.csv", index=False)
    print("\nICC(2,1) per dimension, 3 appearances:"); print(icc_df.round(3).to_string(index=False))

    rows = []
    for k in (2, 3, 4, 5):
        mat = complete(prof, "lead|team", k)
        if len(mat) >= 10:
            icc, lo, hi = icc_ci(mat)
            rows.append(dict(appearances=k, n_players=len(mat), icc=icc, ci_low=lo, ci_high=hi))
    k_df = pd.DataFrame(rows); k_df.to_csv(out / f"signature_icc_by_appearances_{a.run}{a.tag}.csv", index=False)
    print("\nICC of lead|team by number of appearances:"); print(k_df.round(3).to_string(index=False))

    g1 = prof[prof.appearance == 1].set_index("player_id")[LEAD_DIMS]
    g2 = prof[prof.appearance == 2].set_index("player_id")[LEAD_DIMS]
    common = g1.index.intersection(g2.index)
    g1, g2 = g1.loc[common], g2.loc[common]
    z1 = ((g1 - g1.mean()) / g1.std()).fillna(0).to_numpy(); z2 = ((g2 - g2.mean()) / g2.std()).fillna(0).to_numpy()
    d = ((z2[:, None, :] - z1[None, :, :]) ** 2).sum(-1)
    ranks = (d < d[np.arange(len(d)), np.arange(len(d))][:, None]).sum(1) + 1
    n = len(common)
    print(f"\nidentifiability over {n} players (query = 2nd appearance vs gallery of 1st): "
          f"top-1 {np.mean(ranks == 1):.3f} (chance {1/n:.3f}, x{np.mean(ranks == 1)*n:.1f}), top-5 {np.mean(ranks <= 5):.3f} (chance {5/n:.3f}), "
          f"median rank {np.median(ranks):.0f}/{n}")
    within = [np.corrcoef(z1[i], z2[i])[0, 1] for i in range(n)]
    rng = np.random.default_rng(0)
    between = [np.corrcoef(z1[i], z2[j])[0, 1] for i, j in zip(rng.integers(0, n, 3000), rng.integers(0, n, 3000)) if i != j]
    print(f"profile correlation: within-player median r={np.nanmedian(within):.3f}, between-player median r={np.nanmedian(between):.3f}")
    pd.DataFrame(dict(player_id=common, rank=ranks, within_r=within)).to_csv(out / f"signature_identifiability_{a.run}{a.tag}.csv", index=False)

    print("\nsignature by role (means):")
    print(prof.groupby("role")[LEAD_DIMS].mean().round(3).to_string())


if __name__ == "__main__":
    main()
