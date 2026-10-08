#!/usr/bin/env python3
"""Football: who moves whom, across the 20 A-League matches (pair tables).

  1. Role structure: lead share by role, overall / own possession / opponent
     possession / each defensive phase, per run filter; role-pair matrix.
  2. Individual trait: ICC(2,1) of the player lead share across matches, per
     run filter and partner group (the run filter is chosen by reliability).
  3. Team structure: leadership concentration (top share, Gini) and PageRank
     leaders per team-match; stability of a team's lead network across its
     matches (edge asymmetry correlation between matches).
Usage: python scripts/analysis_football.py [--out outputs/analysis/football]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync.leadership import player_profile, team_concentration, lead_network, pagerank_leaders, consistency
from movesync.context import FOOTBALL_DEF_PHASES

GROUP = {"GK": "GK", "LCB": "CB", "RCB": "CB", "CB": "CB", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
         "LDM": "DM", "RDM": "DM", "DM": "DM", "CDM": "DM", "LCM": "CM", "RCM": "CM", "CM": "CM", "AM": "AM", "CAM": "AM",
         "LM": "WM", "RM": "WM", "LW": "W", "RW": "W", "CF": "ST", "ST": "ST", "LF": "ST", "RF": "ST"}
PG = {"Goalkeeper": "GK", "Central Defender": "CB", "Full Back": "FB", "Wide Defender": "FB", "Defensive Midfield": "DM",
      "Midfield": "CM", "Central Midfield": "CM", "Attacking Midfield": "AM", "Wide Midfield": "WM", "Wide Attacker": "W",
      "Winger": "W", "Striker": "ST", "Center Forward": "ST", "Forward": "ST"}
RUNS = ("r0", "r1", "r2")


def season_roles(agg_csv: Path) -> dict:
    """Fallback role per player from the season physical aggregates (position_group)."""
    if not agg_csv.exists():
        return {}
    ag = pd.read_csv(agg_csv, usecols=["player_id", "position_group"])
    return {int(r.player_id): PG.get(r.position_group, "?") for r in ag.itertuples()}


def load_all(root: Path):
    pairs, roles, teams = [], {}, {}
    fallback = season_roles(Path(__file__).resolve().parents[2] / "opendata-master" / "data" / "aggregates" / "aus1league_physicalaggregates_20242025.csv")
    for d in sorted(root.glob("*")):
        if not d.is_dir() or d.name.startswith("."):
            continue
        f = d / "pairs.parquet"
        if not f.exists():
            continue
        pairs.append(pd.read_parquet(f))
        meta = json.loads((d / "meta.json").read_text())
        for p in meta["players"]:
            r = GROUP.get(p.get("role", ""), "")
            if not r or p.get("role") == "SUB":          # substitutes carry role 'SUB' and position group 'Other'
                r = fallback.get(int(p["player_id"]), "?")
            roles[int(p["player_id"])] = r
        teams.update({int(k): v for k, v in meta["teams"].items()})
    return pd.concat(pairs, ignore_index=True), roles, teams


def side_profiles(pairs, run):
    """Player profiles per phase: 'all' (alive), 'offense' (own possession), 'defense' (opponent possession),
    and each defensive phase while defending."""
    out = []
    base = player_profile(pairs, "alive", run); base["phase"] = "all"; out.append(base)
    teams = sorted(set(pairs.team_i[pairs.team_i >= 0]))
    for t in teams:
        p = player_profile(pairs, f"poss_{t}", run)
        if len(p):
            p["phase"] = np.where(p.team_id == t, "offense", "defense"); out.append(p)
        for ph in FOOTBALL_DEF_PHASES:
            ctx = f"phase_{ph}_poss_{t}"
            if ctx in set(pairs.context):
                p = player_profile(pairs, ctx, run, min_sync=50)
                if len(p):
                    p = p[p.team_id != t].copy(); p["phase"] = f"def:{ph}"; out.append(p)
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="outputs/football")
    ap.add_argument("--out", default="outputs/analysis/football")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pairs, roles, teams = load_all(Path(a.root))
    pd.set_option("display.width", 220)
    print(f"{pairs.match_id.nunique()} matches, {len(pairs):,} pair-context rows")

    # ---- 1 + 2: profiles per run filter
    rel = []
    for run in RUNS:
        prof = side_profiles(pairs, run)
        prof["role"] = prof.player_id.map(roles).fillna("?")
        prof.to_csv(out / f"player_profile_{run}.csv", index=False)
        for partners in ("teammates", "opponents"):
            c = consistency(prof[prof.phase == "all"], partners=partners)
            c.update(run=run, partners=partners); rel.append(c)
        if run == "r2":
            tab = prof[prof.partners == "teammates"].groupby(["role", "phase"]).lead_share.mean().unstack("phase")
            cols = [c for c in ["all", "offense", "defense"] + [f"def:{p}" for p in FOOTBALL_DEF_PHASES] if c in tab]
            print(f"\nlead share vs teammates by role and phase (run >= 2 s; chance 0.5):")
            print(tab[cols].round(3).to_string())
            tab[cols].to_csv(out / "role_phase_lead_share_r2.csv")
            opp = prof[prof.partners == "opponents"].groupby(["role", "phase"]).lead_share.mean().unstack("phase")
            print(f"\nlead share vs OPPONENTS by role (run >= 2 s):")
            print(opp[[c for c in ["all", "offense", "defense"] if c in opp]].round(3).to_string())
    rel = pd.DataFrame(rel); rel.to_csv(out / "consistency.csv", index=False)
    print("\nindividual consistency of lead share across matches (ICC(2,1), 3 appearances):")
    print(rel.round(3).to_string(index=False))

    # ---- 3: team structure with the run filter chosen by reliability (teammates)
    best = rel[rel.partners == "teammates"].sort_values("icc", ascending=False).iloc[0].run
    print(f"\nrun filter chosen by reliability: {best}")
    prof = pd.read_csv(out / f"player_profile_{best}.csv")
    conc = team_concentration(prof[prof.phase == "all"])
    conc["team"] = conc.team_id.map(teams)
    conc.to_csv(out / "team_concentration.csv", index=False)
    print(f"team leadership concentration: top share {conc.top_share.mean():.3f} (even {conc.even_share.mean():.3f}); gini {conc.gini.mean():.3f}")
    # network stability across a team's matches
    stab, prs = [], []
    for tid in sorted(teams):
        mids = sorted(pairs[(pairs.team_i == tid) & (pairs.relation == "teammates")].match_id.unique())
        nets = {}
        for mid in mids:
            e = lead_network(pairs, mid, tid, "alive", best)
            if len(e):
                e["key"] = [tuple(sorted(x)) for x in zip(e.leader, e.follower)]
                e["signed"] = np.where(e.leader == [k[0] for k in e.key], e.asymmetry, -e.asymmetry)
                nets[mid] = e.set_index("key").signed
                pr = pagerank_leaders(e)
                prs.append(dict(team_id=tid, team=teams[tid], match_id=mid, top_leader=int(pr.index[0]), top_pr=float(pr.iloc[0]),
                                top_name=prof[prof.player_id == pr.index[0]].name.iloc[0] if (prof.player_id == pr.index[0]).any() else ""))
        for i in range(len(mids)):
            for j in range(i + 1, len(mids)):
                if mids[i] in nets and mids[j] in nets:
                    s = pd.concat([nets[mids[i]], nets[mids[j]]], axis=1, join="inner")
                    if len(s) >= 10:
                        stab.append(dict(team_id=tid, team=teams[tid], m1=mids[i], m2=mids[j], n_edges=len(s), r=float(np.corrcoef(s.iloc[:, 0], s.iloc[:, 1])[0, 1])))
    stab = pd.DataFrame(stab); prs = pd.DataFrame(prs)
    stab.to_csv(out / "network_stability.csv", index=False); prs.to_csv(out / "pagerank_leaders.csv", index=False)
    print(f"lead-network stability between matches of the same team: mean r={stab.r.mean():.3f} (n={len(stab)} pairs, median shared edges {stab.n_edges.median():.0f})")
    print("\ntop PageRank leader per team-match (sample):"); print(prs.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
