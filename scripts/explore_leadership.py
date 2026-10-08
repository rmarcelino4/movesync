#!/usr/bin/env python3
"""Who moves the team? Leadership from the sign of the synchrony delay.

Reads the per-match pair tables written by the CLI (outputs/<sport>/<id>/
pairs.parquet) and builds, for teammate pairs with the ball in play:
  * per player and match: lead share = frames leading / (leading + following)
    with teammates, overall and split by own possession (offense) vs
    opponent possession (defense); chance level is 0.5;
  * per team and match: how concentrated leadership is (top player's share
    of all lead frames, Gini);
  * per role: mean lead share (football roles from match.json);
  * across matches: consistency of a player's lead share (players with >= 3
    matches): split-half style correlation between matches.
Usage: python scripts/explore_leadership.py <sport> [--out outputs/explore]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
GROUP = {"GK": "GK", "LCB": "CB", "RCB": "CB", "CB": "CB", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
         "LDM": "DM", "RDM": "DM", "DM": "DM", "CDM": "DM", "LCM": "CM", "RCM": "CM", "CM": "CM", "AM": "AM", "CAM": "AM",
         "LM": "WM", "RM": "WM", "LW": "W", "RW": "W", "CF": "ST", "ST": "ST", "LF": "ST", "RF": "ST"}


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if n and x.sum() else np.nan


def player_leads(pairs: pd.DataFrame, ctx: str) -> pd.DataFrame:
    p = pairs[(pairs.context == ctx) & (pairs.relation == "teammates")]
    rows = []
    for pid in pd.unique(p[["id_i", "id_j"]].to_numpy().ravel()):
        s = p[(p.id_i == pid) | (p.id_j == pid)]
        fi = s.id_i == pid
        lead = np.where(fi, s.lead_i_frames, s.lead_j_frames).sum()
        follow = np.where(fi, s.lead_j_frames, s.lead_i_frames).sum()
        name = s.name_i.where(fi, s.name_j).iloc[0]
        team = s.team_i.iloc[0]
        rows.append(dict(player_id=int(pid), name=name, team_id=int(team), lead=int(lead), follow=int(follow),
                         lead_share=lead / (lead + follow) if lead + follow else np.nan, sync_frames=int(s.sync_frames.sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("sport"); ap.add_argument("--out", default="outputs/explore")
    ap.add_argument("--min-sync", type=int, default=300)
    a = ap.parse_args()
    root = Path("outputs") / a.sport
    allp = []
    roles = {}
    for d in sorted(root.glob("*")):
        f = d / "pairs.parquet"
        if not f.exists():
            continue
        pairs = pd.read_parquet(f)
        mid = int(d.name)
        teams = sorted(set(pairs.team_i[pairs.team_i >= 0]) | set(pairs.team_j[pairs.team_j >= 0]))
        if a.sport == "football":
            mj = json.load(open(Path("../opendata-master/data/matches") / d.name / f"{d.name}_match.json"))
            for p in mj["players"]:
                roles[int(p["id"])] = GROUP.get((p.get("player_role") or {}).get("acronym", ""), "?")
        for ctx_name, ctx in (("all_play", "alive"),) + tuple((f"poss_{t}", f"poss_{t}") for t in teams):
            pl = player_leads(pairs, ctx)
            if not len(pl):
                continue
            pl["match_id"] = mid
            if ctx_name == "all_play":
                pl["phase"] = "all"
            else:
                t = int(ctx_name.split("_")[1])
                pl["phase"] = np.where(pl.team_id == t, "offense", "defense")
            allp.append(pl)
    df = pd.concat(allp, ignore_index=True)
    df["role"] = df.player_id.map(roles).fillna("?")
    df = df[df.sync_frames >= a.min_sync]
    out = Path(a.out) / a.sport; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "player_lead_share.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{a.sport}: {df.match_id.nunique()} matches, {df.player_id.nunique()} players, {len(df)} player-match-phase rows")

    # 1. spread of lead share (chance = 0.5)
    for ph, g in df.groupby("phase"):
        print(f"  lead share [{ph:7s}]: mean={g.lead_share.mean():.3f} sd={g.lead_share.std():.3f} "
              f"p10={g.lead_share.quantile(.1):.3f} p90={g.lead_share.quantile(.9):.3f}")
    # 2. team concentration
    conc = df[df.phase == "all"].groupby(["match_id", "team_id"]).apply(
        lambda g: pd.Series(dict(top_share=g.lead.max() / g.lead.sum(), gini=gini(g.lead), n=len(g))), include_groups=False)
    print(f"  team leadership concentration: top player share mean={conc.top_share.mean():.3f} (even={1/conc.n.mean():.3f}); gini mean={conc.gini.mean():.3f}")
    # 3. role structure
    if a.sport == "football":
        r = df.groupby(["phase", "role"]).lead_share.agg(["mean", "count"]).unstack("phase")
        print("\n  lead share by role (chance 0.5):"); print(r.round(3).to_string())
    # 4. consistency across matches
    base = df[df.phase == "all"]
    cnt = base.groupby("player_id").match_id.nunique()
    keep = cnt[cnt >= 3].index
    b = base[base.player_id.isin(keep)].copy()
    b["app"] = b.groupby("player_id").match_id.rank().astype(int)
    if len(keep):
        piv = b.pivot_table(index="player_id", columns="app", values="lead_share")
        odd = piv[[c for c in piv.columns if c % 2 == 1]].mean(axis=1)
        even = piv[[c for c in piv.columns if c % 2 == 0]].mean(axis=1)
        ok = odd.notna() & even.notna()
        r = np.corrcoef(odd[ok], even[ok])[0, 1]
        # between-player vs within-player variance
        within = b.groupby("player_id").lead_share.var().mean(); between = b.groupby("player_id").lead_share.mean().var()
        print(f"\n  consistency: {len(keep)} players with >=3 matches; odd/even-match correlation r={r:.3f}; "
              f"between-player var {between:.4f} vs within {within:.4f} (ICC-like {between/(between+within):.2f})")
        top = b.groupby(["player_id", "name"]).agg(lead_share=("lead_share", "mean"), sd=("lead_share", "std"), n=("match_id", "nunique")).sort_values("lead_share")
        print("\n  most consistent followers:"); print(top.head(5).round(3).to_string())
        print("  most consistent leaders:"); print(top.tail(5).round(3).to_string())


if __name__ == "__main__":
    main()
