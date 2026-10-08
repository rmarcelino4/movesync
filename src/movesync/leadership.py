"""Who moves whom: leadership from the sign of the synchrony delay.

Every synchronous frame of a pair has a leader (the agent whose motion is
repeated by the other tau* later). Pooled over a match this gives, for each
player, a lead share (leading / (leading + following)) against teammates and
against opponents, overall or inside a context (own possession, opponent
possession, a defensive phase). Chance is 0.5 by construction, and the
circular-shift null (`movesync.surrogate`) returns ~0.5 as well.

All functions work on the tidy pair tables written by `aggregate.pair_table`
(one or many matches concatenated).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BALL_ID


def _cols(run_tag: str):
    return f"lead_i_{run_tag}", f"lead_j_{run_tag}", f"sync_{run_tag}"


def player_profile(pairs: pd.DataFrame, context: str = "alive", run_tag: str = "r0",
                   min_sync: int = 100) -> pd.DataFrame:
    """One row per (match, player, partner group): lead/follow frames and lead share."""
    li, lj, sc = _cols(run_tag)
    p = pairs[(pairs.context == context) & (pairs.relation != "ball")]
    rows = []
    for (mid, pid), s in _by_player(p):
        fi = s.id_i == pid
        for group, g in s.groupby("relation"):
            gfi = fi[g.index]
            lead = int(np.where(gfi, g[li], g[lj]).sum())
            follow = int(np.where(gfi, g[lj], g[li]).sum())
            sync = int(g[sc].sum())
            if sync < min_sync:
                continue
            rows.append(dict(match_id=mid, player_id=pid, name=s.name_i.where(fi, s.name_j).iloc[0],
                             team_id=int(s.team_i.where(fi, s.team_j).iloc[0]), partners=group, context=context,
                             run=run_tag, sync_frames=sync, lead=lead, follow=follow,
                             lead_share=lead / (lead + follow) if lead + follow else np.nan))
    return pd.DataFrame(rows)


def _by_player(p: pd.DataFrame):
    for mid, pm in p.groupby("match_id"):
        for pid in pd.unique(pm[["id_i", "id_j"]].to_numpy().ravel()):
            if pid == BALL_ID:
                continue
            yield (int(mid), int(pid)), pm[(pm.id_i == pid) | (pm.id_j == pid)]


def team_concentration(profile: pd.DataFrame) -> pd.DataFrame:
    """Per (match, team): share of all lead frames held by the top player, Gini, n."""
    rows = []
    for (mid, tid), g in profile[profile.partners == "teammates"].groupby(["match_id", "team_id"]):
        x = np.sort(g.lead.to_numpy(float))
        n = len(x)
        gini = float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if n and x.sum() else np.nan
        rows.append(dict(match_id=mid, team_id=tid, n_players=n, top_share=float(x.max() / x.sum()) if x.sum() else np.nan,
                         even_share=1 / n if n else np.nan, gini=gini))
    return pd.DataFrame(rows)


def lead_network(pairs: pd.DataFrame, match_id: int, team_id: int, context: str = "alive",
                 run_tag: str = "r0") -> pd.DataFrame:
    """Directed edges leader -> follower for teammate pairs of one team in one match:
    weight = net lead frames, asymmetry = (lead_i - lead_j) / (lead_i + lead_j)."""
    li, lj, sc = _cols(run_tag)
    p = pairs[(pairs.match_id == match_id) & (pairs.context == context) & (pairs.relation == "teammates")
              & (pairs.team_i == team_id)]
    rows = []
    for r in p.itertuples():
        a, b = getattr(r, li), getattr(r, lj)
        if a + b == 0:
            continue
        lead, foll = (r.id_i, r.id_j) if a >= b else (r.id_j, r.id_i)
        rows.append(dict(leader=int(lead), follower=int(foll), net=int(abs(a - b)), total=int(a + b),
                         asymmetry=abs(a - b) / (a + b), sync=int(getattr(r, sc))))
    return pd.DataFrame(rows)


def pagerank_leaders(edges: pd.DataFrame, damping: float = 0.85, iters: int = 200) -> pd.Series:
    """Leadership rank: PageRank on the follower -> leader graph weighted by net
    lead frames (followers 'vote' for who moves them)."""
    nodes = sorted(set(edges.leader) | set(edges.follower))
    idx = {n: k for k, n in enumerate(nodes)}
    n = len(nodes)
    if n == 0:
        return pd.Series(dtype=float)
    w = np.zeros((n, n))
    for e in edges.itertuples():
        w[idx[e.follower], idx[e.leader]] += e.net
    out = w.sum(1, keepdims=True)
    t = np.where(out > 0, w / np.maximum(out, 1e-12), 1.0 / n)
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        r = (1 - damping) / n + damping * r @ t
    return pd.Series(r, index=nodes).sort_values(ascending=False)


def icc21(mat: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measure."""
    n, k = mat.shape
    grand = mat.mean()
    ms_r = k * ((mat.mean(1) - grand) ** 2).sum() / (n - 1)
    ms_c = n * ((mat.mean(0) - grand) ** 2).sum() / (k - 1)
    resid = mat - mat.mean(1, keepdims=True) - mat.mean(0, keepdims=True) + grand
    ms_e = (resid ** 2).sum() / ((n - 1) * (k - 1))
    den = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    return float((ms_r - ms_e) / den) if den > 0 else np.nan


def consistency(profile: pd.DataFrame, partners: str = "teammates", n_app: int = 3,
                n_boot: int = 2000, seed: int = 7) -> dict:
    """Test-retest of the individual lead share across a player's first `n_app`
    matches: ICC(2,1) with bootstrap CI (players resampled) and odd/even r."""
    p = profile[profile.partners == partners].copy()
    p["app"] = p.groupby("player_id").match_id.rank(method="first").astype(int)
    p = p[p.app <= n_app]
    cnt = p.groupby("player_id").app.nunique()
    p = p[p.player_id.isin(cnt[cnt == n_app].index)]
    if p.player_id.nunique() < 10:
        return dict(n_players=int(p.player_id.nunique()), icc=np.nan, ci_low=np.nan, ci_high=np.nan, r_odd_even=np.nan)
    mat = p.pivot(index="player_id", columns="app", values="lead_share").to_numpy(float)
    rng = np.random.default_rng(seed)
    boots = [icc21(mat[rng.integers(0, len(mat), len(mat))]) for _ in range(n_boot)]
    odd = mat[:, 0::2].mean(1); even = mat[:, 1::2].mean(1)
    return dict(n_players=len(mat), icc=icc21(mat), ci_low=float(np.nanpercentile(boots, 2.5)),
                ci_high=float(np.nanpercentile(boots, 97.5)), r_odd_even=float(np.corrcoef(odd, even)[0, 1]),
                between_sd=float(mat.mean(1).std(ddof=1)), within_sd=float(np.sqrt(mat.var(1, ddof=1).mean())))
