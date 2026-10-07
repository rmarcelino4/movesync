"""Tidy per-pair and per-player tables from couplings and context masks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BALL_ID, BALL_TEAM, SyncConfig
from .core import Coupling, pair_scores, pairwise
from .tracking import Match


def run_match(match: Match, cfg: SyncConfig, verbose: bool = True) -> dict[int, Coupling]:
    """Kernel on every segment of a match."""
    out = {}
    for per, seg in sorted(match.segments.items()):
        cp = pairwise(seg, cfg)
        out[per] = cp
        if verbose:
            print(f"[kernel] period {per}: {cp.n_pairs} pairs x {seg.n_frames} frames")
    return out


def pair_table(match: Match, couplings: dict[int, Coupling], cfg: SyncConfig,
               contexts: dict[int, dict[str, np.ndarray]] | None = None) -> pd.DataFrame:
    """One row per pair x context, summed over the match's segments."""
    acc: dict = {}
    for per, cp in couplings.items():
        ctx = (contexts or {}).get(per) or {"all": np.ones(cp.cmax.shape[1], dtype=bool)}
        for name, mask in ctx.items():
            sc = pair_scores(cp, cfg, mask)
            for k in range(cp.n_pairs):
                key = (int(cp.pairs[k, 0]), int(cp.pairs[k, 1]), name)
                a = acc.setdefault(key, np.zeros(4, dtype=np.int64))
                a += [sc["sync_frames"][k], sc["frames_together"][k], sc["lead_i_frames"][k], sc["lead_j_frames"][k]]
    rows = []
    for (i, j, name), (s, t, li, lj) in acc.items():
        ti, tj = match.team_of(i), match.team_of(j)
        rel = "ball" if BALL_ID in (i, j) else ("teammates" if ti == tj else "opponents")
        rows.append(dict(match_id=match.match_id, context=name, id_i=i, id_j=j, team_i=ti, team_j=tj,
                         relation=rel, name_i=match.name_of(i), name_j=match.name_of(j),
                         sync_frames=int(s), frames_together=int(t), lead_i_frames=int(li),
                         lead_j_frames=int(lj), s_ij=(s / t if t else np.nan),
                         seconds=t / cfg.hz))
    df = pd.DataFrame(rows)
    if len(df):
        keep = df[(df.context == "all") & (df.frames_together >= cfg.min_pair_frames)][["id_i", "id_j"]]
        df = df.merge(keep, on=["id_i", "id_j"])
    return df.reset_index(drop=True)


def player_table(pairs: pd.DataFrame, match: Match, cfg: SyncConfig) -> pd.DataFrame:
    """Per player x context x partner group: mean S_ij, pooled counts, lead share."""
    rows = []
    pl = pairs
    for pid in pd.unique(pl[["id_i", "id_j"]].to_numpy().ravel()):
        if pid == BALL_ID:
            continue
        sub = pl[(pl.id_i == pid) | (pl.id_j == pid)]
        for ctx, s in sub.groupby("context"):
            for group, g in s.groupby("relation"):
                focal_i = g.id_i == pid
                lead = np.where(focal_i, g.lead_i_frames, g.lead_j_frames).sum()
                follow = np.where(focal_i, g.lead_j_frames, g.lead_i_frames).sum()
                rows.append(dict(match_id=match.match_id, player_id=int(pid), name=match.name_of(int(pid)),
                                 team_id=match.team_of(int(pid)), role=match.role_of(int(pid)),
                                 context=ctx, partners=group, n_partners=len(g),
                                 mean_s=float(g.s_ij.mean()), sum_s=float(g.s_ij.sum()),
                                 sync_frames=int(g.sync_frames.sum()), frames_together=int(g.frames_together.sum()),
                                 lead_frames=int(lead), follow_frames=int(follow),
                                 lead_share=float(lead / (lead + follow)) if (lead + follow) else np.nan))
    return pd.DataFrame(rows)
