"""Tidy per-pair and per-player tables from couplings and context masks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BALL_ID, BALL_TEAM, SyncConfig
from .core import Coupling, pair_scores, pairwise, run_lengths
from .tracking import Match

#: run-length thresholds (seconds) for which leader/follower counts are stored
RUN_THRESHOLDS_S = (0.0, 1.0, 2.0)


def run_match(match: Match, cfg: SyncConfig, verbose: bool = True) -> dict[int, Coupling]:
    """Kernel on every segment of a match."""
    out = {}
    for per, seg in sorted(match.segments.items()):
        cp = pairwise(seg, cfg)
        out[per] = cp
        if verbose:
            print(f"[kernel] period {per}: {cp.n_pairs} pairs x {seg.n_frames} frames")
    return out


def _run_tag(r: float) -> str:
    return f"r{int(round(r))}"


def pair_table(match: Match, couplings: dict[int, Coupling], cfg: SyncConfig,
               contexts: dict[int, dict[str, np.ndarray]] | None = None,
               run_thresholds_s=RUN_THRESHOLDS_S) -> pd.DataFrame:
    """One row per pair x context, summed over the match's segments.

    Columns per run threshold r (seconds): sync_<r>, lead_i_<r>, lead_j_<r>.
    `sync_frames`, `lead_i_frames`, `lead_j_frames`, `s_ij` refer to r0 (all runs).
    """
    tags = [_run_tag(r) for r in run_thresholds_s]
    acc: dict = {}
    for per, cp in couplings.items():
        ctx = (contexts or {}).get(per) or {"all": np.ones(cp.cmax.shape[1], dtype=bool)}
        runs = run_lengths(cp.sync(cfg.cmin))
        for name, mask in ctx.items():
            scores = [pair_scores(cp, cfg, mask, int(round(r * cfg.hz)), runs) for r in run_thresholds_s]
            for k in range(cp.n_pairs):
                key = (int(cp.pairs[k, 0]), int(cp.pairs[k, 1]), name)
                a = acc.setdefault(key, np.zeros(1 + 3 * len(tags), dtype=np.int64))
                a[0] += scores[0]["frames_together"][k]
                for q, sc in enumerate(scores):
                    a[1 + 3 * q] += sc["sync_frames"][k]
                    a[2 + 3 * q] += sc["lead_i_frames"][k]
                    a[3 + 3 * q] += sc["lead_j_frames"][k]
    rows = []
    for (i, j, name), v in acc.items():
        ti, tj = match.team_of(i), match.team_of(j)
        rel = "ball" if BALL_ID in (i, j) else ("teammates" if ti == tj else "opponents")
        t = int(v[0])
        row = dict(match_id=match.match_id, context=name, id_i=i, id_j=j, team_i=ti, team_j=tj,
                   relation=rel, name_i=match.name_of(i), name_j=match.name_of(j),
                   frames_together=t, seconds=t / cfg.hz,
                   sync_frames=int(v[1]), lead_i_frames=int(v[2]), lead_j_frames=int(v[3]),
                   s_ij=(v[1] / t if t else np.nan))
        for q, tag in enumerate(tags):
            row[f"sync_{tag}"] = int(v[1 + 3 * q])
            row[f"lead_i_{tag}"] = int(v[2 + 3 * q])
            row[f"lead_j_{tag}"] = int(v[3 + 3 * q])
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        keep = df[(df.context == "all") & (df.frames_together >= cfg.min_pair_frames)][["id_i", "id_j"]]
        df = df.merge(keep, on=["id_i", "id_j"])
    return df.reset_index(drop=True)


def player_table(pairs: pd.DataFrame, match: Match, cfg: SyncConfig, run_tag: str = "r0") -> pd.DataFrame:
    """Per player x context x partner group: mean S_ij, pooled counts, lead share."""
    li, lj, sc = f"lead_i_{run_tag}", f"lead_j_{run_tag}", f"sync_{run_tag}"
    rows = []
    for pid in pd.unique(pairs[["id_i", "id_j"]].to_numpy().ravel()):
        if pid == BALL_ID:
            continue
        sub = pairs[(pairs.id_i == pid) | (pairs.id_j == pid)]
        for ctx, s in sub.groupby("context"):
            for group, g in s.groupby("relation"):
                focal_i = g.id_i == pid
                lead = np.where(focal_i, g[li], g[lj]).sum()
                follow = np.where(focal_i, g[lj], g[li]).sum()
                rows.append(dict(match_id=match.match_id, player_id=int(pid), name=match.name_of(int(pid)),
                                 team_id=match.team_of(int(pid)), role=match.role_of(int(pid)),
                                 context=ctx, partners=group, n_partners=len(g),
                                 mean_s=float(g.s_ij.mean()), sync_frames=int(g[sc].sum()),
                                 frames_together=int(g.frames_together.sum()),
                                 lead_frames=int(lead), follow_frames=int(follow),
                                 lead_share=float(lead / (lead + follow)) if (lead + follow) else np.nan))
    return pd.DataFrame(rows)
