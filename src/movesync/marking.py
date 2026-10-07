"""Marking inference: which opponent does each attacker's movement couple to?

For an attacker a and a time mask (a chance, a possession, a defensive phase)
score every defender d by S_ad (fraction of synchronous frames), and
alternatively by mean distance. The best-scoring defender is the inferred
marker. In basketball the `matchups` table gives the assigned defender, so
the inference can be scored against ground truth; in football no such label
exists and the validated detector is applied as is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BALL_ID, SyncConfig
from .core import Coupling


def opponent_matrix(cp: Coupling, team_of: dict, att_team: int, def_team: int,
                    cfg: SyncConfig, mask: np.ndarray | None = None) -> pd.DataFrame:
    """Rows: (attacker, defender, s, mean_dist, frames) inside the mask."""
    sync = cp.sync(cfg.cmin)
    tog = cp.together
    if mask is not None:
        sync = sync & mask
        tog = tog & mask
    rows = []
    for k in range(cp.n_pairs):
        i, j = int(cp.pairs[k, 0]), int(cp.pairs[k, 1])
        if BALL_ID in (i, j):
            continue
        ti, tj = team_of.get(i), team_of.get(j)
        if {ti, tj} != {att_team, def_team}:
            continue
        a, d = (i, j) if ti == att_team else (j, i)
        n_t = int(tog[k].sum())
        if n_t == 0:
            continue
        n_s = int(sync[k].sum())
        lead_att = int((sync[k] & ((cp.tau[k] > 0) if a == i else (cp.tau[k] < 0))).sum())
        dist = float(np.nanmean(cp.distance[k][tog[k]])) if cp.distance is not None else np.nan
        dk = cp.defined[k] & tog[k]
        mean_c = float(cp.cmax[k][dk].mean()) if dk.any() else np.nan
        rows.append(dict(attacker=a, defender=d, s=n_s / n_t, sync_frames=n_s, frames=n_t, mean_c=mean_c,
                         attacker_leads=lead_att / n_s if n_s else np.nan, mean_dist=dist))
    return pd.DataFrame(rows)


def infer_markers(om: pd.DataFrame, by: str = "s") -> pd.DataFrame:
    """Best defender per attacker by synchrony ('s') or proximity ('mean_dist')."""
    if not len(om):
        return om
    if by == "s":
        idx = om.groupby("attacker").s.idxmax()
    elif by == "mean_c":
        idx = om.groupby("attacker").mean_c.idxmax()
    elif by == "mean_dist":
        idx = om.groupby("attacker").mean_dist.idxmin()
    else:
        raise ValueError(by)
    best = om.loc[idx].copy()
    best["by"] = by
    return best.reset_index(drop=True)


def score_against_matchups(cp: Coupling, seg, team_of: dict, matchups: pd.DataFrame,
                           att_team: int, def_team: int, cfg: SyncConfig,
                           min_frames: int = 25) -> pd.DataFrame:
    """For each matchup interval of this period: inferred vs assigned defender,
    by synchrony and by proximity. Returns one row per (interval, attacker)."""
    rows = []
    mu = matchups[(matchups.period == seg.period)]
    for _, r in mu.iterrows():
        if int(r.endFrame) - int(r.startFrame) < min_frames:
            continue
        mask = seg.interval_mask([r.startFrame], [r.endFrame])
        om = opponent_matrix(cp, team_of, att_team, def_team, cfg, mask)
        om = om[om.attacker == int(r.offPlayerId)]
        if not len(om) or om.frames.max() < min_frames:
            continue
        s_best = infer_markers(om, "s").iloc[0]
        c_best = infer_markers(om, "mean_c").iloc[0]
        d_best = infer_markers(om, "mean_dist").iloc[0]
        rows.append(dict(matchup_id=r.id, chance_id=r.chanceId, period=seg.period,
                         start_frame=int(r.startFrame), end_frame=int(r.endFrame),
                         attacker=int(r.offPlayerId), assigned=int(r.defPlayerId),
                         by_sync=int(s_best.defender), s_best=float(s_best.s),
                         s_assigned=float(om.loc[om.defender == int(r.defPlayerId), "s"].max()) if (om.defender == int(r.defPlayerId)).any() else np.nan,
                         by_c=int(c_best.defender), c_best=float(c_best.mean_c),
                         by_dist=int(d_best.defender), dist_best=float(d_best.mean_dist),
                         n_defenders=int(om.defender.nunique()),
                         correct_sync=int(s_best.defender) == int(r.defPlayerId),
                         correct_c=int(c_best.defender) == int(r.defPlayerId),
                         correct_dist=int(d_best.defender) == int(r.defPlayerId)))
    return pd.DataFrame(rows)
