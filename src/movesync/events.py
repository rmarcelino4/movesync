"""Ask the method a new question: who moves first inside any event window.

An *anchor* is a time window in one period plus two players, A and B, and any
number of extra columns you want to group by later (event type, outcome,
phase, score state, ...). Anchors come from wherever you like: SkillCorner's
dynamic events (football CSV, basketball JSON tables), phases of play, your
own detections, or a combination of them built with pandas.

    anchors = anchors_from_events(events, a="player_in_possession_id", b="player_id",
                                  where=events.event_type == "on_ball_engagement",
                                  keep=["event_subtype"])
    table = dyad_lead(match, couplings, anchors, cfg, pad_s=1.0)
    summarise(table, by=["event_subtype"])

`dyad_lead` returns one row per anchor: synchronous frames inside the window,
frames in which A moved first / B moved first, A's lead share (chance 0.5)
and the mean signed delay (positive: A first). `summarise` pools frames per
group and attaches a bootstrap CI clustered by match.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import BALL_ID, SyncConfig
from .core import Coupling, run_lengths
from .tracking import Match

REQUIRED = ("period", "frame_start", "frame_end", "a", "b")


def anchors_from_events(events: pd.DataFrame, a: str, b: str, where=None, keep: list[str] | None = None,
                        period: str = "period", start: str = "frame_start", end: str = "frame_end") -> pd.DataFrame:
    """Rows of an event table -> anchors. `a` and `b` name the two player-id
    columns (A is the first-named player, whose lead share is reported).
    Basketball tables use start="startFrame", end="endFrame"."""
    e = events if where is None else events[where]
    out = pd.DataFrame({"period": e[period].astype(int), "frame_start": e[start].astype(int),
                        "frame_end": e[end].astype(int), "a": e[a], "b": e[b]}, index=e.index)
    for c in keep or []:
        out[c] = e[c].to_numpy()
    out = out.dropna(subset=["a", "b"])
    out["a"] = out.a.astype(int); out["b"] = out.b.astype(int)
    return out.reset_index(drop=True)


def expand_partners(anchors: pd.DataFrame, match: Match, partners: str = "teammates",
                    of: str = "a") -> pd.DataFrame:
    """One anchor with only player A -> one anchor per partner B on the pitch
    in that period: teammates, opponents or all (ball excluded)."""
    rows = []
    for per, grp in anchors.groupby("period"):
        seg = match.segments[int(per)]
        ids = [int(i) for i in seg.ids if i != BALL_ID]
        for _, r in grp.iterrows():
            focal = int(r[of]); t_focal = match.team_of(focal)
            for pid in ids:
                if pid == focal:
                    continue
                same = match.team_of(pid) == t_focal
                if partners == "teammates" and not same or partners == "opponents" and same:
                    continue
                d = r.to_dict(); d["a" if of == "a" else "b"] = focal; d["b" if of == "a" else "a"] = pid
                rows.append(d)
    return pd.DataFrame(rows).reset_index(drop=True)


def nearest_opponent(anchors: pd.DataFrame, match: Match, of: str = "a") -> pd.DataFrame:
    """Set the other player to the opponent nearest (mean distance) to the focal
    player inside each window; a proximity proxy for marking."""
    out = anchors.copy(); other = "b" if of == "a" else "a"
    vals = []
    for _, r in out.iterrows():
        seg = match.segments[int(r.period)]
        focal = int(r[of]); t_focal = match.team_of(focal)
        a0, a1 = seg.frames_to_cols([r.frame_start, r.frame_end])
        try:
            rf = seg.row_of(focal)
        except KeyError:
            vals.append(np.nan); continue
        best, best_d = np.nan, np.inf
        for rr, pid in enumerate(seg.ids):
            pid = int(pid)
            if pid == BALL_ID or match.team_of(pid) == t_focal:
                continue
            with warnings.catch_warnings():  # an opponent never in shot gives an all-NaN window: skipped below
                warnings.simplefilter("ignore", RuntimeWarning)
                d = np.nanmean(np.hypot(seg.x[rf, a0:a1 + 1] - seg.x[rr, a0:a1 + 1], seg.y[rf, a0:a1 + 1] - seg.y[rr, a0:a1 + 1]))
            if np.isfinite(d) and d < best_d:
                best, best_d = pid, d
        vals.append(best)
    out[other] = vals
    return out.dropna(subset=[other]).astype({other: int}).reset_index(drop=True)


def dyad_lead(match: Match, couplings: dict[int, Coupling], anchors: pd.DataFrame, cfg: SyncConfig,
              pad_s: float = 0.0, min_run_s: float = 0.0, mask: dict[int, np.ndarray] | None = None) -> pd.DataFrame:
    """Who moved first inside each anchor window. Extra anchor columns are kept.

    pad_s widens every window on both sides (events are short); min_run_s keeps
    only synchronous runs at least that long; `mask` (per period, over frames)
    restricts further, e.g. to ball in play."""
    missing = [c for c in REQUIRED if c not in anchors.columns]
    if missing:
        raise ValueError(f"anchors need columns {REQUIRED}; missing {missing}")
    hz = cfg.hz; pad = int(round(pad_s * hz)); min_run = int(round(min_run_s * hz))
    extra = [c for c in anchors.columns if c not in REQUIRED]
    rows = []
    for per, grp in anchors.groupby("period"):
        per = int(per)
        if per not in couplings:
            continue
        cp, seg = couplings[per], match.segments[per]
        sync = cp.sync(cfg.cmin) & cp.together
        if min_run > 1:
            sync &= run_lengths(sync) >= min_run
        if mask is not None and per in mask:
            sync &= mask[per][None, :]
        idx = {(int(i), int(j)): k for k, (i, j) in enumerate(cp.pairs)}
        for r in grp.itertuples(index=True):
            a, b = int(r.a), int(r.b)
            k = idx.get((min(a, b), max(a, b)))
            if k is None or a == b:
                continue
            a0 = max(int(r.frame_start) - seg.frame0 - pad, 0)
            a1 = min(int(r.frame_end) - seg.frame0 + pad, seg.n_frames - 1)
            if a1 <= a0:
                continue
            m = sync[k, a0:a1 + 1]
            n = int(m.sum())
            tau = cp.tau[k, a0:a1 + 1][m].astype(float) / hz
            if min(a, b) != a:
                tau = -tau
            al, bl = int((tau > 0).sum()), int((tau < 0).sum())
            row = dict(anchor=r.Index, match_id=match.match_id, period=per, a=a, b=b,
                       frames=a1 - a0 + 1, sync_frames=n, a_leads=al, b_leads=bl,
                       lead_share=(al / (al + bl)) if (al + bl) else np.nan,
                       mean_tau_s=float(tau.mean()) if n else np.nan)
            for c in extra:
                row[c] = getattr(r, c)
            rows.append(row)
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame, by: list[str] | None = None, cluster: str = "match_id",
              n_boot: int = 1000, seed: int = 0, min_sync: int = 1) -> pd.DataFrame:
    """Pooled lead share per group with a bootstrap CI clustered by `cluster`
    (matches), plus mean delay and counts. Anchors without synchrony are
    dropped from the pooled estimate."""
    t = table[table.sync_frames >= min_sync]
    rng = np.random.default_rng(seed)
    groups = t.groupby(by) if by else [((), t)]
    rows = []
    for key, g in groups:
        tot = g.a_leads.sum() + g.b_leads.sum()
        est = g.a_leads.sum() / tot if tot else np.nan
        cl = g[cluster].unique()
        boots = []
        if len(cl) > 1:
            sums = g.groupby(cluster)[["a_leads", "b_leads"]].sum()
            for _ in range(n_boot):
                pick = sums.loc[rng.choice(sums.index, len(sums), replace=True)]
                den = pick.a_leads.sum() + pick.b_leads.sum()
                boots.append(pick.a_leads.sum() / den if den else np.nan)
        lo, hi = (np.nanpercentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
        row = dict(zip(by or [], key if isinstance(key, tuple) else (key,)))
        row.update(n_anchors=int(len(g)), n_clusters=int(len(cl)), sync_frames=int(g.sync_frames.sum()),
                   lead_share=float(est), ci_low=float(lo), ci_high=float(hi),
                   mean_tau_s=float(np.average(g.mean_tau_s, weights=g.sync_frames)) if g.sync_frames.sum() else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)
