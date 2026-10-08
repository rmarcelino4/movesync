"""Surrogate-data tools to choose the detector parameters per sport.

Null model: circularly time-shift one member of each pair by a random, large
offset. Each agent keeps its own movement statistics (speeds, how long it
keeps a heading, activity profile); only the genuine temporal coupling
between the two is destroyed. Whatever synchrony survives is the chance rate.

    specificity(cfg) = 1 - S_null / S_real

Also provides the heading-persistence time of individual agents, a lower
bound for the window: a window shorter than the time an agent keeps its own
heading inside the cmin cone would flag single straight runs as synchrony.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .config import BALL_ID, SyncConfig
from .core import coupling_kernel, headings
from .tracking import Segment


def _prepare(seg: Segment, cfg: SyncConfig):
    keep = seg.ids != BALL_ID
    rows = np.where(keep)[0]
    x, y = seg.x[rows], seg.y[rows]
    det = seg.detected[rows] if cfg.require_detected else None
    ux, uy, valid = headings(x, y, cfg.hz, cfg.smooth_frames, cfg.min_speed, det)
    usable = np.isfinite(x) & np.isfinite(y)
    if cfg.require_detected:
        usable &= seg.detected[rows]
    return seg.ids[rows], seg.team[rows], ux, uy, valid, usable


def sample_pairs(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    allp = np.array(list(combinations(range(n), 2)), dtype=np.int64)
    take = rng.choice(len(allp), min(k, len(allp)), replace=False)
    return allp[take]


def _mean_s(ux, uy, valid, usable, pairs, cfg, mask):
    c, t, d = coupling_kernel(ux, uy, valid, pairs, cfg)
    sync = d & (c >= cfg.cmin)
    tog = usable[pairs[:, 0]] & usable[pairs[:, 1]]
    if mask is not None:
        sync &= mask
        tog &= mask
    n_s, n_t = sync.sum(), tog.sum()
    return (n_s / n_t if n_t else np.nan), int(n_t)


def specificity(seg: Segment, cfg: SyncConfig, n_pairs: int = 60, n_shifts: int = 2,
                min_shift_s: float = 300.0, mask: np.ndarray | None = None,
                rng: np.random.Generator | None = None) -> dict:
    """Real vs circular-shift null mean S for one segment and one config."""
    rng = rng or np.random.default_rng(0)
    ids, team, ux, uy, valid, usable = _prepare(seg, cfg)
    pairs = sample_pairs(len(ids), n_pairs, rng)
    s_real, n_t = _mean_s(ux, uy, valid, usable, pairs, cfg, mask)
    t_len = ux.shape[1]
    min_shift = int(min_shift_s * cfg.hz)
    nulls = []
    for _ in range(n_shifts):
        if t_len <= 2 * min_shift:
            shift = rng.integers(t_len // 4, 3 * t_len // 4)
        else:
            shift = rng.integers(min_shift, t_len - min_shift)
        j = pairs[:, 1]
        ux2, uy2, v2, us2 = ux.copy(), uy.copy(), valid.copy(), usable.copy()
        ux2[j] = np.roll(ux[j], shift, axis=1)
        uy2[j] = np.roll(uy[j], shift, axis=1)
        v2[j] = np.roll(valid[j], shift, axis=1)
        us2[j] = np.roll(usable[j], shift, axis=1)
        s_null, _ = _mean_s(ux2, uy2, v2, us2, pairs, cfg, mask)
        nulls.append(s_null)
    s_null = float(np.nanmean(nulls))
    spec = 1.0 - s_null / s_real if s_real and np.isfinite(s_real) and s_real > 0 else np.nan
    return dict(s_real=float(s_real), s_null=s_null, specificity=float(spec),
                ratio=float(s_real / s_null) if s_null else np.inf,
                frames_together=n_t, n_pairs=len(pairs))


def scan(seg: Segment, base: SyncConfig, grid: dict, **kw) -> pd.DataFrame:
    """Evaluate `specificity` over a grid of parameter overrides.

    `grid` maps parameter name -> list of values; the scan is one-at-a-time
    around `base` unless a list of dicts is passed under key "configs".
    """
    rows = []
    if "configs" in grid:
        combos = grid["configs"]
    else:
        combos = [{k: v} for k, vals in grid.items() for v in vals]
    for over in combos:
        cfg = base.replace(**over)
        r = specificity(seg, cfg, **kw)
        r.update(over)
        r["period"] = seg.period
        rows.append(r)
    return pd.DataFrame(rows)


def heading_persistence(seg: Segment, cfg: SyncConfig, max_s: float = 8.0) -> float:
    """Median time (s) an agent's own heading stays inside the cmin cone:
    A(delta) = <u(t) . u(t + delta)>; persistence = first delta with A < cmin."""
    ids, team, ux, uy, valid, usable = _prepare(seg, cfg)
    max_lag = int(max_s * cfg.hz)
    out = []
    for r in range(len(ids)):
        a = []
        for lag in range(1, max_lag + 1):
            m = valid[r, :-lag] & valid[r, lag:]
            if m.sum() < 100:
                a.append(np.nan)
                continue
            a.append(float(np.mean((ux[r, :-lag] * ux[r, lag:] + uy[r, :-lag] * uy[r, lag:])[m])))
        a = np.asarray(a)
        below = np.where(a < cfg.cmin)[0]
        out.append((below[0] + 1) / cfg.hz if len(below) else max_s)
    return float(np.nanmedian(out))


def shifted_segment(seg: Segment, rng: np.random.Generator, min_shift_s: float = 300.0) -> Segment:
    """Null copy of a segment: every trajectory (ball included) is circularly
    time-shifted by its own random offset, so each agent keeps its own
    kinematics and presence pattern while every pairwise coupling is destroyed.
    Context masks (ball in play, possession) are left untouched."""
    from copy import copy
    t = seg.n_frames
    lo = int(min_shift_s * seg.hz)
    out = copy(seg)
    out.x, out.y, out.detected = seg.x.copy(), seg.y.copy(), seg.detected.copy()
    for r in range(len(seg.ids)):
        k = int(rng.integers(lo, t - lo)) if t > 2 * lo else int(rng.integers(t // 4, 3 * t // 4))
        out.x[r] = np.roll(seg.x[r], k)
        out.y[r] = np.roll(seg.y[r], k)
        out.detected[r] = np.roll(seg.detected[r], k)
    return out
