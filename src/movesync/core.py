"""The synchrony kernel.

Steps per segment:
  1. (optional) smooth x, y with a short moving average;
  2. heading u(t) = v(t)/|v(t)| from central differences; undefined when the
     speed is below `min_speed`, next to a tracking gap, or (optionally) when
     the agent is extrapolated rather than detected;
  3. for every unordered pair (i, j) and every delay tau on the grid,
     dot(t) = u_i(t) . u_j(t + tau), averaged over the valid samples of a
     centred window of `window_frames` samples;
  4. C_ij(t) = max over tau; tau*(t) = argmax (earliest tau wins ties).

Everything is vectorised over pairs with cumulative sums, so one segment of
a football half (231 pairs x ~30k frames x 41 delays) runs in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .config import BALL_ID, SyncConfig
from .tracking import Segment, moving_average


# ----------------------------------------------------------------------------
# headings
# ----------------------------------------------------------------------------
def headings(x: np.ndarray, y: np.ndarray, hz: float, smooth_frames: int = 0,
             min_speed: float = 0.0, detected: np.ndarray | None = None):
    """Unit direction-of-motion vectors per trajectory.

    Returns (ux, uy, valid): float32 (N, T) arrays and a bool mask. Frames
    adjacent to a gap inherit NaN from the central difference, so no
    derivative crosses a gap.
    """
    xs = moving_average(x.astype(np.float64), smooth_frames)
    ys = moving_average(y.astype(np.float64), smooth_frames)
    dt = 1.0 / hz
    vx = np.gradient(xs, dt, axis=-1)
    vy = np.gradient(ys, dt, axis=-1)
    speed = np.hypot(vx, vy)
    valid = np.isfinite(speed) & (speed > max(min_speed, 1e-9))
    if detected is not None:
        valid &= detected
    ux = np.zeros(vx.shape, dtype=np.float32)
    uy = np.zeros(vy.shape, dtype=np.float32)
    np.divide(vx, speed, out=ux, where=valid, casting="unsafe")
    np.divide(vy, speed, out=uy, where=valid, casting="unsafe")
    return ux, uy, valid


def _moving_sum(a: np.ndarray, w: int) -> np.ndarray:
    """Centred moving sum along the last axis (odd w), zero padding."""
    pad = w // 2
    cs = np.cumsum(np.pad(a, [(0, 0)] * (a.ndim - 1) + [(pad + 1, pad)]), axis=-1, dtype=np.float64)
    return (cs[..., w:] - cs[..., :-w]).astype(np.float32)


# ----------------------------------------------------------------------------
# result
# ----------------------------------------------------------------------------
@dataclass
class Coupling:
    period: int
    hz: float
    ids: np.ndarray          # (N,) trajectory ids of the segment rows used
    pairs: np.ndarray        # (P, 2) ids (i, j)
    pair_rows: np.ndarray    # (P, 2) row indices into `ids`
    cmax: np.ndarray         # (P, T) float32 best directional correlation
    tau: np.ndarray          # (P, T) int16 best delay in frames (> 0: i leads)
    defined: np.ndarray      # (P, T) bool, C computed at (pair, t)
    together: np.ndarray     # (P, T) bool, both agents usable at t
    distance: np.ndarray | None = None   # (P, T) float32 metres

    def sync(self, cmin: float) -> np.ndarray:
        """Boolean (P, T): highly correlated segment active."""
        return self.defined & (self.cmax >= cmin)

    @property
    def n_pairs(self) -> int:
        return int(len(self.pairs))


# ----------------------------------------------------------------------------
# kernel
# ----------------------------------------------------------------------------
def coupling_kernel(ux, uy, valid, pair_rows: np.ndarray, cfg: SyncConfig):
    """C_ij(t) and tau*(t) for the given row pairs. Returns (cmax, tau, defined)."""
    p = len(pair_rows)
    t_len = ux.shape[1]
    w = cfg.window_frames
    min_cnt = max(1, int(np.ceil(cfg.min_valid_fraction * w)))
    ia, ja = pair_rows[:, 0], pair_rows[:, 1]
    uxi, uyi, vi = ux[ia], uy[ia], valid[ia]
    uxj, uyj, vj = ux[ja], uy[ja], valid[ja]

    cmax = np.full((p, t_len), -np.inf, dtype=np.float32)
    tau = np.zeros((p, t_len), dtype=np.int16)
    dot = np.zeros((p, t_len), dtype=np.float32)
    msk = np.zeros((p, t_len), dtype=np.float32)
    for lag in cfg.lags():
        dot.fill(0.0)
        msk.fill(0.0)
        if lag >= 0:
            si, sj = np.s_[:, :t_len - lag], np.s_[:, lag:]
        else:
            si, sj = np.s_[:, -lag:], np.s_[:, :t_len + lag]
        if t_len - abs(lag) <= 0:
            continue
        both = vi[si] & vj[sj]
        dot[si] = (uxi[si] * uxj[sj] + uyi[si] * uyj[sj]) * both
        msk[si] = both
        num = _moving_sum(dot, w)
        cnt = _moving_sum(msk, w)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = num / cnt
        c[cnt < min_cnt] = -np.inf
        better = c > cmax
        cmax[better] = c[better]
        tau[better] = lag
    defined = np.isfinite(cmax)
    cmax[~defined] = 0.0
    return cmax, tau, defined


def pairwise(seg: Segment, cfg: SyncConfig, pair_rows: np.ndarray | None = None,
             chunk: int = 256, store_distance: bool = True) -> Coupling:
    """Run the kernel on one segment for all (or the given) pairs of rows."""
    keep = np.ones(len(seg.ids), dtype=bool)
    if not cfg.include_ball:
        keep &= seg.ids != BALL_ID
    rows = np.where(keep)[0]
    ids = seg.ids[rows]
    x, y = seg.x[rows], seg.y[rows]
    det = seg.detected[rows] if cfg.require_detected else None
    ux, uy, valid = headings(x, y, cfg.hz, cfg.smooth_frames, cfg.min_speed, det)
    usable = np.isfinite(x) & np.isfinite(y)
    if cfg.require_detected:
        usable &= seg.detected[rows]

    if pair_rows is None:
        pair_rows = np.array(list(combinations(range(len(rows)), 2)), dtype=np.int64)
    else:
        pair_rows = np.asarray(pair_rows, dtype=np.int64)
    if len(pair_rows) == 0:
        raise ValueError("no pairs to process")

    cm, ta, de = [], [], []
    for s in range(0, len(pair_rows), chunk):
        c, t, d = coupling_kernel(ux, uy, valid, pair_rows[s:s + chunk], cfg)
        cm.append(c); ta.append(t); de.append(d)
    ia, ja = pair_rows[:, 0], pair_rows[:, 1]
    together = usable[ia] & usable[ja]
    dist = np.hypot(x[ia] - x[ja], y[ia] - y[ja]).astype(np.float32) if store_distance else None
    return Coupling(
        period=seg.period, hz=cfg.hz, ids=ids, pairs=ids[pair_rows], pair_rows=pair_rows,
        cmax=np.concatenate(cm), tau=np.concatenate(ta), defined=np.concatenate(de),
        together=together, distance=dist,
    )


def run_lengths(mask: np.ndarray) -> np.ndarray:
    """For a boolean (P, T) array, the length (in frames) of the run of True
    values each True element belongs to (0 where False)."""
    p, t = mask.shape
    out = np.zeros((p, t), dtype=np.int32)
    padded = np.zeros((p, t + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    d = np.diff(padded, axis=1)
    for r in range(p):
        starts = np.where(d[r] == 1)[0]
        ends = np.where(d[r] == -1)[0]
        for a, b in zip(starts, ends):
            out[r, a:b] = b - a
    return out


def pair_scores(cp: Coupling, cfg: SyncConfig, mask: np.ndarray | None = None,
                min_run_frames: int = 0, runs: np.ndarray | None = None):
    """Per pair: synchronous frames, frames together, leader/follower frames.

    `min_run_frames` keeps only synchronous runs at least that long (runs are
    measured on the unmasked synchrony signal, then masked; pass `runs` from
    `run_lengths(cp.sync(cmin))` to avoid recomputing it per call). tau > 0 counts
    as i leading, tau < 0 as j leading, tau == 0 as neither.
    """
    sync = cp.sync(cfg.cmin)
    if min_run_frames > 1:
        if runs is None:
            runs = run_lengths(sync)
        sync = sync & (runs >= min_run_frames)
    tog = cp.together
    if mask is not None:
        sync = sync & mask
        tog = tog & mask
    n_sync = sync.sum(1)
    n_tog = tog.sum(1)
    lead_i = (sync & (cp.tau > 0)).sum(1)
    lead_j = (sync & (cp.tau < 0)).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(n_tog > 0, n_sync / np.maximum(n_tog, 1), np.nan)
    return dict(sync_frames=n_sync, frames_together=n_tog, s_ij=s,
                lead_i_frames=lead_i, lead_j_frames=lead_j)
