"""Kernel tests on synthetic motion: known delay recovery and a null."""

import numpy as np

from movesync import SyncConfig, headings
from movesync.core import coupling_kernel
from movesync.tracking import Segment, moving_average
from movesync.core import pairwise


def _wiggly_path(n, hz, rng, seed_angle=0.0):
    """Random-walk heading with slow turns; returns x, y."""
    ang = seed_angle + np.cumsum(rng.normal(0, 0.15, n)) / np.sqrt(hz)
    speed = 3.0
    vx, vy = speed * np.cos(ang), speed * np.sin(ang)
    return np.cumsum(vx) / hz, np.cumsum(vy) / hz


def test_recovers_known_delay():
    hz, n, lag = 10.0, 3000, 4           # j repeats i 0.4 s later
    rng = np.random.default_rng(1)
    x, y = _wiggly_path(n, hz, rng)
    xj = np.roll(x, lag) + 5.0
    yj = np.roll(y, lag) + 3.0
    X = np.vstack([x, xj]).astype(np.float32)
    Y = np.vstack([y, yj]).astype(np.float32)
    cfg = SyncConfig(hz=hz, window_s=2.0, cmin=0.99, tau_step_s=0.1)
    ux, uy, valid = headings(X, Y, hz)
    c, tau, defined = coupling_kernel(ux, uy, valid, np.array([[0, 1]]), cfg)
    mid = slice(200, n - 200)
    assert np.median(c[0, mid]) > 0.995
    assert np.median(tau[0, mid]) == lag          # i leads by +lag frames
    assert defined[0, mid].mean() > 0.99


def test_independent_paths_rarely_sync():
    hz, n = 10.0, 6000
    rng = np.random.default_rng(2)
    x1, y1 = _wiggly_path(n, hz, rng, 0.0)
    x2, y2 = _wiggly_path(n, hz, rng, 2.0)
    X = np.vstack([x1, x2]).astype(np.float32)
    Y = np.vstack([y1, y2]).astype(np.float32)
    cfg = SyncConfig(hz=hz, window_s=2.0, cmin=0.99)
    ux, uy, valid = headings(X, Y, hz)
    c, tau, defined = coupling_kernel(ux, uy, valid, np.array([[0, 1]]), cfg)
    assert (c[0] >= cfg.cmin).mean() < 0.15


def test_pairwise_on_segment_handles_gaps_and_detection():
    hz, n = 10.0, 1000
    rng = np.random.default_rng(3)
    x, y = _wiggly_path(n, hz, rng)
    X = np.vstack([x, x + 1, x - 1]).astype(np.float32)
    Y = np.vstack([y, y + 1, y - 1]).astype(np.float32)
    X[1, 400:450] = np.nan                      # a tracking gap
    det = np.ones_like(X, dtype=bool)
    det[2, :500] = False                        # extrapolated first half
    seg = Segment(period=1, hz=hz, frame0=0, ids=np.array([10, 11, 12]), team=np.array([1, 1, 2]),
                  x=X, y=Y, detected=det, alive=np.ones(n, bool), possession=np.full(n, 1))
    cfg = SyncConfig(hz=hz, require_detected=True)
    cp = pairwise(seg, cfg)
    assert cp.n_pairs == 3
    k = [tuple(p) for p in cp.pairs].index((10, 11))
    assert not cp.together[k, 400:450].any()
    k2 = [tuple(p) for p in cp.pairs].index((10, 12))
    assert not cp.together[k2, :500].any() and cp.together[k2, 600:].all()
    assert cp.sync(cfg.cmin)[k2, 600:900].mean() > 0.9   # identical motion once detected


def test_moving_average_keeps_nan_and_centres():
    a = np.array([[1.0, 2.0, np.nan, 4.0, 5.0]])
    out = moving_average(a, 3)
    assert np.isnan(out[0, 2])
    assert np.isclose(out[0, 1], 1.5)       # (1+2)/2, NaN ignored
    assert np.isclose(out[0, 0], 1.5)
