"""Couplings on disk, so that a new question costs seconds, not the kernel.

`couplings_for(match, cfg, cache_dir)` runs the kernel the first time and
stores, per period: the synchrony mask at cfg.cmin (bit-packed), the delay in
frames (int8), the together mask (bit-packed), the pairwise distance
(float16) and the ids. Later calls load in well under a second. The cache
key is the match id and the configuration, so a different window, threshold
or delay range gets its own files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .config import SyncConfig
from .core import Coupling, pairwise
from .tracking import Match


def _key(cfg: SyncConfig) -> str:
    d = {k: v for k, v in cfg.to_dict().items() if k in ("hz", "window_s", "tau_max_s", "tau_step_s", "cmin",
                                                        "smooth_s", "min_speed", "min_valid_fraction", "require_detected", "include_ball")}
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


class CachedCoupling(Coupling):
    """A Coupling restored from the cache: no `cmax`, synchrony fixed at the cached threshold."""

    def __init__(self, period, hz, ids, pairs, pair_rows, sync, tau, together, distance, cmin):
        super().__init__(period=period, hz=hz, ids=ids, pairs=pairs, pair_rows=pair_rows,
                         cmax=None, tau=tau, defined=together, together=together, distance=distance)
        self._sync, self._cmin = sync, cmin

    def sync(self, cmin: float) -> np.ndarray:
        if abs(cmin - self._cmin) > 1e-9:
            raise ValueError(f"cached synchrony was computed at cmin={self._cmin}; asked for {cmin}")
        return self._sync


def save(cp: Coupling, cfg: SyncConfig, path: Path) -> None:
    sync = cp.sync(cfg.cmin)
    np.savez_compressed(path, period=cp.period, hz=cp.hz, ids=cp.ids, pairs=cp.pairs, pair_rows=cp.pair_rows,
                        sync=np.packbits(sync, axis=1), tau=cp.tau.astype(np.int8), together=np.packbits(cp.together, axis=1),
                        distance=(cp.distance.astype(np.float16) if cp.distance is not None else np.zeros((0, 0), np.float16)),
                        n_frames=sync.shape[1], cmin=cfg.cmin)


def load(path: Path) -> CachedCoupling:
    z = np.load(path)
    n = int(z["n_frames"])
    sync = np.unpackbits(z["sync"], axis=1, count=n).astype(bool)
    together = np.unpackbits(z["together"], axis=1, count=n).astype(bool)
    dist = z["distance"].astype(np.float32) if z["distance"].size else None
    return CachedCoupling(int(z["period"]), float(z["hz"]), z["ids"], z["pairs"], z["pair_rows"], sync,
                          z["tau"].astype(np.int16), together, dist, float(z["cmin"]))


def couplings_for(match: Match, cfg: SyncConfig, cache_dir: str | Path, refresh: bool = False,
                  verbose: bool = False) -> dict[int, Coupling]:
    """Kernel once, cache forever (per match id and configuration)."""
    cache_dir = Path(cache_dir) / f"{match.sport}_{match.match_id}_{_key(cfg)}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for per, seg in sorted(match.segments.items()):
        f = cache_dir / f"period_{per}.npz"
        if f.exists() and not refresh:
            out[per] = load(f)
            continue
        cp = pairwise(seg, cfg)
        if cfg.tau_max_frames > 127:
            raise ValueError("delay range exceeds int8 frames; lower tau_max_s or the frame rate for caching")
        save(cp, cfg, f)
        out[per] = load(f)
        if verbose:
            print(f"[cache] period {per}: {cp.n_pairs} pairs cached at {f}")
    return out
