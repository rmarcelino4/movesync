"""Context masks: boolean arrays over a segment's frame grid.

Every analysis pooling (ball in play, team in possession, defensive phase,
chance, custom intervals) is an intersection of such masks, passed to the
aggregation layer as `mask=`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .tracking import Segment


def alive(seg: Segment) -> np.ndarray:
    return seg.alive.copy()


def possession(seg: Segment, team_id: int) -> np.ndarray:
    return seg.possession == team_id


def intervals(seg: Segment, df: pd.DataFrame, start_col: str, end_col: str,
              where: pd.Series | None = None) -> np.ndarray:
    """Mask from a table of provider-frame intervals (optionally filtered)."""
    d = df if where is None else df[where]
    return seg.interval_mask(d[start_col].to_numpy(), d[end_col].to_numpy())


def football_phase(seg: Segment, defending_phase: str | None = None,
                   attacking_phase: str | None = None) -> np.ndarray:
    """Frames of a given SkillCorner phase type (defending and/or attacking side)."""
    ph = seg.extra.get("phases")
    if ph is None or not len(ph):
        return np.zeros(seg.n_frames, dtype=bool)
    sel = pd.Series(True, index=ph.index)
    if defending_phase is not None:
        sel &= ph.team_out_of_possession_phase_type == defending_phase
    if attacking_phase is not None:
        sel &= ph.team_in_possession_phase_type == attacking_phase
    return intervals(seg, ph, "frame_start", "frame_end", sel)


def standard_contexts(seg: Segment, team_ids) -> dict[str, np.ndarray]:
    """Common masks: 'all', 'alive', 'poss_<team>' per team (alive-intersected)."""
    out = {"all": np.ones(seg.n_frames, dtype=bool), "alive": alive(seg)}
    for t in team_ids:
        out[f"poss_{t}"] = out["alive"] & possession(seg, int(t))
    return out
