"""Sport-agnostic tracking containers.

A `Segment` is one continuous stretch of play (a football half, a basketball
quarter) on a uniform frame grid. A `Match` is a set of segments plus the
roster. Readers in `movesync.io` map provider formats onto these.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import BALL_ID, BALL_TEAM


@dataclass
class Segment:
    period: int
    hz: float
    frame0: int                  # provider frame index of column 0
    ids: np.ndarray              # (N,) int64 trajectory ids (BALL_ID for the ball)
    team: np.ndarray             # (N,) int64 team id per trajectory (BALL_TEAM for the ball)
    x: np.ndarray                # (N, T) float32 metres, NaN when absent
    y: np.ndarray                # (N, T) float32
    detected: np.ndarray         # (N, T) bool, True when seen by the camera (not extrapolated)
    alive: np.ndarray            # (T,) bool, ball in play
    possession: np.ndarray       # (T,) int64 team id in possession, -1 unknown
    extra: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.x.shape[1])

    @property
    def present(self) -> np.ndarray:
        return np.isfinite(self.x) & np.isfinite(self.y)

    def frames_to_cols(self, frames) -> np.ndarray:
        """Provider frame indices -> column indices (clipped to the grid)."""
        k = np.asarray(frames, dtype=np.int64) - self.frame0
        return np.clip(k, 0, self.n_frames - 1)

    def interval_mask(self, starts, ends) -> np.ndarray:
        """True on columns inside any [start, end] provider-frame interval."""
        m = np.zeros(self.n_frames, dtype=bool)
        s = np.asarray(starts, dtype=np.int64) - self.frame0
        e = np.asarray(ends, dtype=np.int64) - self.frame0
        for a, b in zip(s, e):
            a, b = max(int(a), 0), min(int(b), self.n_frames - 1)
            if b >= a:
                m[a:b + 1] = True
        return m

    def row_of(self, trajectory_id: int) -> int:
        hits = np.where(self.ids == trajectory_id)[0]
        if not len(hits):
            raise KeyError(trajectory_id)
        return int(hits[0])

    def summary(self) -> dict:
        pres = self.present
        players = self.ids != BALL_ID
        return dict(
            period=self.period, n_frames=self.n_frames, seconds=self.n_frames / self.hz,
            n_trajectories=int(players.sum()),
            alive_fraction=float(self.alive.mean()) if self.n_frames else np.nan,
            detected_fraction=float(self.detected[players][pres[players]].mean())
            if pres[players].any() else np.nan,
        )


@dataclass
class Match:
    sport: str
    match_id: int
    teams: dict                  # team_id -> name
    players: pd.DataFrame        # columns: player_id, team_id, name, role, jersey
    segments: dict[int, Segment] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def team_of(self, player_id: int) -> int:
        if player_id == BALL_ID:
            return BALL_TEAM
        r = self.players.loc[self.players.player_id == player_id, "team_id"]
        return int(r.iloc[0]) if len(r) else -2

    def name_of(self, player_id: int) -> str:
        if player_id == BALL_ID:
            return "ball"
        r = self.players.loc[self.players.player_id == player_id, "name"]
        return str(r.iloc[0]) if len(r) else str(player_id)

    def role_of(self, player_id: int) -> str:
        r = self.players.loc[self.players.player_id == player_id, "role"]
        return str(r.iloc[0]) if len(r) else ""

    def opponent_of(self, team_id: int) -> int:
        others = [t for t in self.teams if t != team_id]
        return int(others[0]) if len(others) == 1 else -2

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([s.summary() for s in self.segments.values()])


def moving_average(a: np.ndarray, w: int) -> np.ndarray:
    """Centred moving average along the last axis that ignores NaN (NaN stays
    NaN where the centre sample is missing). w <= 1 returns `a` unchanged."""
    if w <= 1:
        return a
    if w % 2 == 0:
        w += 1
    valid = np.isfinite(a)
    filled = np.where(valid, a, 0.0)
    pad = w // 2
    cs = np.cumsum(np.pad(filled, [(0, 0)] * (a.ndim - 1) + [(pad + 1, pad)]), axis=-1)
    cn = np.cumsum(np.pad(valid.astype(np.float64), [(0, 0)] * (a.ndim - 1) + [(pad + 1, pad)]), axis=-1)
    num = cs[..., w:] - cs[..., :-w]
    cnt = cn[..., w:] - cn[..., :-w]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / cnt
    out[~valid] = np.nan
    return out
