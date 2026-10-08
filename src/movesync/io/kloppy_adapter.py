"""Any provider kloppy can load -> movesync containers.

`from_kloppy(dataset)` turns a kloppy `TrackingDataset` (Second Spectrum,
Tracab, StatsPerform, Sportec, SkillCorner, Metrica, ...) into a `Match` with
one `Segment` per period on a uniform frame grid at the dataset's frame rate.

What kloppy carries and what it does not:
  * coordinates: converted to metres, pitch-centred (ask kloppy for a metric,
    centred coordinate system, e.g. `coordinates="skillcorner"` for the
    SkillCorner open data, or any provider's native metric frame);
  * ball in play: `frame.ball_state` (alive / dead) -> `Segment.alive`;
  * possession: `frame.ball_owning_team` -> `Segment.possession`;
  * detected vs extrapolated: not part of kloppy's model, so `detected` is
    True everywhere; run with `SyncConfig(require_detected=False)` and read
    the caveat in the README about extrapolated positions in broadcast data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BALL_ID, BALL_TEAM
from ..tracking import Match, Segment


def _int_id(value, fallback: int) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return fallback


def from_kloppy(dataset, sport: str = "football", match_id: int | None = None) -> Match:
    """Convert a kloppy TrackingDataset. Coordinates must already be metric and
    pitch-centred (kloppy `coordinates=` argument) or the pitch dimensions are
    used to centre them."""
    md = dataset.metadata
    hz = float(md.frame_rate)
    pdim = md.pitch_dimensions
    x_mid = (pdim.x_dim.min + pdim.x_dim.max) / 2.0 if pdim is not None and pdim.x_dim.min is not None else 0.0
    y_mid = (pdim.y_dim.min + pdim.y_dim.max) / 2.0 if pdim is not None and pdim.y_dim.min is not None else 0.0

    teams, rows, pid_map, team_map = {}, [], {}, {}
    for ti, team in enumerate(md.teams):
        tid = _int_id(team.team_id, 1000 + ti)
        team_map[team.team_id] = tid
        teams[tid] = team.name
        for pi, pl in enumerate(team.players):
            pid = _int_id(pl.player_id, 10_000 * (ti + 1) + pi)
            pid_map[pl.player_id] = pid
            pos = getattr(pl, "starting_position", None)
            rows.append(dict(player_id=pid, team_id=tid, name=pl.name or f"{pl.first_name} {pl.last_name}".strip(),
                             role=str(getattr(pos, "code", pos) or ""), jersey=pl.jersey_no))
    players = pd.DataFrame(rows)

    per_frames: dict[int, list] = {}
    for fr in dataset.records:
        if fr.period is None:
            continue
        per_frames.setdefault(int(fr.period.id), []).append(fr)

    match = Match(sport=sport, match_id=match_id if match_id is not None else _int_id(getattr(md, "game_id", None), 0),
                  teams=teams, players=players, meta=dict(source="kloppy", provider=str(getattr(md, "provider", "")),
                                                        pitch_length=getattr(pdim, "pitch_length", None),
                                                        pitch_width=getattr(pdim, "pitch_width", None)))
    for per, frames in sorted(per_frames.items()):
        # kloppy >= 3.15: frame.timestamp is relative to the start of its period
        cols = np.array([int(round(fr.timestamp.total_seconds() * hz)) for fr in frames])
        cols -= cols.min()
        n = int(cols.max()) + 1
        ids_list = [BALL_ID] + sorted({pid_map.get(p.player_id, _int_id(p.player_id, -2)) for fr in frames for p in fr.players_data})
        ids = np.array(ids_list, dtype=np.int64)
        row = {pid: r for r, pid in enumerate(ids)}
        x = np.full((len(ids), n), np.nan, dtype=np.float32)
        y = np.full((len(ids), n), np.nan, dtype=np.float32)
        alive = np.zeros(n, dtype=bool)
        poss = np.full(n, -1, dtype=np.int64)
        for k, fr in zip(cols, frames):
            if fr.ball_coordinates is not None and fr.ball_coordinates.x is not None:
                x[0, k] = fr.ball_coordinates.x - x_mid
                y[0, k] = fr.ball_coordinates.y - y_mid
            for p, pdata in fr.players_data.items():
                c = pdata.coordinates
                if c is None or c.x is None:
                    continue
                r = row[pid_map.get(p.player_id, _int_id(p.player_id, -2))]
                x[r, k] = c.x - x_mid
                y[r, k] = c.y - y_mid
            bs = getattr(fr, "ball_state", None)
            alive[k] = bool(bs is not None and str(getattr(bs, "value", bs)).lower() == "alive")
            bo = getattr(fr, "ball_owning_team", None)
            if bo is not None:
                poss[k] = team_map.get(bo.team_id, -1)
        team = np.array([BALL_TEAM if pid == BALL_ID else int(players.loc[players.player_id == pid, "team_id"].iloc[0])
                         if (players.player_id == pid).any() else -2 for pid in ids], dtype=np.int64)
        match.segments[per] = Segment(period=per, hz=hz, frame0=int(frames[0].frame_id), ids=ids, team=team, x=x, y=y,
                                      detected=np.ones_like(x, dtype=bool), alive=alive, possession=poss,
                                      extra=dict(note="detected flag not available through kloppy"))
    return match
