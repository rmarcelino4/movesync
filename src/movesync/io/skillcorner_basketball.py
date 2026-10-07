"""SkillCorner open data, basketball (Liga ACB 2025/26): reader.

Files per game (folder `data/matches/<gameId>/`):
  <id>_game_data.json         rosters (no positions)
  <id>_tracking_data.jsonl.gz one object per video frame at 25 fps, feet,
                              court-centred; homePlayers/awayPlayers arrays
                              are EMPTY on dead-time frames; `isDetected`,
                              `predError` per player; ball with z
  <id>_dynamic_events.json    20 event tables; `possessions`/`chances` give
                              the team in possession and the lineups,
                              `matchups` who guards whom

Coordinates are converted to metres. One Segment per period (quarter or
overtime), on the continuous video frame grid of that period.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import BALL_ID, BALL_TEAM
from ..tracking import Match, Segment
from ._json import is_lfs_pointer, iter_jsonl

HZ = 25.0
FT = 0.3048


def _files(game_dir: Path) -> dict:
    gid = game_dir.name
    return {
        "game": game_dir / f"{gid}_game_data.json",
        "tracking": game_dir / f"{gid}_tracking_data.jsonl.gz",
        "events": game_dir / f"{gid}_dynamic_events.json",
    }


def load_meta(game_dir: str | Path) -> tuple[dict, pd.DataFrame, dict]:
    game_dir = Path(game_dir)
    raw = json.loads(_files(game_dir)["game"].read_text())
    teams, rows = {}, []
    for side in ("homeTeam", "awayTeam"):
        t = raw[side]
        teams[int(t["teamId"])] = t["teamName"]
        for p in t["players"]:
            rows.append(dict(player_id=int(p["playerId"]), team_id=int(t["teamId"]),
                             name=f'{p.get("firstName","")} {p.get("lastName","")}'.strip(),
                             role="", jersey=p.get("jersey")))
    return raw, pd.DataFrame(rows), teams


def load_events(game_dir: str | Path) -> dict[str, pd.DataFrame]:
    raw = json.loads(_files(Path(game_dir))["events"].read_text())
    return {k: pd.DataFrame(v) for k, v in raw.items()}


def load_game(game_dir: str | Path, verbose: bool = True, events: dict | None = None) -> Match:
    game_dir = Path(game_dir)
    f = _files(game_dir)
    if is_lfs_pointer(f["tracking"]):
        raise FileNotFoundError(f"{f['tracking']} is a Git LFS pointer, not data")
    raw, players, teams = load_meta(game_dir)
    home_id, away_id = int(raw["homeTeam"]["teamId"]), int(raw["awayTeam"]["teamId"])

    store: dict[int, dict] = {}
    n_lines = 0
    for d in iter_jsonl(f["tracking"]):
        n_lines += 1
        per = d.get("period")
        if per is None:
            continue
        fr = int(d["frameIdx"])
        st = store.setdefault(int(per), {"rows": {}, "frames": [], "stopped": {}, "clock": {}})
        st["frames"].append(fr)
        st["stopped"][fr] = bool(d.get("gameClockStopped"))
        st["clock"][fr] = d.get("gameClock")
        for side, tid in (("homePlayers", home_id), ("awayPlayers", away_id)):
            for p in d.get(side) or []:
                xyz = p.get("xyz")
                if not xyz:
                    continue
                st["rows"].setdefault(int(p["playerId"]), []).append(
                    (fr, xyz[0] * FT, xyz[1] * FT, 1 if p.get("isDetected") else 0, p.get("predError", np.nan)))
        b = d.get("ball") or {}
        if b.get("xyz"):
            st["rows"].setdefault(BALL_ID, []).append(
                (fr, b["xyz"][0] * FT, b["xyz"][1] * FT, 1 if b.get("isDetected") else 0, b.get("predError", np.nan)))

    events = events if events is not None else load_events(game_dir)
    poss = events.get("possessions", pd.DataFrame())
    team_of = dict(zip(players.player_id, players.team_id))
    match = Match(sport="basketball", match_id=int(raw["gameId"]), teams=teams, players=players,
                  meta=dict(home_team_id=home_id, away_team_id=away_id, date=raw.get("date"),
                            competition=raw.get("competitionName")))
    for per in sorted(store):
        st = store[per]
        f0, f1 = min(st["frames"]), max(st["frames"])
        n = f1 - f0 + 1
        ids = np.array(sorted(st["rows"]), dtype=np.int64)
        x = np.full((len(ids), n), np.nan, dtype=np.float32)
        y = np.full((len(ids), n), np.nan, dtype=np.float32)
        det = np.zeros((len(ids), n), dtype=bool)
        err = np.full((len(ids), n), np.nan, dtype=np.float32)
        for i, pid in enumerate(ids):
            arr = np.asarray(st["rows"][pid], dtype=np.float64)
            k = arr[:, 0].astype(np.int64) - f0
            x[i, k] = arr[:, 1]
            y[i, k] = arr[:, 2]
            det[i, k] = arr[:, 3] > 0
            err[i, k] = arr[:, 4] * FT
        team = np.array([team_of.get(int(p), BALL_TEAM if p == BALL_ID else -2) for p in ids], dtype=np.int64)
        running = np.zeros(n, dtype=bool)
        clock = np.full(n, np.nan, dtype=np.float32)
        for fr, s in st["stopped"].items():
            running[fr - f0] = not s
        for fr, c in st["clock"].items():
            if c is not None:
                clock[fr - f0] = c
        players_present = np.isfinite(x[ids != BALL_ID]).any(axis=0) if (ids != BALL_ID).any() else np.zeros(n, bool)
        alive = running & players_present
        possession = np.full(n, -1, dtype=np.int64)
        if len(poss):
            pp = poss[poss.period == per]
            for _, r in pp.iterrows():
                a, b = int(r.startFrame) - f0, int(r.endFrame) - f0
                possession[max(a, 0):min(b, n - 1) + 1] = int(r.offTeamId)
        seg = Segment(period=per, hz=HZ, frame0=f0, ids=ids, team=team, x=x, y=y, detected=det,
                      alive=alive, possession=possession,
                      extra=dict(pred_error=err, game_clock=clock, running=running))
        match.segments[per] = seg
    match.meta["events"] = events
    if verbose:
        print(f"[basketball] game {match.match_id}: {n_lines:,} frames read; "
              + "; ".join(f"P{s.period} {s.n_frames} fr, alive {s.alive.mean():.0%}, "
                          f"detected {s.summary()['detected_fraction']:.0%}" for s in match.segments.values()))
    return match
