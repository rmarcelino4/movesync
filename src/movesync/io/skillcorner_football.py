"""SkillCorner open data, football (A-League 2024/25): reader.

Files per match (folder `data/matches/<id>/`):
  <id>_match.json                  rosters, periods (frame ranges), pitch size
  <id>_tracking_extrapolated.jsonl one object per frame at 10 fps, metres,
                                   pitch-centred; `is_detected` per player
  <id>_phases_of_play.csv          phases (only defined while the ball is in
                                   play) -> the ball-in-play mask and the
                                   team in possession
  <id>_dynamic_events.csv          Game Intelligence events

Trajectory ids are SkillCorner player ids; the ball is BALL_ID.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import BALL_ID, BALL_TEAM
from ..tracking import Match, Segment
from ._json import is_lfs_pointer, iter_jsonl

HZ = 10.0


def _files(match_dir: Path) -> dict:
    mid = match_dir.name
    return {
        "match": match_dir / f"{mid}_match.json",
        "tracking": match_dir / f"{mid}_tracking_extrapolated.jsonl",
        "phases": match_dir / f"{mid}_phases_of_play.csv",
        "events": match_dir / f"{mid}_dynamic_events.csv",
    }


def load_meta(match_dir: str | Path) -> tuple[dict, pd.DataFrame, dict]:
    """match.json -> (raw dict, players DataFrame, teams dict)."""
    match_dir = Path(match_dir)
    raw = json.loads(_files(match_dir)["match"].read_text())
    teams = {int(raw["home_team"]["id"]): raw["home_team"]["name"],
             int(raw["away_team"]["id"]): raw["away_team"]["name"]}
    rows = []
    for p in raw["players"]:
        role = p.get("player_role") or {}
        pt = (p.get("playing_time") or {}).get("total") or {}
        rows.append(dict(
            player_id=int(p["id"]), team_id=int(p["team_id"]),
            name=p.get("short_name") or f'{p.get("first_name","")} {p.get("last_name","")}'.strip(),
            role=role.get("acronym", ""), position_group=role.get("position_group", ""),
            jersey=p.get("number"), minutes=pt.get("minutes_played"),
            start_frame=pt.get("start_frame"), end_frame=pt.get("end_frame"),
        ))
    return raw, pd.DataFrame(rows), teams


def load_phases(match_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(_files(Path(match_dir))["phases"])


def load_events(match_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(_files(Path(match_dir))["events"], low_memory=False)


def load_match(match_dir: str | Path, verbose: bool = True) -> Match:
    match_dir = Path(match_dir)
    f = _files(match_dir)
    if is_lfs_pointer(f["tracking"]):
        raise FileNotFoundError(f"{f['tracking']} is a Git LFS pointer, not data")
    raw, players, teams = load_meta(match_dir)
    home_id = int(raw["home_team"]["id"])
    away_id = int(raw["away_team"]["id"])
    group_to_team = {"home team": home_id, "away team": away_id}
    periods = {int(p["period"]): (int(p["start_frame"]), int(p["end_frame"]))
               for p in raw["match_periods"]}

    # one pass over the tracking file
    store = {per: {"rows": {}, "det": {}, "poss": {}} for per in periods}
    n_lines = 0
    for d in iter_jsonl(f["tracking"]):
        n_lines += 1
        per = d.get("period")
        if per is None or per not in periods:
            continue
        fr = int(d["frame"])
        f0, f1 = periods[per]
        if fr < f0 or fr > f1:
            continue
        k = fr - f0
        st = store[per]
        for p in d.get("player_data") or []:
            x, y = p.get("x"), p.get("y")
            if x is None or y is None:
                continue
            pid = int(p["player_id"])
            st["rows"].setdefault(pid, []).append((k, x, y, 1 if p.get("is_detected") else 0))
        b = d.get("ball_data") or {}
        if b.get("x") is not None and b.get("y") is not None:
            st["rows"].setdefault(BALL_ID, []).append((k, b["x"], b["y"], 1 if b.get("is_detected") else 0))
        poss = d.get("possession") or {}
        g = poss.get("group")
        if g in group_to_team:
            st["poss"][k] = group_to_team[g]

    phases = load_phases(match_dir)
    team_of = dict(zip(players.player_id, players.team_id))
    match = Match(sport="football", match_id=int(raw["id"]), teams=teams, players=players,
                  meta=dict(pitch_length=raw.get("pitch_length"), pitch_width=raw.get("pitch_width"),
                            home_team_id=home_id, away_team_id=away_id, periods=periods,
                            date=raw.get("date_time")))
    for per, (f0, f1) in sorted(periods.items()):
        st = store[per]
        n = f1 - f0 + 1
        ids = np.array(sorted(st["rows"]), dtype=np.int64)
        x = np.full((len(ids), n), np.nan, dtype=np.float32)
        y = np.full((len(ids), n), np.nan, dtype=np.float32)
        det = np.zeros((len(ids), n), dtype=bool)
        for i, pid in enumerate(ids):
            arr = np.asarray(st["rows"][pid], dtype=np.float64)
            k = arr[:, 0].astype(np.int64)
            x[i, k] = arr[:, 1]
            y[i, k] = arr[:, 2]
            det[i, k] = arr[:, 3] > 0
        team = np.array([team_of.get(int(p), BALL_TEAM if p == BALL_ID else -2) for p in ids], dtype=np.int64)
        possession = np.full(n, -1, dtype=np.int64)
        for k, t in st["poss"].items():
            possession[k] = t
        ph = phases[phases.period == per]
        seg = Segment(period=per, hz=HZ, frame0=f0, ids=ids, team=team, x=x, y=y, detected=det,
                      alive=np.zeros(n, dtype=bool), possession=possession)
        seg.alive = seg.interval_mask(ph.frame_start.to_numpy(), ph.frame_end.to_numpy())
        # possession from phases where the per-frame flag is missing
        pm = np.full(n, -1, dtype=np.int64)
        for _, r in ph.iterrows():
            a, b = int(r.frame_start) - f0, int(r.frame_end) - f0
            pm[max(a, 0):min(b, n - 1) + 1] = int(r.team_in_possession_id)
        seg.possession = np.where(seg.possession >= 0, seg.possession, pm)
        seg.extra["phases"] = ph.reset_index(drop=True)
        match.segments[per] = seg
    if verbose:
        print(f"[football] match {match.match_id}: {n_lines:,} frames read; "
              + "; ".join(f"P{s.period} {s.n_frames} fr, alive {s.alive.mean():.0%}, "
                          f"detected {s.summary()['detected_fraction']:.0%}" for s in match.segments.values()))
    return match


# ----------------------------------------------------------------------------
# role groups
# ----------------------------------------------------------------------------
#: SkillCorner role acronym -> coarse role group
ROLE_GROUPS = {"GK": "GK", "LCB": "CB", "RCB": "CB", "CB": "CB", "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
               "LDM": "DM", "RDM": "DM", "DM": "DM", "CDM": "DM", "LCM": "CM", "RCM": "CM", "CM": "CM",
               "AM": "AM", "CAM": "AM", "LM": "WM", "RM": "WM", "LW": "W", "RW": "W",
               "CF": "ST", "ST": "ST", "LF": "ST", "RF": "ST"}
#: SkillCorner season-aggregate position_group -> coarse role group
POSITION_GROUPS = {"Goalkeeper": "GK", "Central Defender": "CB", "Full Back": "FB", "Wide Defender": "FB",
                   "Defensive Midfield": "DM", "Midfield": "CM", "Central Midfield": "CM", "Attacking Midfield": "AM",
                   "Wide Midfield": "WM", "Wide Attacker": "W", "Winger": "W", "Striker": "ST",
                   "Center Forward": "ST", "Forward": "ST"}


def season_role_groups(aggregates_csv: str | Path) -> dict[int, str]:
    """player_id -> role group from a season physical-aggregates CSV (used for
    substitutes, whose match.json role is 'SUB' with position group 'Other')."""
    p = Path(aggregates_csv)
    if not p.exists():
        return {}
    ag = pd.read_csv(p, usecols=["player_id", "position_group"])
    return {int(r.player_id): POSITION_GROUPS.get(r.position_group, "?") for r in ag.itertuples()}


def role_groups(players_meta: list[dict] | pd.DataFrame, fallback: dict[int, str] | None = None) -> dict[int, str]:
    """player_id -> role group for a match's players (records from meta.json or
    the `players` DataFrame), using `fallback` for substitutes/unknowns."""
    fallback = fallback or {}
    recs = players_meta.to_dict(orient="records") if isinstance(players_meta, pd.DataFrame) else players_meta
    out = {}
    for p in recs:
        pid = int(p["player_id"])
        r = ROLE_GROUPS.get(p.get("role", ""), "")
        if not r or p.get("role") == "SUB":
            r = fallback.get(pid, "?")
        out[pid] = r
    return out
