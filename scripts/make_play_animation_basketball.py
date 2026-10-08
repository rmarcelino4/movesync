#!/usr/bin/env python3
"""Prototype of the court video: one drive, arrows between opponents (the
driver moves the defence), rendered as GIF/MP4.
Usage: python scripts/make_play_animation_basketball.py <game_dir> [--drive-index N] [--before 3 --after 2] [--out outputs/media/drive.gif]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig
from movesync.core import pairwise
from movesync.io.skillcorner_basketball import HZ, load_game
from movesync.viz import animate_pairs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("game_dir"); ap.add_argument("--drive-index", type=int, default=None)
    ap.add_argument("--before", type=float, default=3.0); ap.add_argument("--after", type=float, default=2.0)
    ap.add_argument("--out", default="outputs/media/drive.gif"); ap.add_argument("--min-run", type=float, default=2.0)
    ap.add_argument("--relation", default="opponents")
    a = ap.parse_args()
    m = load_game(a.game_dir, verbose=False)
    drives = m.meta["events"]["drives"].copy(); drives["dur"] = (drives.endFrame - drives.startFrame) / HZ
    d = drives.loc[a.drive_index] if a.drive_index is not None else drives.sort_values("dur", ascending=False).iloc[0]
    seg = m.segments[int(d.period)]
    cfg = SyncConfig(hz=HZ, window_s=2.0, cmin=0.99, tau_max_s=2.0)
    cp = pairwise(seg, cfg)
    f0 = max(int(d.startFrame) - seg.frame0 - int(a.before * HZ), 0)
    f1 = min(int(d.endFrame) - seg.frame0 + int(a.after * HZ), seg.n_frames - 1)
    colors = {m.meta["home_team_id"]: "#d62828", m.meta["away_team_id"]: "#1d4ed8"}
    jersey = dict(zip(m.players.player_id, m.players.jersey))
    off = m.teams[int(d.offTeamId)]
    title = f"{off} drive ({d.endType}): arrows point to the player who moves first (ringed); the tail is the player who follows"
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    animate_pairs(seg, cp, cfg, "basketball", f0, f1, out, colors, jersey, relation=a.relation,
                  min_run_frames=int(a.min_run * HZ), title=title, trail_s=1.0, figsize=(10, 6), fps=25)
    print(f"wrote {out} ({f1-f0} frames, drive {d.name}, period {d.period}, handler {d.ballhandlerId} vs {d.ballhandlerDefId})")


if __name__ == "__main__":
    main()
