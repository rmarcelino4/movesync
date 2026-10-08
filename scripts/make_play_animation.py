#!/usr/bin/env python3
"""Prototype of the pitch video: one football phase (defending team's teammate
arrows) rendered as GIF/MP4.
Usage: python scripts/make_play_animation.py <match_dir> [--period 1] [--phase low_block] [--seconds 10] [--out outputs/media/play.gif]
"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig
from movesync.core import pairwise
from movesync.io.skillcorner_football import HZ, load_match
from movesync.viz import animate_pairs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("match_dir"); ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--phase", default="low_block"); ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--out", default="outputs/media/play.gif"); ap.add_argument("--min-run", type=float, default=2.0)
    a = ap.parse_args()
    m = load_match(a.match_dir, verbose=False)
    seg = m.segments[a.period]
    cfg = SyncConfig(hz=HZ, window_s=2.0, cmin=0.99, tau_max_s=2.0)
    cp = pairwise(seg, cfg)
    ph = seg.extra["phases"]
    cand = ph[(ph.team_out_of_possession_phase_type == a.phase) & (ph.duration >= a.seconds + 2)].sort_values("duration", ascending=False)
    if not len(cand):
        raise SystemExit("no phase long enough")
    r = cand.iloc[0]
    f0 = int(r.frame_start) - seg.frame0 + int(1 * HZ)
    f1 = min(f0 + int(a.seconds * HZ), int(r.frame_end) - seg.frame0)
    def_team = [t for t in m.teams if t != int(r.team_in_possession_id)][0]
    colors = {m.meta["home_team_id"]: "#d62828", m.meta["away_team_id"]: "#1d4ed8"}
    jersey = dict(zip(m.players.player_id, m.players.jersey))
    title = f"{m.teams[def_team]} defending in a {a.phase.replace('_', ' ')}: arrows point to the player who moves first (ringed); the tail is the player who follows"
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    animate_pairs(seg, cp, cfg, "football", f0, f1, out, colors, jersey, team_filter=def_team,
                  min_run_frames=int(a.min_run * HZ), title=title,
                  pitch_dims=(m.meta["pitch_length"] or 105, m.meta["pitch_width"] or 68))
    print(f"wrote {out} ({f1-f0} frames, phase index {r['index']}, {m.teams[def_team]} defending)")


if __name__ == "__main__":
    main()
