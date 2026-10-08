"""Visuals: animated play with leader -> follower arrows, and static lead maps.

`animate_pairs` draws one segment window frame by frame: players (jersey
numbers), short trails, the ball, and for every pair that is synchronous at
that frame an arrow that POINTS TO the leader (the player who moves first,
from the sign of tau*), with a ring around that player;
optionally restricted to one team or to a list of pairs. Output: GIF (pillow)
or MP4 (ffmpeg) through matplotlib's animation writers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, PillowWriter
from matplotlib.patches import FancyArrowPatch, Wedge

from .config import BALL_ID, SyncConfig
from .core import Coupling, run_lengths
from .tracking import Segment

FT = 0.3048


def _pitch(sport: str, ax, pitch_length=105.0, pitch_width=68.0):
    if sport == "football":
        from mplsoccer import Pitch
        p = Pitch(pitch_type="custom", pitch_length=pitch_length, pitch_width=pitch_width,
                  pitch_color="white", line_color="#444444", linewidth=1)
        p.draw(ax=ax)
        # mplsoccer custom pitch has origin bottom-left; our data are centred
        return lambda x, y: (x + pitch_length / 2, y + pitch_width / 2)
    else:
        from mplbasketball import Court
        c = Court(court_type="fiba", origin="center", units="m")
        c.draw(ax=ax, orientation="h", showaxis=False, line_color="#444444")
        return lambda x, y: (x, y)


def animate_pairs(seg: Segment, cp: Coupling, cfg: SyncConfig, sport: str, start: int, end: int,
                  out: str | Path, team_colors: dict, jersey: dict | None = None, team_filter: int | None = None,
                  pairs_filter: list | None = None, min_run_frames: int = 0, fps: int | None = None,
                  trail_s: float = 1.5, title: str = "", pitch_dims=(105.0, 68.0), figsize=(10, 6.6), dpi=110,
                  ring_size: float = 18, ring_color: str = "#f4b400", relation: str | None = None,
                  pose: dict | None = None, gaze_len: float = 6.0, gaze_half_angle: float = 30.0, bar_len: float = 3.4):
    """Render frames [start, end) of `seg` with leader -> follower arrows; every
    active leader gets a ring around its marker. `min_run_frames` hides arrows
    from synchronous runs shorter than that (default: show all).

    `pose` (optional): {"head": (N, T) yaw, "shoulders": (N, T) yaw} in radians,
    rows aligned with `seg.ids`, NaN where unknown. Each player then gets a
    translucent wedge of +-`gaze_half_angle` degrees and `gaze_len` metres in
    the direction the head points, and a short bar through the marker along
    the shoulder line (perpendicular to the chest direction)."""
    out = Path(out)
    fps = fps or int(round(seg.hz))
    sync = cp.sync(cfg.cmin) & cp.together
    if min_run_frames > 1:
        sync &= run_lengths(sync) >= min_run_frames
    rows = {int(i): r for r, i in enumerate(seg.ids)}
    keep = np.ones(cp.n_pairs, dtype=bool)
    if team_filter is not None:
        ti = np.array([seg.team[rows[int(i)]] for i in cp.pairs[:, 0]])
        tj = np.array([seg.team[rows[int(j)]] for j in cp.pairs[:, 1]])
        keep &= (ti == team_filter) & (tj == team_filter)
    if relation is not None:
        ti = np.array([seg.team[rows[int(i)]] for i in cp.pairs[:, 0]])
        tj = np.array([seg.team[rows[int(j)]] for j in cp.pairs[:, 1]])
        keep &= (ti == tj) if relation == "teammates" else (ti != tj)
    if pairs_filter is not None:
        pf = {tuple(sorted(p)) for p in pairs_filter}
        keep &= np.array([tuple(sorted((int(i), int(j)))) in pf for i, j in cp.pairs])
    pidx = np.where(keep)[0]

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    to_ax = _pitch(sport, ax, *pitch_dims)
    ax.set_title(title, fontsize=11, loc="left")
    trail = int(trail_s * seg.hz)
    writer = FFMpegWriter(fps=fps, bitrate=2400) if out.suffix == ".mp4" else PillowWriter(fps=fps)
    with writer.saving(fig, str(out), dpi):
        for t in range(start, end):
            for art in list(ax.lines) + list(ax.patches) + list(ax.texts):
                if getattr(art, "_movesync", False):
                    art.remove()
            # players
            for r, pid in enumerate(seg.ids):
                x, y = seg.x[r, t], seg.y[r, t]
                if not np.isfinite(x):
                    continue
                if pid == BALL_ID:
                    ln, = ax.plot(*to_ax(x, y), "o", ms=6, color="black", zorder=6); ln._movesync = True
                    continue
                col = team_colors.get(int(seg.team[r]), "grey")
                a, b = max(start, t - trail), t + 1
                xs, ys = seg.x[r, a:b], seg.y[r, a:b]
                ok = np.isfinite(xs)
                tr, = ax.plot(*to_ax(xs[ok], ys[ok]), "-", color=col, alpha=0.35, lw=1.2, zorder=3); tr._movesync = True
                X, Y = to_ax(x, y)
                if pose is not None:
                    hy = pose["head"][r, t] if "head" in pose else np.nan
                    sy = pose["shoulders"][r, t] if "shoulders" in pose else np.nan
                    if np.isfinite(hy):
                        deg = np.degrees(hy)
                        wd = Wedge((X, Y), gaze_len, deg - gaze_half_angle, deg + gaze_half_angle, facecolor=col,
                                   edgecolor=col, lw=0.6, alpha=0.18, zorder=2)
                        wd._movesync = True; ax.add_patch(wd)
                    if np.isfinite(sy):
                        bx, by = np.cos(sy + np.pi / 2) * bar_len / 2, np.sin(sy + np.pi / 2) * bar_len / 2
                        under, = ax.plot([X - bx, X + bx], [Y - by, Y + by], "-", color="white", lw=4.2, solid_capstyle="round", zorder=4)
                        bar, = ax.plot([X - bx, X + bx], [Y - by, Y + by], "-", color="#222222", lw=2.2, solid_capstyle="round", zorder=4)
                        under._movesync = True; bar._movesync = True
                dot, = ax.plot(X, Y, "o", ms=13, color=col, mec="white", mew=1, zorder=5,
                               alpha=1.0 if seg.detected[r, t] else 0.45); dot._movesync = True
                lab = str((jersey or {}).get(int(pid), ""))
                tx = ax.text(X, Y, lab, ha="center", va="center", fontsize=6.5, color="white", zorder=7, fontweight="bold"); tx._movesync = True
            # arrows leader -> follower, and a ring around every active leader
            leaders = set()
            for k in pidx:
                if not sync[k, t]:
                    continue
                i, j = int(cp.pairs[k, 0]), int(cp.pairs[k, 1])
                lead, foll = (i, j) if cp.tau[k, t] > 0 else (j, i) if cp.tau[k, t] < 0 else (None, None)
                if lead is None:
                    continue
                ri, rj = rows[lead], rows[foll]
                # convention: the arrow POINTS TO the player who moves first (leader); its tail is the follower
                p_follower, p_leader = to_ax(seg.x[rj, t], seg.y[rj, t]), to_ax(seg.x[ri, t], seg.y[ri, t])
                arr = FancyArrowPatch(p_follower, p_leader, arrowstyle="-|>", mutation_scale=14, color="#222222",
                                      lw=1.6, alpha=0.85, zorder=4, shrinkA=8, shrinkB=10)
                arr._movesync = True; ax.add_patch(arr)
                leaders.add(lead)
            for lead in leaders:
                r = rows[lead]
                X, Y = to_ax(seg.x[r, t], seg.y[r, t])
                ring, = ax.plot(X, Y, "o", ms=ring_size, mfc="none", mec=ring_color, mew=2.2, zorder=8)
                ring._movesync = True
            ts = ax.text(0.99, 0.01, f"t = {(t - start) / seg.hz:5.1f} s", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
            ts._movesync = True
            writer.grab_frame()
    plt.close(fig)
    return out
