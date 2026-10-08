"""SkillCorner body pose -> per-player orientation angles aligned to the tracking grid.

The pose file (25 fps, one JSON object per frame, ~3.3 GB per match) carries 29
joints per detected player. This module streams it once and keeps, per player
and pose frame, three yaw angles in the pitch frame (radians, 0 = +x, counter-
clockwise):

  head_yaw       from the ear midpoint towards the nose (fallback: eyes);
  shoulders_yaw  normal to the left->right shoulder line, oriented towards the
                 side the nose points to (the player's chest direction);
  hips_yaw       normal to the hip line, oriented like the shoulders.

Each angle comes with the mean p90 error (cm) of the joints it used. Pose
frames map to tracking frames (10 fps) as tracking_frame = pose_frame / 2.5,
rounded; the output keeps the pose frame closest to each tracking frame.

    python -m movesync.pose <match.jsonl | .jsonl.zip | .jsonl.gz> --out pose_1925299.parquet
"""

from __future__ import annotations

import argparse
import gzip
import io
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .io._json import loads

POSE_FPS, TRACKING_FPS = 25.0, 10.0


def _open(path: Path):
    if path.suffix == ".zip":
        zf = zipfile.ZipFile(path)
        name = next(n for n in zf.namelist() if n.endswith(".jsonl"))
        return zf.open(name)
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")


def _yaw(dx: float, dy: float) -> float:
    return math.atan2(dy, dx)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def angles_from_joints(j: dict) -> dict | None:
    """Head, shoulders and hips yaw (pitch frame) from one player's joints dict."""
    def xy(name):
        v = j.get(name)
        return (v["xyz"][0], v["xyz"][1], v.get("p90_mae_cm", np.nan)) if v and v.get("xyz") else None
    nose, le, re, ley, rey = xy("nose"), xy("lEar"), xy("rEar"), xy("lEye"), xy("rEye")
    ls, rs, lh, rh = xy("lShoulder"), xy("rShoulder"), xy("lHip"), xy("rHip")
    out = {}
    # head: ear midpoint -> nose
    if nose and le and re:
        mx, my = (le[0] + re[0]) / 2, (le[1] + re[1]) / 2
        out["head_yaw"] = _yaw(nose[0] - mx, nose[1] - my); out["head_err"] = float(np.nanmean([nose[2], le[2], re[2]]))
    elif nose and ley and rey:
        mx, my = (ley[0] + rey[0]) / 2, (ley[1] + rey[1]) / 2
        out["head_yaw"] = _yaw(nose[0] - mx, nose[1] - my); out["head_err"] = float(np.nanmean([nose[2], ley[2], rey[2]]))
    # shoulders: normal to the l->r line; the chest faces the side where the head points
    if ls and rs:
        ax, ay = rs[0] - ls[0], rs[1] - ls[1]
        n1 = _yaw(-ay, ax); n2 = _wrap(n1 + math.pi)
        ref = out.get("head_yaw")
        if ref is None and nose:
            cx, cy = (ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2
            ref = _yaw(nose[0] - cx, nose[1] - cy)
        if ref is not None:
            out["shoulders_yaw"] = n1 if abs(_wrap(n1 - ref)) <= abs(_wrap(n2 - ref)) else n2
            out["shoulders_err"] = float(np.nanmean([ls[2], rs[2]]))
    if lh and rh and "shoulders_yaw" in out:
        ax, ay = rh[0] - lh[0], rh[1] - lh[1]
        n1 = _yaw(-ay, ax); n2 = _wrap(n1 + math.pi)
        out["hips_yaw"] = n1 if abs(_wrap(n1 - out["shoulders_yaw"])) <= abs(_wrap(n2 - out["shoulders_yaw"])) else n2
        out["hips_err"] = float(np.nanmean([lh[2], rh[2]]))
    return out or None


def extract(path: str | Path, verbose: bool = True, limit: int | None = None) -> pd.DataFrame:
    """Stream a pose file -> DataFrame (pose_frame, tracking_frame, period, player_id, x, y, angles, errors)."""
    path = Path(path)
    rows, t0, n = [], time.time(), 0
    with _open(path) as f:
        for line in f:
            n += 1
            if limit and n > limit:
                break
            if b'"joints": {' not in line:
                continue
            d = loads(line)
            per = d.get("period")
            if per is None:
                continue
            pf = int(d["frame"])
            tf = int(round(pf / (POSE_FPS / TRACKING_FPS)))
            for p in d.get("player_data") or []:
                j = p.get("joints")
                if not j:
                    continue
                a = angles_from_joints(j)
                if not a:
                    continue
                rows.append(dict(pose_frame=pf, tracking_frame=tf, period=int(per), player_id=int(p["player_id"]),
                                 x=p.get("x"), y=p.get("y"), detected=bool(p.get("is_detected")), **a))
            if verbose and n % 20000 == 0:
                print(f"[pose] {n:,} frames, {len(rows):,} player-frames with angles ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    if len(df):
        # keep the pose frame closest to each tracking frame, per player
        df["dist"] = (df.pose_frame - df.tracking_frame * (POSE_FPS / TRACKING_FPS)).abs()
        df = df.sort_values(["player_id", "tracking_frame", "dist"]).drop_duplicates(["player_id", "tracking_frame"]).drop(columns="dist")
    if verbose:
        print(f"[pose] done: {n:,} frames read, {len(df):,} player x tracking-frame rows ({time.time()-t0:.0f}s)")
    return df.reset_index(drop=True)


def yaw_grids(pose: pd.DataFrame, match) -> dict[int, dict[str, np.ndarray]]:
    """Per period: {"head": (N, T), "shoulders": (N, T), "hips": (N, T)} yaw arrays
    (radians, NaN where unknown) on the match's segment grids."""
    out = {}
    for per, seg in match.segments.items():
        p = pose[pose.period == per]
        row = {int(pid): r for r, pid in enumerate(seg.ids)}
        grids = {k: np.full((len(seg.ids), seg.n_frames), np.nan) for k in ("head", "shoulders", "hips")}
        k = p.tracking_frame.to_numpy() - seg.frame0
        ok = (k >= 0) & (k < seg.n_frames) & p.player_id.isin(row.keys()).to_numpy()
        rows = p.player_id[ok].map(row).to_numpy(); cols = k[ok]
        for key, col in (("head", "head_yaw"), ("shoulders", "shoulders_yaw"), ("hips", "hips_yaw")):
            if col in p:
                grids[key][rows, cols] = p[col].to_numpy()[ok]
        out[per] = grids
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m movesync.pose")
    ap.add_argument("path"); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    df = extract(a.path, limit=a.limit)
    df.to_parquet(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
