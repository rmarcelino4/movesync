"""Null pipeline as a module: `python -m movesync.null <sport> <matches_root> [--out DIR] [--seed N]`.

Writes the same tables as the CLI, computed on independently time-shifted
trajectories (every player, every period, its own random offset): each agent
keeps its own kinematics and presence pattern, every pairwise coupling is
destroyed. Contexts (ball in play, possession, phases) are left untouched.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .aggregate import pair_table, run_match
from .config import SyncConfig
from .context import standard_contexts
from .surrogate import shifted_segment


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m movesync.null")
    ap.add_argument("sport", choices=["football", "basketball"])
    ap.add_argument("root")
    ap.add_argument("--out", default="outputs_null")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--cmin", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=2.0)
    a = ap.parse_args(argv)
    if a.sport == "football":
        from .io.skillcorner_football import HZ, load_match as load
        pat = "*_tracking_extrapolated.jsonl"
    else:
        from .io.skillcorner_basketball import HZ, load_game as load
        pat = "*_tracking_data.jsonl.gz"
    cfg = SyncConfig(hz=HZ, window_s=a.window, cmin=a.cmin, tau_max_s=a.tau)
    rng = np.random.default_rng(a.seed)
    for d in sorted(Path(a.root).glob("*")):
        if not d.is_dir() or d.name.startswith(".") or not list(d.glob(pat)):
            continue
        out = Path(a.out) / a.sport / d.name
        if (out / "pairs.parquet").exists():
            continue
        t0 = time.time()
        m = load(d, verbose=False)
        for per in list(m.segments):
            m.segments[per] = shifted_segment(m.segments[per], rng)
        cps = run_match(m, cfg, verbose=False)
        ctx = {per: standard_contexts(seg, list(m.teams)) for per, seg in m.segments.items()}
        pairs = pair_table(m, cps, cfg, ctx)
        out.mkdir(parents=True, exist_ok=True)
        pairs.to_parquet(out / "pairs.parquet", index=False)
        meta = dict(sport=a.sport, match_id=m.match_id, teams={str(k): v for k, v in m.teams.items()},
                    players=m.players.to_dict(orient="records"), config=cfg.to_dict(),
                    null="independent circular shift per trajectory", seed=a.seed)
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"null {d.name} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
