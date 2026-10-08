#!/usr/bin/env python3
"""Null pipeline: the CLI tables recomputed on circularly shifted trajectories
(each player shifted independently). Same contexts, same config.
Usage: python scripts/run_null.py football <matches_root> [--out outputs_null] [--seed 11]
(writes <out>/<sport>/<id>/pairs.parquet like the CLI does)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync import SyncConfig
from movesync.aggregate import pair_table, run_match
from movesync.context import standard_contexts
from movesync.surrogate import shifted_segment


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("sport"); ap.add_argument("root")
    ap.add_argument("--out", default="outputs_null"); ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    if a.sport == "football":
        from movesync.io.skillcorner_football import HZ, load_match as load
        pat = "*_tracking_extrapolated.jsonl"
    else:
        from movesync.io.skillcorner_basketball import HZ, load_game as load
        pat = "*_tracking_data.jsonl.gz"
    cfg = SyncConfig(hz=HZ, window_s=2.0, cmin=0.99, tau_max_s=2.0)
    rng = np.random.default_rng(a.seed)
    for d in sorted(Path(a.root).glob("*")):
        if not d.is_dir() or d.name.startswith("."):
            continue
        if not list(d.glob(pat)):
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
                    players=m.players.to_dict(orient="records"), config=cfg.to_dict(), null="independent circular shift", seed=a.seed)
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"null {d.name} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
