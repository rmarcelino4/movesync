"""Command-line entry point: `movesync <sport> <match_dir> [--out DIR]`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .aggregate import pair_table, player_table, run_match
from .config import SyncConfig
from .context import standard_contexts


def main(argv=None):
    ap = argparse.ArgumentParser(prog="movesync")
    ap.add_argument("sport", choices=["football", "basketball"])
    ap.add_argument("match_dir")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--window", type=float, default=None)
    ap.add_argument("--cmin", type=float, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--smooth", type=float, default=None)
    ap.add_argument("--min-speed", type=float, default=None)
    a = ap.parse_args(argv)

    if a.sport == "football":
        from .io.skillcorner_football import HZ, load_match
        m = load_match(a.match_dir)
    else:
        from .io.skillcorner_basketball import HZ, load_game
        m = load_game(a.match_dir)
    over = {k: v for k, v in dict(window_s=a.window, cmin=a.cmin, tau_max_s=a.tau, smooth_s=a.smooth,
                                  min_speed=a.min_speed).items() if v is not None}
    cfg = SyncConfig(hz=HZ).replace(**over)
    cps = run_match(m, cfg)
    ctx = {per: standard_contexts(seg, list(m.teams)) for per, seg in m.segments.items()}
    pairs = pair_table(m, cps, cfg, ctx)
    players = player_table(pairs, m, cfg)
    out = Path(a.out) / a.sport / str(m.match_id)
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(out / "pairs.parquet", index=False)
    players.to_parquet(out / "players.parquet", index=False)
    meta = dict(sport=a.sport, match_id=m.match_id, teams={str(k): v for k, v in m.teams.items()},
                players=m.players.to_dict(orient="records"), config=cfg.to_dict(),
                contexts=sorted(set().union(*[set(c) for c in ctx.values()])),
                segments=[s.summary() for s in m.segments.values()], meta={k: v for k, v in m.meta.items() if k != "events"})
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
