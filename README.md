# movesync

Pairwise movement synchrony from tracking data, with a direction: for every pair of players `movesync` finds the stretches in which their directions of motion are almost perfectly aligned after a short time delay (the *highly correlated segments* of Marcelino et al., 2020, *Chaos, Solitons & Fractals* 138:109831), and the sign of the best delay says **who moved first**.

The package is sport-agnostic. It ships readers for the SkillCorner open data used in the Analytics Cup 2.0 (A-League football at 10 fps, Liga ACB basketball at 25 fps), a vectorised kernel, surrogate-data tools (circular-shift nulls, parameter scans), context masks (ball in play, possession, phase of play), tidy per-pair and per-player tables, a leadership layer (lead share, team concentration, directed lead networks, PageRank, test-retest ICC) and an animation of any play with arrows pointing to the player who moves first.

Two Analytics Cup entries are built on it and live in their own repositories:
`analytics-cup-2027-football` (every footballer has a stable leadership signature) and
`analytics-cup-2027-basketball` (the ball moves the defence, the floor moves the ball).

## Install

```bash
pip install -e ".[fast,viz,stats,dev]"     # from a clone
pytest
```

Python ≥ 3.10; numpy, pandas, scipy, pyarrow; optional orjson (faster parsing), matplotlib + mplsoccer + mplbasketball (figures and animations), statsmodels/pingouin/scikit-learn (statistics).

## Use

```python
from movesync import SyncConfig
from movesync.io.skillcorner_football import load_match, HZ
from movesync.aggregate import run_match, pair_table, player_table
from movesync.context import standard_contexts
from movesync.leadership import player_profile, consistency

m = load_match("data/matches/1874553")
cfg = SyncConfig(hz=HZ, window_s=2.0, cmin=0.99, tau_max_s=2.0)
couplings = run_match(m, cfg)
contexts = {per: standard_contexts(seg, list(m.teams)) for per, seg in m.segments.items()}
pairs = pair_table(m, couplings, cfg, contexts)      # one row per pair x context
profile = player_profile(pairs, "alive")             # lead share per player (chance 0.5)
```

Command line: `movesync football <match_dir> --out outputs` writes `pairs.parquet`, `players.parquet`, `meta.json`; `python -m movesync.null` writes the same tables on independently time-shifted trajectories (the null model).

Any provider kloppy can load works too:

```python
from kloppy import secondspectrum          # or tracab, sportec, statsperform, skillcorner, ...
from movesync.io.kloppy_adapter import from_kloppy
m = from_kloppy(secondspectrum.load(meta_data=..., raw_data=...))
```

kloppy does not carry the detected/extrapolated flag, so use `SyncConfig(require_detected=False)` there and read the note on broadcast data below.

## What the kernel does

1. heading u(t) = v(t)/|v(t)| from central differences (optional smoothing; undefined below a minimum speed, next to a tracking gap, or when the player is extrapolated rather than detected);
2. for every pair and every delay τ on a grid, the mean of u_i(t)·u_j(t+τ) over a centred window;
3. C_ij(t) = max over τ; a frame is synchronous when C_ij(t) ≥ cmin; τ* > 0 means i moved first.

Parameters are not defaults to trust: `movesync.surrogate` chooses them per dataset against a circular-shift null, and `scripts/diagnostics/` documents why the *amount* of synchrony in smoothed broadcast tracking is only modestly above chance while its *direction* is specific.

## Data

Never in the repository. `python scripts/fetch_data.py --dest data` clones the two SkillCorner open-data repositories and downloads the tracking files (Git LFS objects, fetched over HTTPS and size-checked; no git-lfs needed). Details in `scripts/fetch_data.md`.

## A note on broadcast tracking

Broadcast tracking is smoothed and interpolated, and players out of shot are extrapolated. Two consequences, both measured in `scripts/diagnostics/` and `scripts/sensitivity.py`: the *amount* of synchrony two players show is only modestly above what two unrelated players show by chance, so it is not a safe headline number; the *direction* of synchrony (who moved first) survives an independent circular-shift null and is what the leadership layer builds on. By default only frames in which both players are detected count (`require_detected=True`).

## Status and provenance

All code was written for the Analytics Cup 2.0 (October to December 2026). The kernel re-implements the published 2020 method; an earlier, private implementation of that method for a different (non-SkillCorner) dataset was not used or copied. MIT licence; see `CITATION.cff`.
