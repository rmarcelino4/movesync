# movesync

*Work in progress: Analytics Cup 2.0 (SkillCorner × PySport) entry. The final README (≤1000 words, ≤2 figures) will replace this placeholder.*

Pairwise movement synchrony from broadcast tracking data. For every pair of players (and the ball) `movesync` finds the stretches of time in which the two directions of motion are almost perfectly aligned, allowing for a short time delay between them: the *highly correlated segments* of Marcelino et al. (2020, *Chaos, Solitons & Fractals* 138:109831). The sign of the best delay says who leads and who follows.

The package is sport-agnostic. It ships readers for the two SkillCorner open datasets used in the Analytics Cup (A-League football, 10 fps; Liga ACB basketball, 25 fps), a vectorised kernel, surrogate-data tools to choose the parameters for each sport, context masks (ball in play, possession, phase, chance), and tidy per-pair and per-player tables.

## Status of the code

All code in this repository was written for the Analytics Cup 2.0 in October–December 2026. The kernel re-implements the published method of the author's 2020 paper; an earlier, private implementation of that method exists for a different (non-SkillCorner) dataset and was not used or copied here. Only the SkillCorner open data provided for the competition are used.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[fast,viz,stats,dev]"
```

Data are not in the repository. See `scripts/fetch_data.md` for the SkillCorner open data download.
