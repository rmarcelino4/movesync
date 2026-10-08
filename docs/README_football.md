# Who moves whom: every footballer has a leadership signature

*Analytics Cup 2.0 entry, football (A-League 2024/25). Draft README, numbers from the 20-match open data; to be frozen with the final run.*

## The question

Tracking data tells us where players are. It rarely tells us who **initiates** movement and who **responds**. When a defensive line steps up, somebody moved first. When two midfielders drop together, one of them is reacting to the other. This project reads that direction of influence from broadcast tracking, for every pair of players, and asks a simple question: is "who moves whom" a stable property of the player?

## The method in one paragraph

For every pair of players we compare their directions of motion over a short window (2 s) and allow a time delay of up to ±2 s between them. When the two directions align almost perfectly (correlation ≥ 0.99), the pair is in a *highly correlated segment*; the sign of the best delay says who moved first (Marcelino et al., 2020, *Chaos, Solitons & Fractals*). Pooled over a match, each player gets a **lead share**: the fraction of synchronous time in which they moved first, against teammates and against opponents, in and out of possession. Chance is exactly 0.5. `movesync` implements this for SkillCorner's football (10 fps) and basketball (25 fps) formats with one kernel.

Two methodological points matter and are tested, not assumed. First, broadcast tracking is heavily smoothed, so the *amount* of synchrony is only 1.3 to 2× what two unrelated players produce by chance; we therefore never use it as a headline. Second, the *direction* of synchrony is specific: when every player is circularly time-shifted by an independent offset (which keeps each player's own kinematics and destroys all coordination), every result below collapses to chance.

![Figure 1: arrows point to the player who moves first](outputs/media/play_lowblock.gif)

*Figure 1. Ten seconds of a low block. An arrow points to the player who moves first (ringed); its tail is the player who follows. Only runs of 2 s or more are drawn.*

## What we found

**Leadership has a role anatomy (Fig. 2A).** Goalkeepers and centre backs move first; strikers, wingers and attacking midfielders follow, and the pattern is strongest in the team's own possession, where the line stepping up moves everybody else (centre backs 0.56, strikers 0.47). The anatomy also depends on the phase: a deep block is pulled from the back (centre backs 0.57, goalkeeper 0.69), a defensive transition from the front (strikers 0.57 to 0.64).

**It is a stable individual signature (Fig. 2B, C).** Across a player's first three matches the lead share has a test-retest reliability of ICC 0.42 to 0.52 for the in-possession dimensions (95% CI 0.28 to 0.61, n = 99 players), and a player's second match correlates 0.49 with their first (n = 170). Out of possession, leadership is more situational (ICC 0.17 to 0.27). A player can be recognised from one match's six-number profile among 170 candidates five times more often than chance. Under the shifted null all of these fall to zero.

**Teams differ in how concentrated leadership is.** The top player holds 12.5% of a team's lead time (6.5% if uniform; Gini 0.32), but the directed network itself is only weakly stable from match to match (r = 0.15): the signature belongs to the player, not to the line-up.

![Figure 2](outputs/figures/fig2_football.png)

*Figure 2. (A) Lead share vs teammates by role, own and opponent possession, bootstrap 95% CI. (B) Reliability across three matches of each profile dimension, real data vs the independently shifted null. (C) Lead share vs teammates, first vs second match.*

## Why it matters

Coaches know who their "organisers" are; this gives them a number for it, from video alone, in both phases, and a way to see whether a signing's leadership profile fits the role they are bought for. For analysts, it adds a direction to pairwise coordination, which proximity, pitch control and pressing metrics do not carry. For researchers, the null-model result is a caution about reading synchrony counts from smoothed broadcast tracking.

## Reproduce

```bash
git clone <repo> && cd movesync
python -m venv .venv && source .venv/bin/activate
pip install -e ".[fast,viz,stats,dev]"
# fetch the SkillCorner open data (see scripts/fetch_data.md), then:
scripts/run_all.sh                       # kernel + tables, 30 games, ~15 min
python scripts/run_null.py football ../opendata-master/data/matches
python scripts/analysis_football.py && python scripts/analysis_signature.py
python scripts/analysis_signature.py --root outputs_null/football --tag _null
python scripts/figures.py && python scripts/make_play_animation.py <match_dir>
pytest
```

Everything runs on CPU in a clean environment (Python ≥ 3.10; numpy, pandas, scipy, pyarrow; matplotlib and mplsoccer for figures). Only the SkillCorner open data are used. All code was written for this competition; the kernel re-implements the author's published 2020 method, and an earlier private implementation for a different dataset was neither used nor copied.

## Licence and citation

MIT. Please cite this repository and Marcelino et al. (2020), doi:10.1016/j.chaos.2020.109831.
