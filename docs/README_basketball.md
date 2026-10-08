# Who moves whom: the ball moves the defence, the floor moves the ball

*Analytics Cup 2.0 entry, basketball (Liga Endesa ACB 2025/26). Draft README, numbers from the 10-game open data; to be frozen with the final run.*

## The question

In a possession, who reacts to whom? The intuition is that the ball handler dictates and defenders respond. But off the ball, five players are moving at once, and a pass goes to a player who has already moved. This project reads the direction of influence between every pair of players from broadcast tracking and measures it against SkillCorner's own event tables: who is guarding whom, who is dribbling, driving, screening, closing out.

## The method in one paragraph

For every pair of players we compare their directions of motion over a 2 s window and allow a delay of up to ±2 s. When the two directions align almost perfectly (correlation ≥ 0.99) the pair is in a *highly correlated segment*, and the sign of the best delay says who moved first (Marcelino et al., 2020). Inside any interval given by the event tables (a matchup, a touch, a drive) we count how often the first-named player moved first: the **lead share**, with chance exactly 0.5. `movesync` implements this for SkillCorner's basketball (25 fps) and football (10 fps) formats with one kernel. The *amount* of synchrony in smoothed broadcast tracking is only modestly above what unrelated players produce by chance, so we never use it as a headline; the *direction* is specific, and collapses to chance when players are independently time-shifted.

![Figure 1: arrows point to the player who moves first](outputs/media/drive_114243.gif)

*Figure 1. A drive. An arrow points to the player who moves first (ringed); its tail is the player who follows. Only runs of 2 s or more are drawn.*

## What we found (10 games, 95% CI clustered by game; chance 0.50)

**The more the ball is in your hands, the more you move the defence (Fig. 2A).** A driver moves their defender first 91% of the synchronous time [87, 94]; a dribbler 77% [75, 79]; any attacker against the defender assigned to them 68% [67, 70], with a mean reaction delay of 0.15 s. A screener moves the screener's defender 60% [55, 66]. A defender closing out is reacting to the ball handler 77% of the time.

**The player who receives a pass is the last to move.** Against teammates, a player who has just caught the ball and not dribbled moves first only 38% of the time [33, 43]; against the other defenders, 33% [26, 41]. By the time the ball arrives, the rest of the floor has already reacted to the pass. While dribbling, the handler neither leads nor follows teammates (49%).

**Leadership is a player property within a game (Fig. 2B).** A player's lead share against opponents in the first half correlates 0.27 [0.14, 0.38] with the second half (n = 202 player-games), 0.24 against teammates; Spearman-Brown reliability for a full game 0.39 to 0.42. With 18 teams in 10 games no player repeats across games, so between-game stability is left for a larger sample.

![Figure 2](outputs/figures/fig2_basketball.png)

*Figure 2. (A) Share of synchronous time in which the first-named player moves first, by dyad type. (B) Lead share vs opponents, first vs second half of the same game.*

## Why it matters

The matchup, drive and closeout tables say *what* happened; the delay sign says *who initiated it*, at 25 fps, with a reaction time attached. That is a defensive-reactivity measure for scouting (who gets moved, who moves), a check on screen quality (did the screener actually move the defender), and a description of offensive flow (the ball follows the floor). The method is the same one used for football in the sister entry; one package, two sports.

## Reproduce

```bash
git clone <repo> && cd movesync
python -m venv .venv && source .venv/bin/activate
pip install -e ".[fast,viz,stats,dev]"
# fetch the SkillCorner open data (see scripts/fetch_data.md), then:
python scripts/analysis_basketball.py ../opendata-basketball-main/data/matches   # ~5 min
python scripts/analysis_splithalf.py basketball
python scripts/figures.py && python scripts/make_play_animation_basketball.py <game_dir>
pytest
```

CPU only, clean environment (Python ≥ 3.10; numpy, pandas, scipy, pyarrow; matplotlib and mplbasketball for figures). Only the SkillCorner open data are used. All code was written for this competition; the kernel re-implements the author's published 2020 method; an earlier private implementation for a different dataset was neither used nor copied.

## Licence and citation

MIT. Please cite this repository and Marcelino et al. (2020), doi:10.1016/j.chaos.2020.109831.
