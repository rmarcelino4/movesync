# Scripts

| Script | Purpose |
|---|---|
| `run_all.sh` | kernel + tidy tables for every match of both open datasets (`movesync` CLI) |
| `run_null.py` | the same tables on independently time-shifted trajectories (the null model) |
| `sensitivity.py` | headline numbers over a grid of window, threshold and delay range |
| `diagnostics/` | the week-1 pilot and diagnostics that motivated the design (smoothness of broadcast tracking, surrogate specificity, lead/follow tests, marking inference vs matchups) |
| `fetch_data.py` | clone the two SkillCorner open-data repositories and fetch their LFS tracking files (size-checked, no git-lfs needed) |
| `fetch_data.md` | the same, by hand |

The two Analytics Cup entries that use this package live in their own repositories:
`analytics-cup-2027-football` and `analytics-cup-2027-basketball`.
