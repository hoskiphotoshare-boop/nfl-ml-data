# Player Model — Systematic Hole Audit

_Generated 2026-12-04T02:34:44+00:00_

> Systematic-hole audit of OOF base_pred (expanding-window, seasons 2023-2026). residual = fantasy_points - base_pred. Flag rule: |bias|>=0.5 AND sign consistent across >=2 seasons with n>=30/season. Read-only; no production files changed.

## Anchor (model is healthy)

- Pooled OOF (2023–2026): n=24407, MAE=3.979, bias=+0.031.
- 2026 MAE = 3.947 (matches known-healthy result). Not broken.

## Findings (sorted by severity)

| verdict | slice | n | MAE | bias | 95% CI | seasons consistent |
|---|---|---:|---:|---:|---:|---:|
| **real** | `pos×retmiss:QB|True` | 419 | 6.485 | -2.967 | ±0.713 | 4/4 |
| **real** | `team×pos:DET|RB` | 195 | 5.186 | +2.257 | ±1.075 | 4/4 |
| **real** | `pos×gp:QB|gp5-8` | 204 | 6.377 | -1.56 | ±1.018 | 3/3 |
| **real** | `team×pos:DAL|WR` | 303 | 4.522 | +1.323 | ±0.723 | 4/4 |
| **real** | `team×pos:CIN|WR` | 262 | 4.813 | +1.141 | ±0.852 | 4/4 |
| **real** | `team×pos:ARI|TE` | 161 | 3.075 | +1.124 | ±0.701 | 4/4 |
| **real** | `team×pos:LA|RB` | 159 | 4.516 | +1.099 | ±0.964 | 3/3 |
| **real** | `team×pos:DET|WR` | 280 | 4.417 | +1.089 | ±0.703 | 4/4 |
| **real** | `team×pos:NYJ|TE` | 140 | 2.739 | -1.004 | ±0.593 | 4/4 |
| **real** | `team×pos:CLE|WR` | 294 | 3.685 | -0.981 | ±0.583 | 4/4 |
| **real** | `team×pos:MIN|RB` | 201 | 3.367 | -0.939 | ±0.609 | 4/4 |
| **real** | `pos×retmiss:RB|True` | 809 | 2.882 | -0.872 | ±0.277 | 4/4 |
| **real** | `team×pos:GB|WR` | 324 | 4.311 | +0.847 | ±0.648 | 4/4 |
| **real** | `pos×qbchange:WR|True` | 1041 | 3.591 | -0.519 | ±0.299 | 4/4 |
| **real** | `pos×retmiss:TE|True` | 891 | 2.206 | -0.505 | ±0.209 | 4/4 |
| **likely** | `team×pos:LAC|RB` | 197 | 4.037 | -1.059 | ±0.72 | 3/4 |
| **likely** | `team×pos:HOU|RB` | 218 | 3.972 | -0.855 | ±0.73 | 2/3 |
| **likely** | `team×pos:NYG|WR` | 286 | 3.873 | -0.841 | ±0.598 | 3/4 |
| **likely** | `team×pos:HOU|WR` | 318 | 4.026 | +0.838 | ±0.633 | 3/4 |
| **likely** | `team×pos:SEA|WR` | 280 | 3.793 | +0.673 | ±0.646 | 3/4 |
| **likely** | `team×pos:DEN|TE` | 146 | 2.73 | -0.652 | ±0.567 | 2/3 |
| **likely** | `pos×retmiss:WR|True` | 1194 | 3.152 | -0.651 | ±0.247 | 3/4 |
| **likely** | `team×pos:DET|TE` | 116 | 3.525 | +0.647 | ±0.859 | 2/2 |
| **likely** | `team×pos:BAL|RB` | 208 | 4.363 | +0.602 | ±0.833 | 4/4 |
| **likely** | `team×pos:IND|TE` | 161 | 2.528 | -0.588 | ±0.498 | 2/3 |
| **likely** | `pos×retmiss:QB|False` | 2026 | 6.339 | +0.555 | ±0.346 | 3/4 |
| **noise** | `team×pos:TEN|QB` | 67 | 5.333 | -2.034 | ±1.575 | 0/0 |
| **noise** | `team×pos:CIN|QB` | 72 | 7.873 | +2.022 | ±2.124 | 0/0 |
| **noise** | `team×pos:GB|QB` | 77 | 6.416 | +1.922 | ±1.809 | 0/0 |
| **noise** | `team×pos:HOU|K` | 68 | 3.584 | +1.706 | ±0.95 | 0/0 |
| **noise** | `team×pos:BUF|QB` | 91 | 7.306 | +1.493 | ±1.965 | 0/0 |
| **noise** | `team×pos:CLE|QB` | 83 | 6.737 | -1.428 | ±1.763 | 0/0 |
| **noise** | `team×pos:MIA|QB` | 75 | 6.159 | -1.376 | ±1.655 | 0/0 |
| **noise** | `team×pos:DAL|K` | 63 | 3.2 | +1.349 | ±0.914 | 0/0 |
| **noise** | `team×pos:ATL|QB` | 69 | 6.552 | -1.301 | ±1.887 | 0/0 |
| **noise** | `team×pos:NE|K` | 64 | 3.009 | -1.291 | ±0.835 | 0/0 |
| **noise** | `team×pos:DET|QB` | 73 | 6.086 | +1.286 | ±1.757 | 0/0 |
| **noise** | `team×pos:TB|TE` | 121 | 3.249 | -1.209 | ±0.759 | 1/1 |
| **noise** | `team×pos:PIT|QB` | 82 | 5.414 | -1.101 | ±1.46 | 0/0 |
| **noise** | `team×pos:MIN|QB` | 76 | 6.525 | -1.095 | ±1.762 | 0/0 |
| **noise** | `team×pos:IND|QB` | 72 | 6.057 | -1.076 | ±1.735 | 0/0 |
| **noise** | `team×pos:NO|QB` | 77 | 5.019 | -1.07 | ±1.367 | 0/0 |
| **noise** | `team×pos:SEA|K` | 65 | 2.933 | +1.036 | ±0.959 | 0/0 |

_Per-season bias detail is in `model_audit.json` (each finding's `evidence`)._

## Most credible systematic holes

1. **Availability/injury blindness (under-prediction of returning players).** QB −2.97 (n=419, 4/4 seasons), RB −0.87 (n=809, 4/4), TE −0.51 (n=891, 4/4), WR −0.65 (n=1194, 3/4); WR −0.52 (n=1041, 4/4) on QB change. _Cause:_ no injury/return/QB-change feature in the 31 baseline inputs.
2. **No own-team-strength feature (persistent team×position bias).** DET RB +2.26, DAL WR +1.32, CIN WR +1.14, DET WR +1.09, ARI TE +1.12, GB WR +0.85; NYJ TE −1.00, CLE WR −0.98, MIN RB −0.94 (all 3–4/4 seasons). _Cause:_ only opponent defense rating is available, not own offense volume/pace.
3. **QB games-played 5–8 under-predicted** −1.56 (n=204, 3/3). _Cause hypothesis:_ small-sample career-stage effect; weakest of the 'real' set.

## Interval sanity (report only)

| group | stored q10 | stored q90 | CQR offset | coverage by season |
|---|---:|---:|---:|---|
| QB | -8.964 | 11.163 | 0.619 | 2023:0.775, 2024:0.802, 2025:0.775, 2026:0.8 |
| RB | -5.882 | 7.761 | 0.0 | 2023:0.814, 2024:0.807, 2025:0.808, 2026:0.799 |
| WR | -4.99 | 7.412 | 0.0 | 2023:0.78, 2024:0.767, 2025:0.8, 2026:0.799 |
| TE | -4.645 | 5.903 | 0.0 | 2023:0.818, 2024:0.829, 2025:0.808, 2026:0.799 |
| K | -4.429 | 5.076 | 0.267 | 2023:0.764, 2024:0.764, 2025:0.769, 2026:0.799 |

QB and K under-cover the nominal 80% in most seasons; the CQR offset is a single per-group constant fit on the last training season only (stale).

## Data-coverage holes (experimental state parquet; production 31 are 100% in 2026)

- **2023** (rows 6751): pass_play_participation 87.02%, expected_fantasy_points 83.10%, snap_share 100.00%, target_share 100.00%, carry_share 100.00%.
  - constant (non-null): roster_status, vacated_carry_share, state_roll_vacated_carry_share, state_trend_vacated_carry_share
- **2024** (rows 6795): pass_play_participation 85.92%, expected_fantasy_points 81.63%, snap_share 99.93%, target_share 100.00%, carry_share 100.00%.
  - constant (non-null): roster_status, vacated_target_share, vacated_carry_share, state_roll_vacated_carry_share, state_trend_vacated_carry_share
- **2025** (rows 6969): pass_play_participation 85.01%, expected_fantasy_points 80.36%, snap_share 99.83%, target_share 100.00%, carry_share 100.00%.
  - constant (non-null): injury_status, roster_status, vacated_target_share, vacated_carry_share, state_roll_vacated_target_share, state_trend_vacated_target_share, state_roll_vacated_carry_share, state_trend_vacated_carry_share
- **2026** (rows 4414): pass_play_participation 0.00%, expected_fantasy_points 78.84%, snap_share 99.73%, target_share 100.00%, carry_share 100.00%.
  - fully null: pass_play_participation, route_participation, pressure_rate_right, time_to_throw_right, routes, yards_per_route, first_read_share
  - constant (non-null): injury_status, roster_status, vacated_target_share, vacated_carry_share, state_roll_vacated_target_share, state_trend_vacated_target_share, state_roll_vacated_carry_share, state_trend_vacated_carry_share

All 31 production baseline features are 100% non-null in 2026 (rolling frame), so these gaps only affect the experimental state model.

## Explicitly noise

- Week-bucket (early vs late), snap tier (starter vs backup), rookie vs veteran, home/away, dome/outdoor, short-rest: all |bias|<0.5 and sign-flipping across seasons.
- Single-player patterns (e.g., Herbert 2026) are not treated as systematic.

## Summary / actions

- Production model is healthy overall (pooled OOF MAE 3.979; 2026 MAE 3.947) — do NOT treat it as broken. The holes below are systematic but localized.
- AVAILABILITY BLINDNESS is the #1 hole: the 31 baseline features carry no injury/return/QB-change signal, so players returning from a missed game are systematically UNDER-predicted — QB -2.97 (n=419, 4/4 seasons), RB -0.87 (n=809, 4/4), TE -0.51 (n=891, 4/4), WR -0.65 (n=1194, 3/4); WRs also -0.52 (n=1041, 4/4) when the team's QB changes week-to-week.
- NO OWN-TEAM-STRENGTH FEATURE: the model only sees opponent defense rating, so persistent team×position bias survives every season — DET RB +2.26 (n=195, 4/4), DAL WR +1.32, CIN WR +1.14, DET WR +1.09, ARI TE +1.12, GB WR +0.85, and negative NYJ TE -1.00, CLE WR -0.98, MIN RB -0.94 (all 3-4/4 seasons).
- Add a cheap availability/return flag and a team-offense-strength (or team-volume/pace) feature; these two additions target the only large, season-stable biases. Do NOT hand-tune individual players.
- NO early-vs-late drift and NO cold-start problem: week-bucket (1-4/5-8/9-13/14+), snap-tier (starter vs backup), rookie-vs-veteran, home/away, dome/outdoor and short-rest slices all flip sign across seasons with |bias|<0.5 — treat as noise. Only QB games-played 5-8 is marginally real (-1.56, n=204, 3/3).
- INTERVAL CALIBRATION (report only): stored q10/q90 under-cover for QB (0.764-0.802) and K (0.764-0.799) vs nominal 0.80; the CQR offset is one constant per group (QB 0.619, K 0.267, rest 0) fit on the last training season only, so it is stale and does not adapt per season.
- DATA-COVERAGE (experimental state parquet, NOT the production 31): 2026 has 7 fully-null columns (pass_play_participation, route_participation, pressure_rate_right, time_to_throw_right, routes, yards_per_route, first_read_share) and 8 constant columns (injury_status, roster_status, vacated_target_share, vacated_carry_share + their state_roll/trend) that silently neutralize those features. All 31 production baseline features are 100% populated in 2026, so production is unaffected.

## Update (2026-12-04)

`first_read_share` for 2026 is no longer a coverage hole. nflverse FTN charting
2026 is available, and `src/ingest.py::fetch_ftn_charting` now fetches each
season separately, normalises mixed `UTC`/`Etc/UTC` datetime metadata, and
concatenates. The rebuilt state table has 2026 `first_read_share` at **46.8%**
(2023 47.2%, 2024 47.0%, 2025 47.6%). The remaining 2026 gaps
(`pass_play_participation`, `route_participation`, `routes`,
`pressure_rate_right`, `time_to_throw_right`, `yards_per_route`) are upstream:
the `pbp_participation` 2026 release does not exist yet (checked 2026-12-04).
- Named 2026 state coverage (exact): pass_play_participation 0.0%, expected_fantasy_points 78.84%, snap_share 99.73%, target_share 100%, carry_share 100%.
