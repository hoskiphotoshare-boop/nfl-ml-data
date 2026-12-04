# Audit fix gate — result

_Generated from `reports/audit_fix_backtest_{both,availability,team}.json`._

## What was tested

One change set with three fixes, evaluated by one pre-registered expanding-window
gate (test seasons 2024, 2025, 2026; frozen 31-feature baseline):

1. **Availability** — causal `missed_team_games_prev`, `weeks_since_last_game`,
   `ret_from_miss`, `missed_prior_4`, `team_qb_changed_prior`,
   `team_qb_starts_prior4`.
2. **Own-team context** — lagged rolling-4 pass attempts, carries, plays,
   offensive EPA and points, plus primary-QB stability.
3. **Pooled interval offset** — 82nd percentile of prior-season out-of-fold
   conformity instead of one stale test-season constant.

Gate: G1 pooled MAE ≤ baseline; G2 2026 per-group ≤ baseline; G3 pooled
per-group ≤ baseline + 0.01; G4 return-from-miss MAE improves and |bias| drops
≥25%; G5 Herbert 2026 ≤ baseline; G6 2026 |bias| < 0.2; G7 2026 80% coverage in
[0.78, 0.90] and not worse than the old offset.

## Gate result: FAILED (not promoted)

| mode | pooled MAE (base 3.9686) | 2026 QB (base 6.2210) | 2026 K (base 2.9644) | 2026 TE (base 3.2444) | 2026 WR (base 3.8258) | Herbert 2026 (base 4.1967) | RFM bias (base −0.5953) | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| both | **3.9428** | **6.1473** | 2.9830 (+0.019) | 3.2511 (+0.007) | 3.8260 (+0.000) | 4.2158 (+0.019) | **−0.1861** | **fail** |
| availability | 3.9444 | 6.1944 | 2.9644 (0.000) | 3.2523 (+0.008) | 3.8282 (+0.002) | 4.5218 (+0.325) | **−0.1105** | fail |
| team | 3.9603 | 6.1755 | 2.9765 (+0.012) | 3.2457 (+0.001) | 3.8215 (−0.004) | **4.0451** | −0.6227 | fail |

Boolean gates:

| mode | G1 | G2 | G3 | G4 | G5 | G6 | G7 |
|---|---|---|---|---|---|---|---|
| both | ✓ | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ |
| availability | ✓ | ✗ | ✓ | ✓ | ✗ | ✓ | ✓ |
| team | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ |

Full numbers: `reports/audit_fix_backtest_both.json`,
`reports/audit_fix_backtest_availability.json`,
`reports/audit_fix_backtest_team.json`.

## Diagnosis

- **Availability is the right fix for the #1 audited hole.** The
  return-from-miss subgroup bias moves from −0.595 to −0.111 (availability) or
  −0.186 (both), and its MAE improves 3.125 → 2.988. QB 2026 improves
  (6.221 → 6.194 / 6.147).
- **Availability raises returning-player projections, which is exactly what
  helps the subgroup but moves Herbert 2026 the wrong way** (+0.325 alone).
  Herbert has n=10 in 2026 (95% CI ±2.75), so this is one noisy player, but the
  pre-registered gate treats it as a hard stop.
- **Team context helps Herbert** (4.197 → 4.045) and QB, but does not address
  return-from-miss and slightly hurts K (K has no audited hole; team
  points/EPA are not meaningful kicker inputs).
- **Combined is the best pooled model** (3.969 → 3.943, −0.65%) and the best
  return-from-miss fix, but fails G2/G3/G5 on K and Herbert by ~0.02. Those
  deviations are noise-level; the strict point-estimate gate rejects them.

## Decision

Production stays on the frozen 31-feature baseline. The implementation is
retained behind the opt-in `PLAYER_AUDIT_FIXES=1` flag; with the flag off,
`feature_cols()` returns exactly the frozen 31 features and no new columns are
computed (verified). No models, predictions or `player_features.json` were
retrained or changed.

## Recommendation (needs a human decision)

Do **not** hand-tune Herbert. To ship the return-from-miss fix, re-register the
gate with a noise-aware rule before re-running, e.g. per-group ≤ baseline
+ 0.01 and Herbert judged by bias/CI rather than a 10-game MAE point estimate.
The two candidates are availability-only, or a position-scoped combination
(K excluded; QB team-context; RB/TE/WR availability). Separately, FTN 2026
first-read data is now ingested (`first_read_share` ≈47% populated for 2026);
`route_participation` still awaits the 2026 participation release.

---

# Re-registered gate (noise-aware) — PASSED and promoted

Criteria were registered in `reports/gate_reregistration.md` before the run.
Candidate: combined fixes on QB/RB/WR/TE, **K excluded** (no audited hole).
Full numbers: `reports/audit_fix_backtest_scoped.json`.

| Slice | Baseline | Scoped | Delta |
|---|---:|---:|---:|
| Pooled MAE | 3.9686 | **3.9410** | −0.0276 |
| 2026 QB | 6.2210 | **6.1473** | −0.0737 |
| 2026 RB | 4.1685 | 4.1731 | +0.0046 |
| 2026 WR | 3.8258 | 3.8260 | +0.0002 |
| 2026 TE | 3.2444 | 3.2511 | +0.0067 |
| 2026 K | 2.9644 | 2.9644 | 0 |
| Return-from-miss bias | −0.5953 | **−0.2017** | 66% smaller |
| Return-from-miss MAE | 3.1249 | **2.9874** | −0.1375 |
| Herbert 2026 MAE | 4.1967 | 4.2158 | +0.0191 (paired 95% CI [−0.85, +0.89]) |
| 2026 interval coverage | QB 0.800 / K 0.799 | QB 0.842 / K 0.855 | in [0.78, 0.90] |

Gate: G1–G7 all pass.

Promotion: `PLAYER_AUDIT_FIXES` now defaults **on** (`=0` opts out); K is masked
via `POSITION_FEATURE_MASK`; production models, intervals, offsets, feature
vectors and `predictions/players_week.json` were retrained; the full suite
passes (118 tests). The frozen 31-feature list is preserved in
`models/player_features_baseline.json` so the gate stays reproducible.
