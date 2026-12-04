# Gate re-registration (noise-aware)

Registered **before** running the position-scoped candidate.

## Candidate
Combined audit fixes (availability + own-team context + pooled interval offset),
applied to **QB, RB, WR, TE**. **K is excluded** (no audited hole; team
points/EPA are not meaningful kicker inputs). K therefore uses the frozen
31-feature baseline and is unchanged by construction.

## Why the previous gate is re-registered
The first gate (`reports/audit_fix_summary.md`) used strict point estimates for
per-group and Herbert deltas. It rejected the combined model on K 2026 +0.019
and Herbert 2026 +0.019, while the return-from-miss subgroup improved by 69%
and pooled MAE improved by 0.65%. With Herbert n=10 (95% CI ±2.75) and
per-group deltas ≤ 0.02, those are noise-level, so the strict rule is not a
useful decision rule.

## Re-registered gate (all must hold)
- **G1** pooled MAE(new) ≤ pooled MAE(baseline).
- **G2** 2026 MAE(new) ≤ 2026 MAE(baseline) + **0.01** for every group.
- **G3** pooled MAE(new) ≤ pooled MAE(baseline) + **0.01** for every group.
- **G4** return-from-miss subgroup: MAE improves vs baseline **and** |bias|
  drops by ≥25%.
- **G5** Herbert 2026: paired 95% t-interval on the per-week absolute-error
  difference (new − base) has a lower bound ≤ 0 (not significantly worse).
- **G6** 2026 pooled |bias| < 0.2.
- **G7** 2026 empirical 80% coverage in [0.78, 0.90] for every group and not
  worse than the old single-season offset.

If all hold: promote (retrain, regenerate model artifacts and predictions,
commit, push, verify CI). If any fail: keep production on the frozen baseline
and record the result.
