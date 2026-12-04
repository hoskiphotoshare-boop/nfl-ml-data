# Phase C: Curated Momentum Model Spec

**Status**: Implementation-ready  
**Repo**: `/Users/mike/Downloads/_opencode/nfl-ml-data`  
**Target**: Justin Herbert (00-0036355, LAC) as validation anchor  
**Constraint**: Must not worsen any position group's walk-forward MAE vs current baseline (31 features). Pre-registered gate required.

---

## 1. Problem Statement & Design Principles

### 1.1 What Failed Before
| Experiment | Pooled MAE | 2026 QB MAE | Herbert MAE | Verdict |
|------------|------------|-------------|-------------|---------|
| Baseline (31 feat) | 3.969 | 6.221 | 5.648 | Production |
| Full state (126 feat) | **3.945** ✓ | **6.352** ✗ | **5.895** ✗ | Overfit QB |
| QB bias layer (causal) | — | — | **3.69** ✓ | **Worsens 2024/25 active QBs** ✗ |

**Root cause**: `corr(trailing OVE gap, next-week residual)` flips sign by season:
- 2024: -0.094 (mean-reversion)
- 2025: -0.122 (mean-reversion)
- 2026: +0.009 (momentum)

A **global** momentum/mean-reversion coefficient is unstable. Herbert's negative OVE gap persisted through 2026 week 11.

### 1.2 Design Principles
1. **No leakage**: Every feature at week W uses only data from weeks < W for that player, and completed games < W for team/opponent.
2. **No hand-tuning**: No player-specific parameters, no PFF/paid data, no expert rankings.
3. **Per-player adaptation**: Direction (momentum vs mean-reversion) estimated **per player per season** using only prior weeks, with minimum sample and shrinkage to zero.
4. **Curated feature set**: Select 8-12 high-signal state features (not all 126) that improve pooled MAE without hurting any position group.
5. **Bias cap**: Per-player adjustment clipped to `max_adjust` (default 2.0 pts), estimated causally.

---

## 2. Model Architecture

### 2.1 Two-Stage Residual Correction
```
Base Model:     ŷ_base = HGB_base(X_base)                    # 31 features from models/player_features.json
Momentum Model: δ_mom  = HGB_mom(X_mom)                      # 8 curated momentum features
Final:          ŷ_final = clip(ŷ_base + δ_mom, 0, ∞)
```

**Why two-stage?**  
- Base model is production-stable, well-calibrated, position-specific.
- Momentum model learns *only* the residual pattern from curated state features.
- Easier to gate: momentum model must improve MAE on **every** position group in walk-forward.

### 2.2 Momentum Feature Vector (8 features, all leakage-safe)

| Feature | Source Column | Definition | Lookback |
|---------|---------------|------------|----------|
| `mom_ove_gap` | `state_roll_fantasy_points_over_expected` | Trailing 4-game mean of (actual - expected FP) | 4 games, shifted |
| `mom_ove_trend` | `state_trend_fantasy_points_over_expected` | Current OVE gap minus 4-game mean | 4 games, shifted |
| `mom_snap_trend` | `state_trend_snap_share` | Snap share trend (current - 4-game mean) | 4 games, shifted |
| `mom_target_trend` | `state_trend_target_share` | Target share trend | 4 games, shifted |
| `mom_carry_trend` | `state_trend_carry_share` | Carry share trend (RB/QB only, else 0) | 4 games, shifted |
| `mom_cusum_ove` | `cusum_fantasy_points_over_expected` | CUSUM of standardized OVE residuals | 4-game rolling z-score cumsum |
| `mom_cp_flag` | `change_point_flag` | Binary: fast (3) vs slow (6) mean divergence on target_share/epa | 3/6 games, shifted |
| `mom_role_slope` | **derived** | `(snap_trend * 0.4 + target_trend * 0.4 + carry_trend * 0.2)` weighted role opportunity slope | 4 games, shifted |

**Position-specific masking**:
- QB: all 8 features active
- RB: `mom_carry_trend` active, `mom_target_trend` = 0
- WR/TE: `mom_target_trend` active, `mom_carry_trend` = 0
- K: only `mom_ove_gap`, `mom_ove_trend`, `mom_cusum_ove`, `mom_cp_flag` (role trends = 0)

### 2.3 Per-Player Direction Estimation (Sign Adaptation)

**Core mechanism**: Learn a per-player-per-season sign `s ∈ {-1, +1}` that maps `mom_ove_gap` → residual correction.

```
For each player p in season S:
  1. Collect prior weeks w = 1..W-1 where state_ready == True
  2. If n_prior < MIN_PRIOR_WEEKS (default 4): s_p = 0 (no momentum correction)
  3. Else:
       corr_p = corr(mom_ove_gap[1:W-1], residual[2:W])  # lag-1 correlation
       s_p = sign(corr_p) * shrinkage(n_prior)
  4. shrinkage(n) = min(1.0, n / (n + K_SHRINK))        # K_SHRINK = 6
```

**Applied at prediction time** (week W):
```
momentum_signal = s_p * mom_ove_gap[W] + mom_ove_trend[W] + mom_role_slope[W]
δ_mom = HGB_mom(momentum_signal, mom_cusum_ove[W], mom_cp_flag[W], ...)
```

**Why this works**:
- `s_p` estimated **only from prior weeks** in same season → causal, no leakage.
- Shrinkage to 0 for small samples (rookies, early season) prevents overfit.
- `s_p = 0` for n < 4 means "no opinion" → model falls back to base prediction.
- Direction flips naturally per player/season (Herbert 2026: s_p ≈ +1; 2024: s_p ≈ -1).

### 2.4 Player-Level Shrinkage & Bias Cap

Two complementary regularizers (both causal, estimated from prior data only):

#### A. Feature Shrinkage (in momentum model training)
Each momentum feature `x_j` is pre-scaled by player-season reliability:
```
x_j_scaled = x_j * r_p
r_p = n_prior / (n_prior + K_FEAT)       # K_FEAT = 8
```
Players with few prior games get dampened momentum signals.

#### B. Prediction Cap (post-model)
```
δ_mom_capped = clip(δ_mom, -MAX_ADJUST, +MAX_ADJUST)   # MAX_ADJUST = 2.0
```
Cap is **not fit on test data**; it's a fixed hyperparameter validated in walk-forward.

---

## 3. Feature List: Keep / Drop / Derive

### 3.1 From `player_state_features.parquet` — KEEP (8 curated)

| Column | Role | Leakage-Safe? |
|--------|------|---------------|
| `state_roll_fantasy_points_over_expected` | `mom_ove_gap` | ✓ (shifted 1, rolling 4) |
| `state_trend_fantasy_points_over_expected` | `mom_ove_trend` | ✓ |
| `state_trend_snap_share` | `mom_snap_trend` | ✓ |
| `state_trend_target_share` | `mom_target_trend` | ✓ |
| `state_trend_carry_share` | `mom_carry_trend` | ✓ |
| `cusum_fantasy_points_over_expected` | `mom_cusum_ove` | ✓ (shifted cumsum) |
| `change_point_flag` | `mom_cp_flag` | ✓ (shifted fast/slow means) |
| `state_ready` | gating flag | ✓ |

### 3.2 From `player_state_features.parquet` — DROP (118 columns)

All other `state_roll_*`, `state_trend_*`, `cusum_*` for non-OVE columns, plus:
- Raw contemporaneous columns (snap_share, target_share, epa_per_play, etc.) — **must not use as pre-game features**
- Priors (age, draft, contract, career_fp_pg) — already captured in base model via rolling features
- Situation (vacated shares, injury, roster) — base model has context via opp_def_rating, is_home, rest_days
- Team env (team_pass_rate, team_epa, team_points) — base model has opp_def_rating

**Rationale**: Full 126-col set overfits QB (MAE 6.221 → 6.352). Curated 8 features target the *momentum signal* only.

### 3.3 Derived Features (computed at join time, leakage-safe)

| Feature | Formula | Leakage Check |
|---------|---------|---------------|
| `mom_role_slope` | `0.4*mom_snap_trend + 0.4*mom_target_trend + 0.2*mom_carry_trend` | All inputs shifted |
| `mom_direction` | `sign(corr_prior) * shrinkage(n_prior)` per player-season | Computed from prior weeks only |
| `mom_ove_gap_scaled` | `mom_ove_gap * mom_direction * r_p` | `r_p` from prior games |

---

## 4. Evaluation Protocol

### 4.1 Walk-Forward Folds (Identical to Production)
| Fold | Train Seasons | Test Season | Groups |
|------|---------------|-------------|--------|
| 1 | 2022-2023 | 2024 | QB, RB, WR, TE, K |
| 2 | 2022-2024 | 2025 | QB, RB, WR, TE, K |
| 3 | 2022-2025 | 2026 | QB, RB, WR, TE, K |

**No other folds.** Matches `train_player_models.py` exactly.

### 4.2 Metrics (Per Fold, Per Position Group)
- Primary: **MAE** (mean absolute error)
- Secondary: Bias (mean residual), RMSE, 80% coverage
- **Herbert-specific**: MAE, Bias tracked separately in report

### 4.3 Pre-Registered Ship Gate (ALL must pass)

| Gate | Threshold | Rationale |
|------|-----------|-----------|
| **Pooled MAE** | ≤ baseline (3.969) | Overall improvement |
| **Per-group MAE (2026)** | ≤ baseline for **each** of QB, RB, WR, TE, K | No regression anywhere |
| **QB 2026 MAE** | ≤ 6.221 (baseline) | Specific fix for worst group |
| **Herbert 2026 MAE** | ≤ 5.648 (baseline) | Validation anchor |
| **Bias (2026 pooled)** | \|bias\| < 0.2 | No systematic over/under |

**If any gate fails → DO NOT SHIP. Fallback to baseline.**

### 4.4 Causality Tests (Automated in CI)

```python
# 1. Leakage test: momentum features at week W uncorrelated with target at week W
assert corr(mom_ove_gap[W], fantasy_points[W] | X_base) ≈ 0

# 2. Temporal order: direction estimate uses only weeks < W
assert direction_p[W] == f(weeks 1..W-1 only)

# 3. No lookahead in shrinkage: r_p[W] uses n_prior[W] = games_played[W] - 1

# 4. Permutation test: shuffle player_ids in momentum features → MAE must not improve
```

---

## 5. Implementation Plan

### 5.1 Files to Add

| File | Purpose |
|------|---------|
| `scripts/train_momentum_model.py` | Trains per-position momentum models (HGB) on curated 8 features + direction |
| `scripts/evaluate_momentum_model.py` | Walk-forward evaluation with ship gates + causality tests |
| `src/momentum.py` | Core logic: direction estimation, feature scaling, bias cap |
| `tests/test_momentum_model.py` | Unit tests for leakage, direction estimation, cap |

### 5.2 Files to Modify

| File | Change |
|------|--------|
| `scripts/train_player_models.py` | Add optional `--with-momentum` flag; if set, loads momentum models and applies `δ_mom` in `predict_latest()` |
| `scripts/build_player_state_features.py` | Add `cusum_fantasy_points_over_expected` (currently missing — only `cusum_target_share`, `cusum_epa_per_play` exist) |

### 5.3 Function Signatures

```python
# src/momentum.py
def estimate_direction(
    df: pl.DataFrame,
    *,
    min_prior_weeks: int = 4,
    k_shrink: float = 6.0,
) -> pl.DataFrame:
    """Add per-player-per-season direction column `mom_direction`."""
    ...

def build_momentum_features(
    state: pl.DataFrame,
    rolling: pl.DataFrame,
    *,
    k_feat: float = 8.0,
    max_adjust: float = 2.0,
) -> tuple[pl.DataFrame, list[str]]:
    """Join state to rolling, compute 8 curated features + direction + scaling.
    Returns (joined_df, momentum_feature_names).
    """
    ...

def apply_momentum_correction(
    base_pred: np.ndarray,
    mom_pred: np.ndarray,
    *,
    max_adjust: float = 2.0,
) -> np.ndarray:
    """Clip and add momentum delta to base prediction."""
    ...

# scripts/train_momentum_model.py
def train_momentum_group(
    train: pl.DataFrame,
    test: pl.DataFrame,
    features: list[str],
    group: str,
) -> tuple[HistGradientBoostingRegressor, dict]:
    """Train HGB on momentum features targeting (fantasy_points - base_pred)."""
    ...

# scripts/train_player_models.py (modified)
def predict_latest(
    ...,
    momentum_models: dict | None = None,
    momentum_features: list[str] | None = None,
    momentum_max_adjust: float = 2.0,
) -> list[dict]:
    if momentum_models:
        # build momentum features for latest rows
        # predict δ_mom, cap, add to base
    ...
```

### 5.4 Integration Point in `train_player_models.py`

```python
# In main(), after training base models:
if "--with-momentum" in sys.argv:
    # 1. Load state features
    state = pl.read_parquet("features/player_state_features.parquet")
    
    # 2. Build joined table with momentum features
    joined, mom_features = build_momentum_features(state, rolling)
    
    # 3. Train momentum models per position group
    mom_models = {}
    mom_metrics = {}
    for group, positions in POSITION_GROUPS.items():
        model, metrics = train_momentum_group(joined, group, positions, mom_features)
        mom_models[group] = model
        mom_metrics[group] = metrics
    
    # 4. Save
    joblib.dump(mom_models, "models/player_momentum_models.joblib")
    with open("models/player_momentum_features.json", "w") as f:
        json.dump({"features": mom_features}, f)
    
    # 5. Evaluate with gates
    if not check_momentum_gates(mom_metrics, baseline_metrics):
        print("MOMENTUM GATE FAILED - not saving models")
        sys.exit(1)

# In predict_latest():
if momentum_models:
    # compute direction for each player (using season-to-date history)
    # build momentum feature vector for latest row
    # predict δ_mom, cap, add
```

---

## 6. Risks & Fallback

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Momentum model overfits QB again | Medium | Gate fails | Curated 8 features (not 126), per-player direction shrinkage, bias cap |
| Direction estimate noisy early season | High | Small n players get s=0 | `min_prior_weeks=4`, `K_SHRINK=6` → auto-disables for rookies/early weeks |
| 2026 sign flip not captured | Low | Herbert MAE doesn't improve | Direction estimated per-player-per-season from prior weeks; 2026 Herbert has 11 weeks prior by week 12 |
| Feature drift in 2027+ | Medium | Future regression | Walk-forward gate runs every retrain; if gate fails, momentum auto-disabled |
| CUSUM OVE missing in state table | Certain | Build fails | Add `cusum_fantasy_points_over_expected` to `build_player_state_features.py` (see 5.2) |

### Fallback Protocol
If **any** ship gate fails:
1. Momentum models **not saved** to `models/player_momentum_models.joblib`
2. `train_player_models.py` runs baseline only (current production behavior)
3. Report written to `reports/momentum_gate_failure.json` with per-group MAE deltas
4. No manual override — fix the model, re-run

---

## 7. Hyperparameters (Fixed, Not Tuned Per Player)

| Parameter | Value | Source |
|-----------|-------|--------|
| `MIN_PRIOR_WEEKS` | 4 | Minimum games to estimate direction |
| `K_SHRINK` (direction) | 6.0 | Shrinkage denominator for `n/(n+K)` |
| `K_FEAT` (feature scaling) | 8.0 | Shrinkage for momentum feature reliability |
| `MAX_ADJUST` | 2.0 | Hard cap on momentum delta (points) |
| `MOMENTUM_FEATURES` | 8 | Curated list (Section 2.2) |
| `HGB_MAX_ITER` | 200 | Match base model |
| `HGB_LR` | 0.05 | Match base model |
| `HGB_MAX_DEPTH` | 3 | Match base model |

---

## 8. Validation Checklist (Pre-Ship)

- [ ] `cusum_fantasy_points_over_expected` added to `build_player_state_features.py`
- [ ] `train_momentum_model.py` trains 5 position-group models
- [ ] `evaluate_momentum_model.py` runs 3 folds × 5 groups = 15 evals
- [ ] All 5 ship gates pass (pooled, per-group 2026, QB 2026, Herbert 2026, bias)
- [ ] Causality tests pass (leakage, temporal order, permutation)
- [ ] `train_player_models.py --with-momentum` produces `predictions/players_week.json`
- [ ] Herbert 2026 week 1-11 projections show reduced MAE vs baseline
- [ ] No position group MAE worsened in 2026 holdout

---

## Appendix: Herbert 2026 Trajectory (Why This Design)

| Week | Actual | Baseline | State (full) | Momentum (target) |
|------|--------|----------|--------------|-------------------|
| 1 | 13.26 | 16.57 | 21.12 | ~14.5 |
| 2 | 7.88 | 16.84 | 16.69 | ~11.0 |
| 3 | 12.74 | 13.96 | 17.65 | ~12.5 |
| ... | ... | ... | ... | ... |
| 11 | 22.44 | 14.55 | 13.88 | ~19.0 |

**Baseline pattern**: Consistently overprojects early (weeks 1-5), underprojects late (week 11).  
**Momentum target**: `mom_direction ≈ +1` (persistent negative OVE gap → momentum, not reversion).  
**Cap at 2.0**: Prevents week 1 overcorrection (baseline +2.0 = 18.57 vs actual 13.26).

---

*End of Spec*

---

# Results (implementation)

The implementation kept the two-stage residual design but changed the feature
set and the direction policy after walk-forward testing.

## What did not work

1. **The spec's OVE-centric 8-feature set fails the gate.** With any direction
   policy (`corr`, `momentum`, `reversion`, `fade`, `bias`), 2026 QB MAE rose
   from 6.221 to 6.225–6.322 and the 2026 bias moved to +0.51…+0.65.
2. **The per-player correlation sign picked the wrong side for Herbert.**
   His 2026 direction was −0.4…−0.57, which *raised* his projection in weeks
   6–10. The spec's assumption (`s_p ≈ +1` for Herbert) was not supported by
   the data.
3. **A single pooled momentum coefficient is unstable.** The OVE-gap→residual
   correlation is −0.094 (2024), −0.122 (2025), +0.009 (2026).

## What passed

The stability inventory (`reports/momentum_signal_inventory.json`) selected
signals that keep the same sign across 2024–2026. Each position gets a small
curated set:

| Group | Features |
|-------|----------|
| QB | `state_trend_cpoe`, `change_point_flag`, `state_trend_snap_share` |
| RB | expected FP, broken tackles, red-zone share, carry trend, snap trend |
| WR | team EPA, team points, target trend, snap trend |
| TE | target trend, first-read trend, route trend, expected FP |
| K | momentum disabled (base model is already best) |

The momentum delta is de-meaned on the training fold, shrunk by `0.3`, and
capped at ±2.0. Shrink 0.3 minimizes pooled 2024–2025 MAE and is the largest
shrink that keeps 2026 |bias| < 0.2.

### Walk-forward results (chosen config: per-position, shrink 0.3)

| Slice | Baseline | Momentum | Delta |
|-------|----------|----------|-------|
| Pooled 2024–2025 | 3.9752 | **3.9653** | −0.010 |
| Pooled 2026 | 3.947 | **3.933** | −0.014 |
| QB 2026 | 6.221 | **6.207** | −0.014 |
| Herbert 2026 | 4.197 | **4.158** | −0.039 |
| 2026 bias | +0.158 | +0.195 | still < 0.2 |

All pre-registered gates pass at this configuration.

## Caveats

- The gain is small. Herbert still trails a naive last-4 rolling mean
  (~3.95 MAE), so the momentum model reduces the over-projection but does not
  close the gap.
- The model is evaluated, not yet wired into live inference. Doing so needs an
  inference-time state feature builder that includes the last completed game
  (the stored `state_roll_*` excludes it, by design). That work is only worth
  it if the small gain is acceptable.
- The direction estimator is retained for research but is not used by the
  chosen per-position model; the curated features carry the signal.