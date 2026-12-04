#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase C momentum features and per-player direction estimation.

The momentum model is a *residual* model: it predicts ``actual - base_pred``
from a small, curated set of leakage-safe state features. Because the target
contains the base model's error, every base prediction used while training must
be out-of-fold. Callers are responsible for supplying that column; this module
never fits a base model.

Leakage rule for direction estimation: at week ``w`` the per-player sign uses
only pairs ``(gap_i, residual_{i+1})`` with ``i + 1 < w``. The current week's
outcome is never used.
"""

from __future__ import annotations

import numpy as np
import polars as pl

# Curated inputs from ``features/player_state_features.parquet``. All are
# already shifted by the state builder (weeks strictly before the row week).
RAW_FEATURES = {
    "mom_ove_gap": "state_roll_fantasy_points_over_expected",
    "mom_ove_trend": "state_trend_fantasy_points_over_expected",
    "mom_snap_trend": "state_trend_snap_share",
    "mom_target_trend": "state_trend_target_share",
    "mom_carry_trend": "state_trend_carry_share",
    "mom_cusum_ove": "cusum_fantasy_points_over_expected",
    "mom_cp_flag": "change_point_flag",
    # Stability-selected additions (same sign across 2024-2026).
    "mom_cpoe_trend": "state_trend_cpoe",
    "mom_expected_fp": "state_roll_expected_fantasy_points",
    "mom_team_epa": "state_roll_team_epa_per_play",
    "mom_team_points": "state_roll_team_points",
    "mom_broken_tackles": "state_roll_broken_tackles",
    "mom_red_zone_share": "state_roll_red_zone_share",
    "mom_first_read_trend": "state_trend_first_read_share",
    "mom_route_trend": "state_trend_route_participation",
}

MOMENTUM_FEATURES = [
    "mom_ove_gap_scaled",
    "mom_ove_trend",
    "mom_snap_trend",
    "mom_target_trend",
    "mom_carry_trend",
    "mom_cusum_ove",
    "mom_cp_flag",
    "mom_role_slope",
    "mom_cpoe_trend",
    "mom_expected_fp",
    "mom_team_epa",
    "mom_team_points",
    "mom_broken_tackles",
    "mom_red_zone_share",
    "mom_first_read_trend",
    "mom_route_trend",
]

# The planner's original OVE-centric set, kept for an apples-to-apples test.
SPEC_FEATURES = [
    "mom_ove_gap_scaled",
    "mom_ove_trend",
    "mom_snap_trend",
    "mom_target_trend",
    "mom_carry_trend",
    "mom_cusum_ove",
    "mom_cp_flag",
    "mom_role_slope",
]

# Signals that kept the same sign in 2024, 2025 and 2026.
STABLE_FEATURES = [
    "mom_cpoe_trend",
    "mom_cp_flag",
    "mom_snap_trend",
    "mom_target_trend",
    "mom_carry_trend",
    "mom_role_slope",
    "mom_expected_fp",
    "mom_team_epa",
    "mom_team_points",
    "mom_broken_tackles",
    "mom_red_zone_share",
    "mom_first_read_trend",
    "mom_route_trend",
]

# Per-position curation from the stability inventory. Each list is small on
# purpose: the full state set overfits QB, and most features are null or
# constant for a given position.
POSITION_FEATURES = {
    "QB": ["mom_cpoe_trend", "mom_cp_flag", "mom_snap_trend"],
    "RB": [
        "mom_expected_fp",
        "mom_broken_tackles",
        "mom_red_zone_share",
        "mom_carry_trend",
        "mom_snap_trend",
    ],
    "WR": [
        "mom_team_epa",
        "mom_team_points",
        "mom_target_trend",
        "mom_snap_trend",
    ],
    "TE": [
        "mom_target_trend",
        "mom_first_read_trend",
        "mom_route_trend",
        "mom_expected_fp",
    ],
}


def _position_mask(df: pl.DataFrame) -> pl.DataFrame:
    """Zero out role trends that do not apply to a position group."""
    pos = pl.col("position")
    return df.with_columns(
        pl.when(pos.is_in(["RB", "K"]))
        .then(0.0)
        .otherwise(pl.col("mom_target_trend"))
        .alias("mom_target_trend"),
        pl.when(pos.is_in(["WR", "TE", "K"]))
        .then(0.0)
        .otherwise(pl.col("mom_carry_trend"))
        .alias("mom_carry_trend"),
        pl.when(pos == "K")
        .then(0.0)
        .otherwise(pl.col("mom_snap_trend"))
        .alias("mom_snap_trend"),
    )


def build_momentum_features(
    state: pl.DataFrame,
    rolling: pl.DataFrame,
    *,
    k_feat: float = 8.0,
) -> tuple[pl.DataFrame, list[str]]:
    """Join curated state features onto rolling rows and scale them.

    ``rolling`` must contain ``player_id``, ``season``, ``week``, ``position``
    and the base-model columns. Returns the joined frame plus the feature names.
    """
    available = {name: src for name, src in RAW_FEATURES.items() if src in state.columns}
    missing = [src for src in RAW_FEATURES.values() if src not in state.columns]
    if missing:
        # CUSUM OVE is new; older state tables may not have it yet.
        if set(missing) - {"cusum_fantasy_points_over_expected"}:
            raise ValueError(f"state table missing momentum columns: {missing}")

    state_cols = ["player_id", "season", "week"] + sorted(set(available.values()))
    joined = rolling.join(
        state.select(state_cols),
        on=["player_id", "season", "week"],
        how="left",
    )

    exprs = []
    for name, src in available.items():
        exprs.append(pl.col(src).cast(pl.Float64).alias(name))
    if "mom_cusum_ove" not in available:
        exprs.append(pl.lit(0.0).alias("mom_cusum_ove"))
    joined = joined.with_columns(exprs)

    joined = _position_mask(joined)
    joined = joined.with_columns(
        (
            0.4 * pl.col("mom_snap_trend").fill_null(0.0)
            + 0.4 * pl.col("mom_target_trend").fill_null(0.0)
            + 0.2 * pl.col("mom_carry_trend").fill_null(0.0)
        ).alias("mom_role_slope")
    )

    # Per-season prior games drive both feature reliability and direction.
    joined = joined.sort(["player_id", "season", "week"]).with_columns(
        (
            pl.int_range(1, pl.len() + 1).over(["player_id", "season"]) - 1
        ).alias("mom_prior_games")
    )
    reliability = (
        pl.col("mom_prior_games") / (pl.col("mom_prior_games") + k_feat)
    ).cast(pl.Float64)
    joined = joined.with_columns(reliability.alias("mom_reliability"))

    for name in MOMENTUM_FEATURES:
        if name in ("mom_ove_gap_scaled", "mom_role_slope"):
            continue
        if name in joined.columns:
            joined = joined.with_columns(
                (pl.col(name) * pl.col("mom_reliability")).alias(name)
            )

    joined = joined.with_columns(
        (pl.col("mom_role_slope") * pl.col("mom_reliability")).alias("mom_role_slope")
    )
    # Scaled gap is filled in by ``estimate_direction`` once the sign exists.
    joined = joined.with_columns(pl.lit(0.0).alias("mom_ove_gap_scaled"))
    return joined, list(MOMENTUM_FEATURES)


def estimate_direction(
    df: pl.DataFrame,
    *,
    base_pred_col: str = "base_pred",
    target_col: str = "fantasy_points",
    gap_col: str = "mom_ove_gap",
    min_prior_weeks: int = 4,
    k_shrink: float = 6.0,
    mode: str = "corr",
) -> pl.DataFrame:
    """Add ``mom_direction`` and ``mom_ove_gap_scaled`` causally.

    ``mode`` selects how the per-player sign is estimated from prior weeks:

    * ``corr``: sign of the player's lag-1 gap/residual correlation (spec)
    * ``momentum``: +1 (trust the gap as-is)
    * ``reversion``: -1 (fade the gap)
    * ``fade``: -sign(mean prior gap), shrunk
    * ``bias``: sign(mean prior residual), shrunk

    Every mode uses only weeks strictly before the row week.
    """
    required = {"player_id", "season", "week", target_col, base_pred_col, gap_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns for direction estimate: {sorted(missing)}")

    df = df.sort(["player_id", "season", "week"])
    directions: dict[tuple, float] = {}

    for (pid, season), group in df.group_by(
        ["player_id", "season"], maintain_order=True
    ):
        gap = group[gap_col].to_numpy().astype(float)
        resid = (
            group[target_col].to_numpy().astype(float)
            - group[base_pred_col].to_numpy().astype(float)
        )
        weeks = group["week"].to_list()
        n = len(group)
        for w in range(n):
            # Pairs (gap_i, resid_{i+1}) with i+1 <= w-1 -> i <= w-2.
            m = w - 1
            if m < min_prior_weeks:
                directions[(pid, season, weeks[w])] = 0.0
                continue
            x = gap[:m]
            y = resid[1 : m + 1]
            valid = ~(np.isnan(x) | np.isnan(y))
            count = int(valid.sum())
            if count < min_prior_weeks:
                directions[(pid, season, weeks[w])] = 0.0
                continue
            x = x[valid]
            y = y[valid]
            shrink = count / (count + k_shrink)

            if mode == "momentum":
                value = 1.0
            elif mode == "reversion":
                value = -1.0
            elif mode == "fade":
                mean_gap = float(np.mean(x))
                value = 0.0 if mean_gap == 0 else -np.sign(mean_gap) * shrink
            elif mode == "bias":
                mean_resid = float(np.mean(y))
                value = 0.0 if mean_resid == 0 else np.sign(mean_resid) * shrink
            else:
                if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
                    value = 0.0
                else:
                    corr = float(np.corrcoef(x, y)[0, 1])
                    value = (
                        0.0
                        if not np.isfinite(corr)
                        else float(np.sign(corr) * shrink)
                    )
            directions[(pid, season, weeks[w])] = float(value)

    keys = list(zip(df["player_id"], df["season"], df["week"]))
    direction_values = [directions.get(k, 0.0) for k in keys]
    out = df.with_columns(pl.Series("mom_direction", direction_values))
    return out.with_columns(
        (
            pl.col("mom_ove_gap").fill_null(0.0)
            * pl.col("mom_direction")
            * pl.col("mom_reliability")
        ).alias("mom_ove_gap_scaled")
    )


def apply_momentum_correction(
    base_pred: np.ndarray,
    mom_pred: np.ndarray,
    *,
    max_adjust: float = 2.0,
) -> np.ndarray:
    """Clip the momentum delta and add it to the base prediction."""
    delta = np.clip(np.asarray(mom_pred, dtype=float), -max_adjust, max_adjust)
    return np.clip(np.asarray(base_pred, dtype=float) + delta, 0.0, None)
