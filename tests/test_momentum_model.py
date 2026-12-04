"""Causality and shape tests for the Phase C momentum model."""

from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from momentum import (  # noqa: E402
    apply_momentum_correction,
    build_momentum_features,
    estimate_direction,
)


def _direction_frame(n_weeks: int = 8) -> pl.DataFrame:
    weeks = list(range(1, n_weeks + 1))
    gap = [-4.0 + 0.3 * w for w in weeks]
    # Residuals deliberately alternate so the correlation is well defined.
    resid = [(-1.0 if w % 2 else 1.0) for w in weeks]
    return pl.DataFrame(
        {
            "player_id": ["p1"] * n_weeks,
            "season": [2026] * n_weeks,
            "week": weeks,
            "fantasy_points": [10.0 + r for r in resid],
            "base_pred": [10.0] * n_weeks,
            "mom_ove_gap": gap,
            "mom_reliability": [0.5] * n_weeks,
        }
    )


def test_direction_is_zero_before_min_prior_weeks():
    out = estimate_direction(_direction_frame(), min_prior_weeks=4)
    by_week = dict(zip(out["week"].to_list(), out["mom_direction"].to_list()))
    # Weeks 1-5 have fewer than four prior pairs.
    for week in range(1, 6):
        assert by_week[week] == 0.0
    assert by_week[6] != 0.0


def test_direction_ignores_current_and_future_outcomes():
    base = _direction_frame(10)
    out = estimate_direction(base, min_prior_weeks=2)

    # Corrupt the final two outcomes. Direction at week w only uses residuals
    # through week w-1, so weeks 1-9 must be unchanged.
    tampered = base.with_columns(
        pl.when(pl.col("week").is_in([9, 10]))
        .then(pl.col("fantasy_points") + 50.0)
        .otherwise(pl.col("fantasy_points"))
        .alias("fantasy_points")
    )
    out2 = estimate_direction(tampered, min_prior_weeks=2)

    before = out.filter(pl.col("week") <= 9)["mom_direction"].to_list()
    after = out2.filter(pl.col("week") <= 9)["mom_direction"].to_list()
    assert before == after


def test_ove_gap_scaled_uses_causal_direction():
    out = estimate_direction(_direction_frame(), min_prior_weeks=4)
    first = out.filter(pl.col("week") <= 5)
    assert first["mom_ove_gap_scaled"].to_list() == [0.0] * first.height


def test_correction_caps_and_clips():
    base = np.array([5.0, 20.0, 0.5])
    delta = np.array([100.0, -100.0, -100.0])
    result = apply_momentum_correction(base, delta, max_adjust=2.0)
    assert result.tolist() == [7.0, 18.0, 0.0]


def test_build_features_masks_positions_and_scales():
    state = pl.DataFrame(
        {
            "player_id": ["qb", "rb", "wr", "te", "k"],
            "season": [2026] * 5,
            "week": [1] * 5,
            "state_roll_fantasy_points_over_expected": [1.0] * 5,
            "state_trend_fantasy_points_over_expected": [0.1] * 5,
            "state_trend_snap_share": [0.2] * 5,
            "state_trend_target_share": [0.3] * 5,
            "state_trend_carry_share": [0.4] * 5,
            "cusum_fantasy_points_over_expected": [0.5] * 5,
            "change_point_flag": [True] * 5,
            "state_trend_cpoe": [0.6] * 5,
            "state_roll_expected_fantasy_points": [12.0] * 5,
            "state_roll_team_epa_per_play": [0.01] * 5,
            "state_roll_team_points": [24.0] * 5,
            "state_roll_broken_tackles": [1.0] * 5,
            "state_roll_red_zone_share": [0.2] * 5,
            "state_trend_first_read_share": [0.1] * 5,
            "state_trend_route_participation": [0.7] * 5,
        }
    )
    rolling = pl.DataFrame(
        {
            "player_id": ["qb", "rb", "wr", "te", "k"],
            "season": [2026] * 5,
            "week": [1] * 5,
            "position": ["QB", "RB", "WR", "TE", "K"],
        }
    )
    joined, features = build_momentum_features(state, rolling)
    rows = {r["player_id"]: r for r in joined.iter_rows(named=True)}
    assert rows["rb"]["mom_target_trend"] == 0.0
    assert rows["wr"]["mom_carry_trend"] == 0.0
    assert rows["k"]["mom_snap_trend"] == 0.0
    assert rows["k"]["mom_role_slope"] == 0.0
    # Week 1 has zero prior games, so reliability and scaled features are zero.
    assert rows["qb"]["mom_reliability"] == 0.0
    assert rows["qb"]["mom_ove_gap_scaled"] == 0.0
    assert "mom_cpoe_trend" in features
