"""Parity and causality tests for the live momentum inference path."""

from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from momentum import (  # noqa: E402
    MOMENTUM_FEATURES,
    add_state_features,
    apply_momentum_models,
    build_momentum_features,
    inference_momentum_features,
    inference_state_features,
)

WEEKS = list(range(1, 9))


def _raw_state() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_id": ["p"] * len(WEEKS),
            "season": [2026] * len(WEEKS),
            "week": WEEKS,
            "team": ["AAA"] * len(WEEKS),
            "position": ["TE"] * len(WEEKS),
            "snap_share": [0.50 + 0.03 * w for w in WEEKS],
            "target_share": [0.10 + 0.01 * w for w in WEEKS],
            "carry_share": [0.0] * len(WEEKS),
            "first_read_share": [0.20 + 0.02 * w for w in WEEKS],
            "route_participation": [0.40 + 0.02 * w for w in WEEKS],
            "cpoe": [0.10 * w for w in WEEKS],
            "expected_fantasy_points": [5.0 + 0.5 * w for w in WEEKS],
            "fantasy_points_over_expected": [0.5 - 0.1 * w for w in WEEKS],
            "team_epa_per_play": [0.01 * w for w in WEEKS],
            "team_points": [20.0 + 0.5 * w for w in WEEKS],
            "broken_tackles": [0.2 * w for w in WEEKS],
            "red_zone_share": [0.10 + 0.01 * w for w in WEEKS],
            "epa_per_play": [0.02 * w for w in WEEKS],
        }
    )


def _target(week: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_id": ["p"],
            "season": [2026],
            "week": [week],
            "team": ["AAA"],
            "position": ["TE"],
        }
    )


def test_inference_state_features_match_the_training_row():
    state = _raw_state()
    training = add_state_features(state).filter(pl.col("week") == 8).row(0, named=True)
    inferred = inference_state_features(state, _target(8)).row(0, named=True)

    for col in (
        "state_roll_snap_share",
        "state_trend_snap_share",
        "state_roll_target_share",
        "state_trend_target_share",
        "state_roll_expected_fantasy_points",
        "state_trend_first_read_share",
        "state_trend_route_participation",
        "cusum_fantasy_points_over_expected",
        "change_point_flag",
    ):
        assert inferred[col] == pytest.approx(training[col], nan_ok=True), col


def test_inference_momentum_features_match_training():
    state = _raw_state()
    rolling = state.select(["player_id", "season", "week", "position"]).with_columns(
        pl.lit("TE").alias("pos_group")
    )
    training, _ = build_momentum_features(add_state_features(state), rolling)
    training_row = training.filter(pl.col("week") == 8).row(0, named=True)

    inferred = inference_momentum_features(state, _target(8)).row(0, named=True)

    for col in MOMENTUM_FEATURES:
        assert inferred[col] == pytest.approx(training_row[col], nan_ok=True), col


def test_inference_ignores_future_rows():
    state = _raw_state()
    baseline = inference_state_features(state, _target(8)).row(0, named=True)

    future = pl.concat(
        [
            state,
            state.tail(1).with_columns(pl.lit(9).cast(pl.Int64).alias("week")),
        ]
    )
    after = inference_state_features(future, _target(8)).row(0, named=True)

    for col in ("state_roll_snap_share", "state_trend_snap_share"):
        assert after[col] == pytest.approx(baseline[col], nan_ok=True), col


def test_apply_momentum_models_shrinks_and_caps():
    class ConstModel:
        def predict(self, X):
            return np.full(len(X), 100.0)

    bundle = {
        "models": {"TE": ConstModel()},
        "meta": {
            "features": {"TE": ["mom_target_trend"]},
            "resid_mean": {"TE": 0.0},
            "shrink": 0.3,
            "max_adjust": 2.0,
        },
    }
    features = pl.DataFrame(
        {"player_id": ["p"], "pos_group": ["TE"], "mom_target_trend": [0.1]}
    )
    out = apply_momentum_models(features, bundle)
    assert out["mom_delta"][0] == pytest.approx(2.0)
