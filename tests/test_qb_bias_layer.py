"""Causality tests for the experimental QB bias layer."""

from __future__ import annotations

import os
import sys

import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from qb_bias_layer import apply_qb_bias_layer  # noqa: E402


def _rows() -> pl.DataFrame:
    # Three fake QBs, three seasons, five weeks each. Deterministic values.
    rows = []
    for p, pid in enumerate(["q1", "q2", "q3"]):
        for season in (2024, 2025):
            for week in range(1, 6):
                rows.append(
                    {
                        "player_id": pid,
                        "season": season,
                        "week": week,
                        # Actual is consistently 2 below pred, so every prior
                        # bias is negative (the model over-projects).
                        "actual": 10.0 + p,
                        "pred": 12.0 + p,
                        "ove_gap": -3.0 + p + 0.1 * week,
                    }
                )
    return pl.DataFrame(rows)


def test_first_week_is_never_adjusted():
    out = apply_qb_bias_layer(_rows(), min_games=0, bias_threshold=0.0)
    first = out.filter(pl.col("week") == 1)
    assert first["qb_prior_n"].to_list() == [0, 0, 0, 0, 0, 0]
    assert first["qb_layer_delta"].to_list() == [0.0] * first.height


def test_future_rows_do_not_change_past_adjustments():
    rows = _rows()
    out = apply_qb_bias_layer(rows, min_games=0, bias_threshold=0.0)

    # Corrupt every week-5 outcome and confirm weeks 1-4 are byte-identical.
    tampered = rows.with_columns(
        pl.when(pl.col("week") == 5)
        .then(pl.col("actual") + 100.0)
        .otherwise(pl.col("actual"))
        .alias("actual")
    )
    out2 = apply_qb_bias_layer(tampered, min_games=0, bias_threshold=0.0)
    keys = ["player_id", "season", "week"]
    a = out.filter(pl.col("week") < 5).sort(keys)
    b = out2.filter(pl.col("week") < 5).sort(keys)
    assert a["qb_layer_delta"].to_list() == b["qb_layer_delta"].to_list()
    assert a["qb_layer_pred"].to_list() == b["qb_layer_pred"].to_list()


def test_adjustment_is_bounded_and_causal():
    out = apply_qb_bias_layer(
        _rows(),
        lambda_=0.5,
        k=2.0,
        min_games=0,
        bias_threshold=0.0,
        max_adjust=1.25,
    )
    deltas = out["qb_layer_delta"].to_numpy()
    assert float(deltas.min()) >= -1.25
    assert float(deltas.max()) <= 1.25
    # Predictions never go negative.
    assert float(out["qb_layer_pred"].min()) >= 0.0


def test_sign_guard_blocks_opposite_direction():
    rows = _rows().with_columns(
        # Prior bias for q1 is negative (actual < pred); flip the gap positive.
        pl.when(pl.col("player_id") == "q1")
        .then(pl.col("ove_gap").abs())
        .otherwise(pl.col("ove_gap"))
        .alias("ove_gap")
    )
    guarded = apply_qb_bias_layer(
        rows, min_games=1, bias_threshold=0.0, require_sign_match=True
    )
    q1 = guarded.filter(pl.col("player_id") == "q1")
    assert q1["qb_layer_active"].sum() == 0
