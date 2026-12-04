#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Causal QB over-projection layer.

The layer is deliberately narrow:

* only QBs
* only after ``min_games`` completed games in the current season
* only when the player's prior model bias is larger than ``bias_threshold``
* optional sign guard: the recent expected-points gap must point the same way
* shrunk by ``n / (n + k)`` and clipped to ``max_adjust``

The signal is the player's recent actual-minus-expected fantasy-points gap.
The gate is the player's own prior model residual, so a hot or cold streak in
the box score alone cannot trigger an adjustment.
"""

from __future__ import annotations

import polars as pl


def apply_qb_bias_layer(
    df: pl.DataFrame,
    *,
    lambda_: float = 0.3,
    k: float = 4.0,
    min_games: int = 6,
    bias_threshold: float = 2.0,
    max_adjust: float = 3.0,
    require_sign_match: bool = True,
) -> pl.DataFrame:
    """Return ``df`` with causal QB-layer columns.

    Required columns: ``player_id``, ``season``, ``week``, ``actual``, ``pred``,
    ``ove_gap``. Rows must be one per player-week and sorted by player/season/week
    (the function sorts defensively). ``ove_gap`` must already be a pre-game
    quantity (for example ``state_roll_fantasy_points_over_expected``).
    """
    required = {"player_id", "season", "week", "actual", "pred", "ove_gap"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns for QB layer: {sorted(missing)}")

    out = df.sort(["player_id", "season", "week"]).with_columns(
        (pl.col("actual") - pl.col("pred")).alias("_resid")
    )
    out = out.with_columns(
        (
            pl.int_range(1, pl.len() + 1).over(["player_id", "season"]) - 1
        ).alias("qb_prior_n")
    )
    out = out.with_columns(
        (
            pl.col("_resid").shift(1).cum_sum().over(["player_id", "season"])
            / pl.col("qb_prior_n").replace(0, None)
        ).alias("qb_prior_bias")
    )
    out = out.with_columns(
        (
            pl.col("qb_prior_n") / (pl.col("qb_prior_n") + k)
        ).alias("qb_shrink")
    )

    active = (
        (pl.col("qb_prior_n") >= min_games)
        & (pl.col("qb_prior_bias").abs() > bias_threshold)
        & pl.col("ove_gap").is_not_null()
    )
    if require_sign_match:
        active = active & (pl.col("qb_prior_bias") * pl.col("ove_gap") > 0)

    out = out.with_columns(
        active.alias("qb_layer_active"),
        (
            pl.when(active)
            .then(
                (lambda_ * pl.col("qb_shrink") * pl.col("ove_gap")).clip(
                    -max_adjust, max_adjust
                )
            )
            .otherwise(0.0)
        ).alias("qb_layer_delta"),
    )
    out = out.with_columns(
        (pl.col("pred") + pl.col("qb_layer_delta")).clip(0.0, None).alias(
            "qb_layer_pred"
        )
    )
    return out.drop("_resid")
