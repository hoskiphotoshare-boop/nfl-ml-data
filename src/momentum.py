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
from sklearn.ensemble import HistGradientBoostingRegressor

MOMENTUM_HGB_PARAMS = dict(
    max_iter=200, learning_rate=0.05, max_depth=3, random_state=42
)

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

# Contemporaneous state columns that get shifted momentum versions.
STATE_COLUMNS = [
    "snap_share",
    "pass_play_participation",
    "target_share",
    "carry_share",
    "red_zone_share",
    "first_read_share",
    "route_participation",
    "epa_per_play",
    "cpoe",
    "yards_per_route",
    "adot",
    "yac_per_rec",
    "separation",
    "pressure_rate",
    "time_to_throw",
    "drop_rate",
    "broken_tackles",
    "expected_fantasy_points",
    "fantasy_points_over_expected",
    "team_pass_attempts",
    "team_rush_attempts",
    "team_pass_rate",
    "team_epa_per_play",
    "team_points",
    "vacated_target_share",
    "vacated_carry_share",
]

MOMENTUM_COLUMNS = ["target_share", "epa_per_play", "fantasy_points_over_expected"]


def add_state_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add shifted rolling/trend/CUSUM/change-point state columns.

    Every derived column uses weeks strictly before the row's week. This is the
    single implementation used by both the training builder and live inference,
    so the two cannot drift.
    """
    df = df.sort(["player_id", "season", "week"])
    exprs = []
    for col in STATE_COLUMNS:
        if col not in df.columns:
            continue
        series = pl.col(col).cast(pl.Float64)
        roll = series.shift(1).rolling_mean(4, min_samples=1).over("player_id")
        exprs.append(roll.alias(f"state_roll_{col}"))
        exprs.append(
            (series.shift(1).over("player_id") - roll).alias(f"state_trend_{col}")
        )
    df = df.with_columns(exprs)

    # Tabular CUSUM of standardized prior-week residuals.
    for col in MOMENTUM_COLUMNS:
        if col not in df.columns:
            continue
        series = pl.col(col).cast(pl.Float64)
        prior_mean = series.shift(1).rolling_mean(4, min_samples=1).over("player_id")
        prior_std = series.shift(1).rolling_std(4, min_samples=2).over("player_id")
        z = (
            pl.when(prior_std > 0)
            .then((series - prior_mean) / prior_std)
            .otherwise(0.0)
        ).clip(-5.0, 5.0)
        df = df.with_columns(
            z.fill_null(0.0).cum_sum().shift(1).over("player_id").alias(f"cusum_{col}")
        )

    # Change-point flag: fast (3-game) vs slow (6-game) prior mean.
    flags = []
    for col, threshold in [("target_share", 0.10), ("epa_per_play", 0.5)]:
        if col not in df.columns:
            continue
        series = pl.col(col).cast(pl.Float64)
        fast = series.shift(1).rolling_mean(3, min_samples=2).over("player_id")
        slow = series.shift(1).rolling_mean(6, min_samples=3).over("player_id")
        flags.append(((fast - slow).abs() > threshold).fill_null(False))
    if flags:
        expr = flags[0]
        for flag in flags[1:]:
            expr = expr | flag
        df = df.with_columns(expr.alias("change_point_flag"))
    else:
        df = df.with_columns(pl.lit(False).alias("change_point_flag"))

    prior_games = pl.int_range(1, pl.len() + 1).over("player_id") - 1
    df = df.with_columns((prior_games >= 1).alias("state_ready"))
    return df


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

    # Per-season prior games drive both feature reliability and direction.
    joined = joined.sort(["player_id", "season", "week"]).with_columns(
        (
            pl.int_range(1, pl.len() + 1).over(["player_id", "season"]) - 1
        ).alias("mom_prior_games")
    )
    joined = momentum_features_from_state(joined, k_feat=k_feat)
    return joined, list(MOMENTUM_FEATURES)


def momentum_features_from_state(
    df: pl.DataFrame, *, k_feat: float = 8.0
) -> pl.DataFrame:
    """Mask, scale and fill the curated momentum features.

    ``df`` must already contain the raw ``mom_*`` columns and
    ``mom_prior_games`` (games this season before the row). Shared by training
    and live inference so the two paths cannot drift.
    """
    df = _position_mask(df)
    df = df.with_columns(
        (
            0.4 * pl.col("mom_snap_trend").fill_null(0.0)
            + 0.4 * pl.col("mom_target_trend").fill_null(0.0)
            + 0.2 * pl.col("mom_carry_trend").fill_null(0.0)
        ).alias("mom_role_slope")
    )
    reliability = (
        pl.col("mom_prior_games") / (pl.col("mom_prior_games") + k_feat)
    ).cast(pl.Float64)
    df = df.with_columns(reliability.alias("mom_reliability"))
    for name in MOMENTUM_FEATURES:
        if name in ("mom_ove_gap_scaled", "mom_role_slope"):
            continue
        if name in df.columns:
            df = df.with_columns(
                (pl.col(name) * pl.col("mom_reliability")).alias(name)
            )
    df = df.with_columns(
        (pl.col("mom_role_slope") * pl.col("mom_reliability")).alias("mom_role_slope")
    )
    # Scaled gap is filled in by ``estimate_direction`` once the sign exists.
    return df.with_columns(pl.lit(0.0).alias("mom_ove_gap_scaled"))


def inference_state_features(
    state: pl.DataFrame,
    targets: pl.DataFrame,
    *,
    history: int = 8,
) -> pl.DataFrame:
    """Next-game state features for each target player-week.

    ``targets`` needs ``player_id``, ``season``, ``week``, ``team`` and
    ``position``. For each target, the player's last ``history`` games are
    cloned with a synthetic row at the target week. Every derived column uses
    ``shift(1)``, so the synthetic row's own stats never leak.
    """
    rows = []
    for target in targets.iter_rows(named=True):
        pid = target["player_id"]
        season = int(target["season"])
        week = int(target["week"])
        hist = (
            state.filter(
                (pl.col("player_id") == pid)
                & (
                    (pl.col("season") < season)
                    | ((pl.col("season") == season) & (pl.col("week") < week))
                )
            )
            .sort(["season", "week"])
            .tail(history)
        )
        if hist.height == 0:
            continue
        prior_this_season = int(
            hist.filter(pl.col("season") == season).height
        )
        synth = hist.tail(1).with_columns(
            pl.lit(week).cast(hist.schema["week"]).alias("week"),
            pl.lit(season).cast(hist.schema["season"]).alias("season"),
            pl.lit(target.get("team")).cast(pl.Utf8).alias("team"),
            pl.lit(target.get("position")).cast(pl.Utf8).alias("position"),
        )
        enriched = add_state_features(
            pl.concat([hist, synth], how="vertical_relaxed")
        )
        last = enriched.sort(["player_id", "season", "week"]).tail(1)
        rows.append(
            last.with_columns(pl.lit(prior_this_season).alias("mom_prior_games"))
        )
    if not rows:
        return pl.DataFrame()
    return pl.concat(rows, how="diagonal_relaxed")


def inference_momentum_features(
    state: pl.DataFrame,
    targets: pl.DataFrame,
    *,
    k_feat: float = 8.0,
    history: int = 8,
) -> pl.DataFrame:
    """Curated momentum feature rows for the upcoming games."""
    state_rows = inference_state_features(state, targets, history=history)
    if state_rows.height == 0:
        return state_rows
    available = {
        name: src for name, src in RAW_FEATURES.items() if src in state_rows.columns
    }
    missing = [src for src in RAW_FEATURES.values() if src not in state_rows.columns]
    if missing and set(missing) - {"cusum_fantasy_points_over_expected"}:
        raise ValueError(f"state table missing momentum columns: {missing}")
    exprs = [pl.col(src).cast(pl.Float64).alias(name) for name, src in available.items()]
    if "mom_cusum_ove" not in available:
        exprs.append(pl.lit(0.0).alias("mom_cusum_ove"))
    df = state_rows.with_columns(exprs)
    df = momentum_features_from_state(df, k_feat=k_feat)
    return df.select(["player_id"] + list(MOMENTUM_FEATURES))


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


def train_momentum_models(
    joined: pl.DataFrame,
    *,
    feature_sets: dict[str, list[str]] | None = None,
    shrink: float = 0.3,
    max_adjust: float = 2.0,
) -> dict:
    """Train per-position residual models on out-of-fold base residuals.

    ``joined`` must contain ``pos_group``, ``base_resid`` and the curated
    momentum columns. Returns ``{"models": ..., "meta": ...}`` ready to be
    saved with joblib + JSON.
    """
    feature_sets = feature_sets or POSITION_FEATURES
    models: dict[str, object] = {}
    features_used: dict[str, list[str]] = {}
    resid_mean: dict[str, float] = {}
    for group, features in feature_sets.items():
        data = joined.filter(pl.col("pos_group") == group)
        if data.height < 100 or "base_resid" not in data.columns:
            continue
        cols = []
        for name in features:
            if name not in data.columns:
                continue
            values = data[name].to_numpy().astype(float)
            if np.all(np.isnan(values)) or float(np.nanstd(values)) == 0.0:
                continue
            cols.append(name)
        if not cols:
            continue
        X = data.select(
            [pl.col(c).fill_null(0.0) for c in cols]
        ).to_numpy().astype(float)
        y = data["base_resid"].to_numpy().astype(float)
        model = HistGradientBoostingRegressor(**MOMENTUM_HGB_PARAMS)
        model.fit(X, y)
        models[group] = model
        features_used[group] = cols
        resid_mean[group] = float(np.mean(y))
    return {
        "models": models,
        "meta": {
            "features": features_used,
            "resid_mean": resid_mean,
            "shrink": float(shrink),
            "max_adjust": float(max_adjust),
            "k_feat": 8.0,
        },
    }


def apply_momentum_models(features: pl.DataFrame, bundle: dict) -> pl.DataFrame:
    """Add ``mom_delta`` from the saved per-position residual models."""
    models = bundle.get("models") or {}
    meta = bundle.get("meta") or {}
    if not models or features.height == 0:
        return features.with_columns(pl.lit(0.0).alias("mom_delta"))
    deltas = np.zeros(features.height, dtype=float)
    shrink = float(meta.get("shrink", 0.3))
    cap = float(meta.get("max_adjust", 2.0))
    for group, model in models.items():
        cols = meta.get("features", {}).get(group, [])
        if not cols:
            continue
        idx = np.where((features["pos_group"] == group).to_numpy())[0]
        if idx.size == 0:
            continue
        X = (
            features.select([pl.col(c).fill_null(0.0) for c in cols])
            .to_numpy()
            .astype(float)[idx]
        )
        delta = (
            model.predict(X) - float(meta.get("resid_mean", {}).get(group, 0.0))
        ) * shrink
        deltas[idx] = np.clip(delta, -cap, cap)
    return features.with_columns(pl.Series("mom_delta", deltas))
