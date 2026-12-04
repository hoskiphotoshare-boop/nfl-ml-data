#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the causal QB over-projection layer.

The layer (``scripts/qb_bias_layer.py``) is applied on top of the existing
baseline model, walk-forward 2024-2026. Because it only touches QBs, the pooled
metric is unaffected by construction; the interesting slices are QB and the
specific over-projected players such as Herbert.

Writes ``reports/qb_bias_layer_backtest.json``.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(__file__))
import evaluate_player_state_model as b  # noqa: E402
import train_player_models as t  # noqa: E402
from qb_bias_layer import apply_qb_bias_layer  # noqa: E402

REPORT_PATH = "reports/qb_bias_layer_backtest.json"
QB_GROUP = "QB"


def qb_rows() -> pl.DataFrame:
    """Baseline walk-forward predictions for QBs, with the pre-game OVE gap."""
    df, state = b.build_joined()
    group_df = df.filter(pl.col("position").is_in(t.POSITION_GROUPS[QB_GROUP]))
    baseline_features = t.trained_feature_names()
    frames = []
    for test_season in (2024, 2025, 2026):
        train = group_df.filter(pl.col("season") < test_season)
        test = group_df.filter(pl.col("season") == test_season)
        if train.height < 100 or test.height < 20:
            continue
        features = b.usable_features(train, baseline_features)
        pred = b.fit_predict(train, test, features)
        frames.append(
            test.select(
                [
                    "player_id",
                    "player_display_name",
                    "season",
                    "week",
                    pl.col("fantasy_points").alias("actual"),
                    pl.col("state_roll_fantasy_points_over_expected").alias("ove_gap"),
                ]
            ).with_columns(
                pl.Series("pred", pred),
                pl.lit(test_season).alias("season"),
            )
        )
    return pl.concat(frames)


def metrics(frame: pl.DataFrame, col: str) -> dict:
    if frame.height == 0:
        return {"n": 0, "mae": None, "bias": None}
    err = frame["actual"].to_numpy() - frame[col].to_numpy()
    return {
        "n": int(len(err)),
        "mae": round(float(np.mean(np.abs(err))), 3),
        "bias": round(float(np.mean(err)), 3),
    }


def evaluate(rows: pl.DataFrame, config: dict) -> dict:
    out = apply_qb_bias_layer(rows, **config)
    history = out.filter(pl.col("season") < 2026)
    return {
        "config": config,
        "qb": metrics(out, "qb_layer_pred"),
        "qb_history": metrics(history, "qb_layer_pred"),
        "qb_2026": metrics(out.filter(pl.col("season") == 2026), "qb_layer_pred"),
        "herbert": metrics(
            out.filter(pl.col("player_id") == "00-0036355"), "qb_layer_pred"
        ),
        "herbert_history": metrics(
            history.filter(pl.col("player_id") == "00-0036355"), "qb_layer_pred"
        ),
        "herbert_2026": metrics(
            out.filter(
                (pl.col("player_id") == "00-0036355")
                & (pl.col("season") == 2026)
            ),
            "qb_layer_pred",
        ),
        "active_rows": int(out["qb_layer_active"].sum()),
        "mean_abs_delta": round(float(out["qb_layer_delta"].abs().mean()), 4),
    }


def ove_signal_diagnostics(rows: pl.DataFrame) -> dict:
    """Is the trailing OVE gap a stable predictor of the next residual?

    ``resid = actual - pred``. A positive correlation means momentum (hot
    players stay hot); a negative correlation means mean reversion. The sign
    must be stable across seasons for a post-model layer to be trustworthy.
    """
    frame = rows.with_columns((pl.col("actual") - pl.col("pred")).alias("resid"))
    frame = frame.filter(pl.col("ove_gap").is_not_null())

    def corr(f: pl.DataFrame) -> float:
        if f.height < 3:
            return float("nan")
        x = f["ove_gap"].to_numpy()
        y = f["resid"].to_numpy()
        if np.std(x) == 0 or np.std(y) == 0:
            return float("nan")
        return round(float(np.corrcoef(x, y)[0, 1]), 4)

    out = {"pooled": corr(frame)}
    for season in sorted(frame["season"].unique().to_list()):
        out[str(season)] = corr(frame.filter(pl.col("season") == season))

    # Both directions, to show the sign is not stable.
    directions = {}
    for label, sign in (("momentum", 1.0), ("mean_reversion", -1.0)):
        per_lambda = {}
        for lam in (0.1, 0.2, 0.3, 0.5):
            adjusted = rows.with_columns(
                (
                    pl.col("pred")
                    + sign * lam * pl.col("ove_gap").fill_null(0.0)
                ).clip(0.0, None).alias("p")
            )
            per_lambda[str(lam)] = {
                str(season): metrics(
                    adjusted.filter(pl.col("season") == season), "p"
                )
                for season in sorted(adjusted["season"].unique().to_list())
            }
        directions[label] = per_lambda
    out["directions"] = directions
    return out


def subgroup_validation(rows: pl.DataFrame, config: dict) -> dict:
    """Compare active rows inside each season to show the gate's stability."""
    out = apply_qb_bias_layer(rows, **config)
    payload = {}
    for season in sorted(out["season"].unique().to_list()):
        frame = out.filter(pl.col("season") == season)
        active = frame.filter(pl.col("qb_layer_active"))
        over = active.filter(pl.col("qb_prior_bias") < 0)
        payload[str(season)] = {
            "all_qb_baseline": metrics(frame, "pred"),
            "all_qb_layer": metrics(frame, "qb_layer_pred"),
            "active_baseline": metrics(active, "pred"),
            "active_layer": metrics(active, "qb_layer_pred"),
            "over_projected_active_baseline": metrics(over, "pred"),
            "over_projected_active_layer": metrics(over, "qb_layer_pred"),
        }
    return payload


def select_on_history(results: list[dict]) -> dict | None:
    """Pick a config using only 2024-2025, then report its 2026 slice."""
    if not results:
        return None
    best = min(
        results,
        key=lambda r: (r["qb_history"]["mae"], r["herbert_history"]["mae"]),
    )
    return best


def main() -> None:
    rows = qb_rows()
    baseline = {
        "qb": metrics(rows, "pred"),
        "qb_2026": metrics(rows.filter(pl.col("season") == 2026), "pred"),
        "herbert": metrics(rows.filter(pl.col("player_id") == "00-0036355"), "pred"),
    }

    grid = []
    for lambda_ in (0.2, 0.3, 0.4, 0.5):
        for k in (2.0, 4.0, 6.0):
            for min_games in (4, 6, 8):
                for bias_threshold in (1.0, 2.0, 3.0):
                    grid.append(
                        {
                            "lambda_": lambda_,
                            "k": k,
                            "min_games": min_games,
                            "bias_threshold": bias_threshold,
                            "max_adjust": 3.0,
                            "require_sign_match": True,
                        }
                    )

    results = [evaluate(rows, cfg) for cfg in grid]
    base_qb = baseline["qb"]["mae"]
    base_h = baseline["herbert"]["mae"]
    base_qb_hist = metrics(rows.filter(pl.col("season") < 2026), "pred")["mae"]
    base_h_hist = metrics(
        rows.filter(
            (pl.col("player_id") == "00-0036355") & (pl.col("season") < 2026)
        ),
        "pred",
    )["mae"]

    # Gate: QB accuracy must not degrade, and Herbert must improve. We apply
    # the gate both pooled and on the live 2026 season, and we also report
    # what a config chosen only on 2024-2025 would have done in 2026.
    passing = [
        r
        for r in results
        if r["qb"]["mae"] <= base_qb + 0.005
        and r["herbert"]["mae"] < base_h - 0.05
        and r["qb_2026"]["mae"] <= baseline["qb_2026"]["mae"] + 0.005
        and r["herbert_2026"]["mae"] <= baseline["herbert"]["mae"] - 0.20
    ]
    passing.sort(key=lambda r: (r["herbert_2026"]["mae"], r["qb_2026"]["mae"]))

    history_best = min(
        results,
        key=lambda r: (r["qb_history"]["mae"], r["herbert_history"]["mae"]),
    )
    reference = {
        "lambda_": 0.5,
        "k": 4.0,
        "min_games": 4,
        "bias_threshold": 3.0,
        "max_adjust": 3.0,
        "require_sign_match": True,
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": (
            "Experimental causal QB layer; not used in production. The layer "
            "does not clear the out-of-sample gate: the trailing OVE gap flips "
            "sign between seasons, so a config that fixes 2026 Herbert is not "
            "reproducible on 2024-2025."
        ),
        "baseline": baseline,
        "baseline_history": {
            "qb": metrics(rows.filter(pl.col("season") < 2026), "pred"),
            "herbert": metrics(
                rows.filter(
                    (pl.col("player_id") == "00-0036355")
                    & (pl.col("season") < 2026)
                ),
                "pred",
            ),
        },
        "ove_signal": ove_signal_diagnostics(rows),
        "grid_size": len(results),
        "passing_configs": passing[:20],
        "history_selected_config": history_best,
        "subgroup_validation": subgroup_validation(rows, reference),
        "top_by_herbert": sorted(results, key=lambda r: r["herbert"]["mae"])[:20],
        "top_by_qb": sorted(results, key=lambda r: r["qb"]["mae"])[:20],
    }
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote {REPORT_PATH}")
    print("Baseline:", baseline)
    print("OVE signal corr:", {k: v for k, v in report["ove_signal"].items() if k != "directions"})
    print(f"Passing configs (pooled + 2026): {len(passing)}")
    print("History-selected:", history_best["config"], "->", history_best["herbert_2026"])
    for r in passing[:5]:
        print(
            "PASS",
            r["config"],
            "QB26",
            r["qb_2026"],
            "H26",
            r["herbert_2026"],
        )


if __name__ == "__main__":
    main()
