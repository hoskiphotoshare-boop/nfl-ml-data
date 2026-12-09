#!/usr/bin/env python3
"""Does refitting the match model on the current season help in-season?

The live bundle is fit on seasons *before* the latest one. That keeps a clean
holdout for reporting, but it also throws away every completed game of the
season being predicted. This prequential test refits once per week using all
games played before that week (including the current season) and compares the
result with the current static-fit baseline.

No leakage: each week's prediction uses only earlier weeks. The question is
whether the extra current-season information beats the stale fit.

Gate (pre-registered): pooled log loss must improve by at least 0.003 with a
paired bootstrap 95% CI excluding zero, and no season may regress by more than
0.005. Otherwise the static fit stays.
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_models import load_features, prepare_match_matrix

FEATURES = "features/match_features.parquet"
OUTPUT = "reports/current_season_refit.json"
MIN_IMPROVEMENT = 0.003
MAX_SEASON_REGRESSION = 0.005
EVAL_SEASONS = (2024, 2025, 2026)


def fit_predict(X_train, y_train, X_test) -> np.ndarray:
    model = LogisticRegression(max_iter=4000, C=0.03)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


def evaluate(y: np.ndarray, prob: np.ndarray) -> dict:
    pred = (prob >= 0.5).astype(int)
    return {
        "n": int(len(y)),
        "log_loss": round(float(log_loss(y, prob)), 5),
        "brier": round(float(np.mean((prob - y) ** 2)), 5),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
    }


def bootstrap_delta(y, base, refit, draws=2000, seed=7) -> list[float]:
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        deltas.append(
            float(log_loss(y[idx], refit[idx]) - log_loss(y[idx], base[idx]))
        )
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return [round(float(lo), 5), round(float(hi), 5)]


def run() -> dict:
    df = load_features()
    if df is None:
        raise SystemExit(f"{FEATURES} not found; run build_features.py first")
    X, y, feature_cols = prepare_match_matrix(df)
    seasons = df["season"].to_numpy()
    weeks = df["week"].to_numpy()

    seasons_out = []
    pooled = {"y": [], "base": [], "refit": [], "season": []}
    for season in EVAL_SEASONS:
        test_mask = seasons == season
        if not test_mask.any():
            continue
        train_mask = seasons < season
        base = fit_predict(X[train_mask], y[train_mask], X[test_mask])

        refit = np.full(int(test_mask.sum()), np.nan)
        test_weeks = sorted(int(w) for w in np.unique(weeks[test_mask]))
        for week in test_weeks:
            fit_mask = train_mask | ((seasons == season) & (weeks < week))
            week_mask = test_mask & (weeks == week)
            if not week_mask.any():
                continue
            refit[week_mask[test_mask]] = fit_predict(
                X[fit_mask], y[fit_mask], X[week_mask]
            )
        if np.isnan(refit).any():
            raise SystemExit("refit produced missing predictions")

        y_season = y[test_mask]
        base_metrics = evaluate(y_season, base)
        refit_metrics = evaluate(y_season, refit)
        seasons_out.append(
            {
                "season": season,
                "weeks": test_weeks,
                "baseline": base_metrics,
                "refit_through_current_season": refit_metrics,
                "delta_log_loss": round(
                    refit_metrics["log_loss"] - base_metrics["log_loss"], 5
                ),
                "delta_brier": round(
                    refit_metrics["brier"] - base_metrics["brier"], 5
                ),
                "delta_accuracy": round(
                    refit_metrics["accuracy"] - base_metrics["accuracy"], 4
                ),
            }
        )
        pooled["y"].extend(y_season.tolist())
        pooled["base"].extend(base.tolist())
        pooled["refit"].extend(refit.tolist())
        pooled["season"].extend([season] * len(y_season))

    y_all = np.array(pooled["y"])
    base_all = np.array(pooled["base"])
    refit_all = np.array(pooled["refit"])
    pooled_metrics = {
        "baseline": evaluate(y_all, base_all),
        "refit_through_current_season": evaluate(y_all, refit_all),
        "delta_log_loss": round(
            evaluate(y_all, refit_all)["log_loss"]
            - evaluate(y_all, base_all)["log_loss"],
            5,
        ),
        "delta_brier": round(
            evaluate(y_all, refit_all)["brier"] - evaluate(y_all, base_all)["brier"],
            5,
        ),
        "delta_log_loss_ci95": bootstrap_delta(y_all, base_all, refit_all),
    }

    worst = max(row["delta_log_loss"] for row in seasons_out)
    passed = (
        pooled_metrics["delta_log_loss"] <= -MIN_IMPROVEMENT
        and pooled_metrics["delta_log_loss_ci95"][1] < 0
        and worst <= MAX_SEASON_REGRESSION
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "logistic C=0.03",
        "features": len(feature_cols),
        "gate": {
            "min_improvement": MIN_IMPROVEMENT,
            "max_season_regression": MAX_SEASON_REGRESSION,
            "passed": bool(passed),
        },
        "seasons": seasons_out,
        "pooled": pooled_metrics,
        "note": (
            "Prequential: each week is predicted from games played before it. "
            "A pass means the live bundle should be refit on all available "
            "seasons, while holdout metrics stay from the time split."
        ),
    }


def main() -> None:
    report = run()
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    for row in report["seasons"]:
        print(
            f"{row['season']}: n={row['baseline']['n']} "
            f"log loss {row['baseline']['log_loss']} -> "
            f"{row['refit_through_current_season']['log_loss']} "
            f"(delta {row['delta_log_loss']})"
        )
    pooled = report["pooled"]
    print(
        f"pooled: {pooled['baseline']['log_loss']} -> "
        f"{pooled['refit_through_current_season']['log_loss']} "
        f"(delta {pooled['delta_log_loss']}, CI {pooled['delta_log_loss_ci95']})"
    )
    print("gate:", report["gate"])


if __name__ == "__main__":
    main()
