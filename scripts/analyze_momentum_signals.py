#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Signal-stability inventory for the Phase C momentum model.

For every leakage-safe state feature, measure its correlation with the next
week's baseline residual (actual - pred), per season and per position. A
candidate momentum signal must keep the same sign across seasons; otherwise a
single coefficient cannot generalize.

Writes ``reports/momentum_signal_inventory.json``.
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

REPORT_PATH = "reports/momentum_signal_inventory.json"
SEASONS = (2024, 2025, 2026)


def baseline_predictions() -> pl.DataFrame:
    """Walk-forward baseline predictions with the full state row attached."""
    df, state, _ = b.build_joined()
    baseline_features = t.trained_feature_names()
    frames = []
    for group, positions in t.POSITION_GROUPS.items():
        group_df = df.filter(pl.col("position").is_in(positions))
        if group_df.height < 200:
            continue
        for season in SEASONS:
            train = group_df.filter(pl.col("season") < season)
            test = group_df.filter(pl.col("season") == season)
            if train.height < 100 or test.height < 20:
                continue
            features = b.usable_features(train, baseline_features)
            pred = b.fit_predict(train, test, features)
            frames.append(
                test.with_columns(
                    pl.Series("pred", pred),
                    pl.lit(group).alias("group"),
                )
            )
    return pl.concat(frames)


def candidate_columns(df: pl.DataFrame) -> list[str]:
    cols = [
        c
        for c in df.columns
        if c.startswith("state_roll_")
        or c.startswith("state_trend_")
        or c.startswith("cusum_")
    ]
    cols += ["change_point_flag"]
    return [c for c in cols if c in df.columns]


def corr(frame: pl.DataFrame, col: str) -> tuple[float, int]:
    f = frame.filter(pl.col(col).is_not_null())
    if f.height < 20:
        return float("nan"), f.height
    x = f[col].to_numpy().astype(float)
    y = f["resid"].to_numpy().astype(float)
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), f.height
    return round(float(np.corrcoef(x, y)[0, 1]), 4), f.height


def main() -> None:
    rows = baseline_predictions().with_columns(
        (pl.col("fantasy_points") - pl.col("pred")).alias("resid")
    )
    candidates = candidate_columns(rows)

    by_feature: dict[str, dict] = {}
    for col in candidates:
        entry = {"pooled": corr(rows, col)}
        for season in SEASONS:
            entry[str(season)] = corr(rows.filter(pl.col("season") == season), col)
        by_position = {}
        for group in sorted(rows["group"].unique().to_list()):
            by_position[group] = {
                str(season): corr(
                    rows.filter(
                        (pl.col("group") == group) & (pl.col("season") == season)
                    ),
                    col,
                )
                for season in SEASONS
            }
        entry["by_position"] = by_position
        by_feature[col] = entry

    # Sign stability: same sign in all three seasons, with a minimum magnitude.
    def stable(entry: dict, min_abs: float = 0.02) -> bool:
        vals = [entry[str(s)][0] for s in SEASONS]
        if any(np.isnan(v) for v in vals):
            return False
        signs = {np.sign(v) for v in vals if abs(v) >= min_abs}
        return len(signs) == 1 and all(abs(v) >= min_abs for v in vals)

    stable_pooled = [
        (col, [by_feature[col][str(s)][0] for s in SEASONS])
        for col in candidates
        if stable(by_feature[col])
    ]
    stable_pooled.sort(key=lambda x: -min(abs(v) for v in x[1]))

    stable_by_position = {}
    for group in sorted(rows["group"].unique().to_list()):
        hits = []
        for col in candidates:
            entry = by_feature[col]["by_position"][group]
            if stable(entry):
                hits.append((col, [entry[str(s)][0] for s in SEASONS]))
        hits.sort(key=lambda x: -min(abs(v) for v in x[1]))
        stable_by_position[group] = hits

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": (
            "Correlation of leakage-safe state features with next-week baseline "
            "residual. Stable features keep the same sign across 2024-2026."
        ),
        "n_rows": rows.height,
        "candidates": candidates,
        "by_feature": by_feature,
        "stable_pooled": stable_pooled,
        "stable_by_position": stable_by_position,
    }
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote {REPORT_PATH} ({rows.height} rows, {len(candidates)} candidates)")
    print("\nStable pooled features (corr by 2024/2025/2026):")
    for col, vals in stable_pooled[:25]:
        print(f"  {col:45} {vals}")
    for group, hits in stable_by_position.items():
        print(f"\nStable {group} features:")
        for col, vals in hits[:10]:
            print(f"  {col:45} {vals}")


if __name__ == "__main__":
    main()
