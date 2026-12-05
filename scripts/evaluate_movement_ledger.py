#!/usr/bin/env python3
"""Evaluate pure model vs market-movement-adjusted model from the ledger.

This is deliberately conservative: with a small graded sample it reports
descriptive metrics and refuses to recommend a promotion.  The market blend
stays a bounded prior until the sample and confidence interval justify a
change.
"""

from __future__ import annotations

import json
import math
import os

LEDGER = "reports/movement_ledger.json"
OUTPUT = "reports/movement_evaluation.json"
MIN_GRADED = 100


def load_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


def write_json(path: str, payload) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _clip(prob: float) -> float:
    return min(max(float(prob), 1e-6), 1 - 1e-6)


def log_loss(rows: list[dict], key: str) -> float | None:
    usable = [
        row
        for row in rows
        if row.get("actual_home_win") is not None and row.get(key) is not None
    ]
    if not usable:
        return None
    total = 0.0
    for row in usable:
        p = _clip(row[key])
        y = int(row["actual_home_win"])
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return round(total / len(usable), 5)


def brier(rows: list[dict], key: str) -> float | None:
    usable = [
        row
        for row in rows
        if row.get("actual_home_win") is not None and row.get(key) is not None
    ]
    if not usable:
        return None
    return round(
        sum((float(row[key]) - int(row["actual_home_win"])) ** 2 for row in usable)
        / len(usable),
        5,
    )


def mae(rows: list[dict], prediction_key: str, actual_key: str) -> float | None:
    usable = [
        row
        for row in rows
        if row.get(prediction_key) is not None and row.get(actual_key) is not None
    ]
    if not usable:
        return None
    return round(
        sum(
            abs(float(row[prediction_key]) - float(row[actual_key]))
            for row in usable
        )
        / len(usable),
        4,
    )


def summarize(rows: list[dict]) -> dict:
    graded = [row for row in rows if row.get("graded")]
    applied = [
        row for row in graded if (row.get("adjustment") or {}).get("applied")
    ]
    unapplied = [
        row for row in graded if not (row.get("adjustment") or {}).get("applied")
    ]
    clv = [row["clv_prob"] for row in graded if row.get("clv_prob") is not None]
    return {
        "graded": len(graded),
        "applied": len(applied),
        "unapplied": len(unapplied),
        "ml": {
            "log_loss_pure": log_loss(graded, "model_prob_pure"),
            "log_loss_final": log_loss(graded, "model_prob_final"),
            "brier_pure": brier(graded, "model_prob_pure"),
            "brier_final": brier(graded, "model_prob_final"),
        },
        "total": {
            "mae_pure": mae(graded, "model_total_pure", "actual_total"),
            "mae_final": mae(graded, "model_total_final", "actual_total"),
        },
        "spread": {
            "mae_pure": mae(graded, "model_spread_pure", "actual_margin"),
            "mae_final": mae(graded, "model_spread_final", "actual_margin"),
        },
        "clv": {
            "n": len(clv),
            "mean_prob": round(sum(clv) / len(clv), 4) if clv else None,
            "positive_rate": round(
                sum(1 for value in clv if value > 0) / len(clv), 4
            )
            if clv
            else None,
        },
        "by_applied": {
            "applied": summarize_subset(applied),
            "unapplied": summarize_subset(unapplied),
        },
    }


def summarize_subset(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "log_loss_pure": log_loss(rows, "model_prob_pure"),
        "log_loss_final": log_loss(rows, "model_prob_final"),
        "total_mae_pure": mae(rows, "model_total_pure", "actual_total"),
        "total_mae_final": mae(rows, "model_total_final", "actual_total"),
    }


def main() -> None:
    ledger = load_json(LEDGER, {"entries": {}})
    entries = list((ledger.get("entries") or {}).values())
    result = summarize(entries)
    result["status"] = (
        "evaluated" if result["graded"] >= MIN_GRADED else "monitor_only"
    )
    result["min_graded"] = MIN_GRADED
    result["note"] = (
        "Promotion requires a pre-registered improvement in log loss/Brier with "
        "a confidence interval, not a point estimate on a small sample."
    )
    write_json(OUTPUT, result)
    print(
        f"Movement evaluation: {result['graded']} graded; status {result['status']}; "
        f"ML log loss {result['ml']['log_loss_pure']} -> {result['ml']['log_loss_final']}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Movement evaluation error: {exc}")
