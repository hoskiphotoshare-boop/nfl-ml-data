#!/usr/bin/env python3
"""Evaluate pure model vs market-movement-adjusted model from the ledger.

This is deliberately conservative: with a small graded sample it reports
descriptive metrics and refuses to recommend a promotion.  The market blend
stays a bounded prior until the sample and confidence interval justify a
change.

Pre-registered promotion gate (fixed before the 100-game sample existed):

* sample: every graded ledger game, so games the blend did not change count as
  a zero delta instead of being dropped;
* effect: paired per-game loss delta ``pure - final`` (positive = the blend
  helps) on moneyline log loss and Brier score;
* the 80% paired bootstrap CI (2,000 draws, fixed seed) must exclude zero from
  below for both metrics;
* totals may not regress materially: the point MAE delta must stay under
  ``TOTAL_MAE_TOLERANCE`` points. This is a one-sided veto, not a second test,
  so a noisy totals interval cannot block a genuine moneyline gain;
* at least ``MIN_GRADED`` graded games.

The gate is mechanical: it returns ``promote`` / ``hold`` /
``insufficient_sample`` and can be checked without re-litigating the result.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

LEDGER = "reports/movement_ledger.json"
OUTPUT = "reports/movement_evaluation.json"
MIN_GRADED = 100
GATE_DRAWS = 2000
GATE_SEED = 20260601
GATE_LEVEL = 80
TOTAL_MAE_TOLERANCE = 0.25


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


def _score(row: dict, key: str, metric: str, actual_key: str | None = None) -> float | None:
    """Per-game loss for one metric, or None when the row cannot be scored."""
    if row.get(key) is None:
        return None
    if metric in ("log_loss", "brier"):
        if row.get("actual_home_win") is None:
            return None
        y = int(row["actual_home_win"])
        if metric == "brier":
            return (float(row[key]) - y) ** 2
        p = _clip(row[key])
        return -(y * math.log(p) + (1 - y) * math.log(1 - p))
    if metric == "mae":
        if actual_key is None or row.get(actual_key) is None:
            return None
        return abs(float(row[key]) - float(row[actual_key]))
    raise ValueError(f"unknown metric {metric}")


def _paired_scores(
    rows: list[dict],
    pure_key: str,
    final_key: str,
    metric: str,
    actual_key: str | None = None,
) -> tuple[list[float], list[float]]:
    pure: list[float] = []
    final: list[float] = []
    for row in rows:
        a = _score(row, pure_key, metric, actual_key)
        b = _score(row, final_key, metric, actual_key)
        if a is None or b is None:
            continue
        pure.append(a)
        final.append(b)
    return pure, final


def paired_bootstrap(
    pure: list[float],
    final: list[float],
    draws: int = GATE_DRAWS,
    seed: int = GATE_SEED,
    level: int = GATE_LEVEL,
) -> dict | None:
    """Paired game-level bootstrap of ``pure - final`` (positive = blend helps)."""
    if not pure or len(pure) != len(final):
        return None
    pure_arr = np.asarray(pure, dtype=float)
    final_arr = np.asarray(final, dtype=float)
    n = len(pure_arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    deltas = pure_arr[idx].mean(axis=1) - final_arr[idx].mean(axis=1)
    out = {"delta": round(float(pure_arr.mean() - final_arr.mean()), 5), "n": n}
    for tag, lvl in (("ci80", 80), ("ci95", 95)):
        lo, hi = np.percentile(deltas, [(100 - lvl) / 2, 100 - (100 - lvl) / 2])
        out[tag] = [round(float(lo), 5), round(float(hi), 5)]
    return out


def _gate_block(rows: list[dict]) -> dict:
    ml = paired_bootstrap(
        *_paired_scores(rows, "model_prob_pure", "model_prob_final", "log_loss")
    )
    brier_delta = paired_bootstrap(
        *_paired_scores(rows, "model_prob_pure", "model_prob_final", "brier")
    )
    total = paired_bootstrap(
        *_paired_scores(rows, "model_total_pure", "model_total_final", "mae", "actual_total")
    )
    return {"n": len(rows), "log_loss": ml, "brier": brier_delta, "total_mae": total}


def promotion_gate(rows: list[dict]) -> dict:
    """Mechanical promote/hold decision for the market-movement blend."""
    graded = [row for row in rows if row.get("graded")]
    applied = [
        row for row in graded if (row.get("adjustment") or {}).get("applied")
    ]
    primary = _gate_block(graded)
    diagnostics = {"applied_only": _gate_block(applied)}
    ready = len(graded) >= MIN_GRADED
    log_loss_ok = bool(primary["log_loss"] and primary["log_loss"]["ci80"][0] > 0)
    brier_ok = bool(primary["brier"] and primary["brier"]["ci80"][0] > 0)
    totals_ok = bool(
        primary["total_mae"]
        and primary["total_mae"]["delta"] > -TOTAL_MAE_TOLERANCE
    )
    if not ready:
        verdict = "insufficient_sample"
    elif log_loss_ok and brier_ok and totals_ok:
        verdict = "promote"
    else:
        verdict = "hold"
    return {
        "min_graded": MIN_GRADED,
        "graded": len(graded),
        "ready": ready,
        "level": GATE_LEVEL,
        "draws": GATE_DRAWS,
        "seed": GATE_SEED,
        "total_mae_tolerance": TOTAL_MAE_TOLERANCE,
        "primary": primary,
        "diagnostics": diagnostics,
        "criteria": {
            "sample_floor": ready,
            "log_loss_ci_excludes_zero": log_loss_ok,
            "brier_ci_excludes_zero": brier_ok,
            "totals_not_materially_worse": totals_ok,
        },
        "verdict": verdict,
    }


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
    gate = promotion_gate(entries)
    result["gate"] = gate
    result["note"] = (
        "Pre-registered gate: at 100 graded games the blend must improve both "
        "moneyline log loss and Brier with an 80% paired bootstrap CI excluding "
        "zero, and totals MAE may not regress by more than 0.25 points. Games "
        "the blend did not change stay in the sample as zero deltas."
    )
    write_json(OUTPUT, result)
    print(
        f"Movement evaluation: {result['graded']} graded; status {result['status']}; "
        f"gate {gate['verdict']}; "
        f"ML log loss {result['ml']['log_loss_pure']} -> {result['ml']['log_loss_final']}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Movement evaluation error: {exc}")
