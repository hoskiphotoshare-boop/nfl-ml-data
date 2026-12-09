#!/usr/bin/env python3
"""Persist a forward movement ledger from the current market comparison.

The historical snapshot archive is too short to tune the market blend.  This
ledger records, for every game, the pure model, the published (adjusted) model,
the market, the movement inputs and (once available) the result.  A later
evaluation can then compare pure vs adjusted without reconstructing old runs.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import polars as pl

COMPARISON = "reports/market_comparison.json"
SCHEDULES = "data/schedules.parquet"
LINE_MOVEMENT = "reports/line_movement.json"
OUTPUT = "reports/movement_ledger.json"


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


def load_closing() -> dict[tuple, dict]:
    payload = load_json(LINE_MOVEMENT, {})
    rows = payload.get("games_detail", []) if isinstance(payload, dict) else []
    return {
        (row.get("home_team"), row.get("away_team"), row.get("commence_time")): row
        for row in rows
        if isinstance(row, dict)
    }


def _team_names() -> dict[str, str]:
    try:
        from compare_market import team_name_map

        return team_name_map()
    except Exception:
        return {}


def _full(name: str, names: dict[str, str]) -> str:
    return names.get(str(name or "").upper(), name)


def closing_for(
    row: dict, closing: dict, names: dict[str, str]
) -> dict | None:
    """Match an abbreviation-keyed comparison to a full-name movement row."""
    commence = row.get("commence_time")
    home = row.get("home_team")
    away = row.get("away_team")
    candidates = [
        (_full(home, names), _full(away, names), commence),
        (home, away, commence),
    ]
    for key in candidates:
        if key in closing:
            return closing[key]
    return None


def load_scores() -> dict[str, dict]:
    if not os.path.exists(SCHEDULES):
        return {}
    try:
        frame = pl.read_parquet(SCHEDULES)
    except Exception:
        return {}
    required = {"game_id", "home_score", "away_score"}
    if not required.issubset(set(frame.columns)):
        return {}
    out = {}
    for row in frame.filter(
        pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()
    ).iter_rows(named=True):
        out[str(row["game_id"])] = {
            "home_score": int(row["home_score"]),
            "away_score": int(row["away_score"]),
        }
    return out


def entry_from_comparison(
    row: dict, captured_at: str, closing: dict | None = None
) -> dict:
    adjustment = row.get("market_adjustment") or {}
    closing = closing or {}
    entry = {
        "season": row.get("season"),
        "week": row.get("week"),
        "game_id": str(row.get("game_id")),
        "commence_time": row.get("commence_time"),
        "home_team": row.get("home_team"),
        "away_team": row.get("away_team"),
        "captured_at": captured_at,
        "model_prob_pure": row.get("model_home_win_prob_pure"),
        "model_prob_final": row.get("model_home_win_prob"),
        "market_prob": row.get("market_home_win_prob"),
        "model_total_pure": row.get("model_total_pure"),
        "model_total_final": row.get("model_total"),
        "market_total": row.get("market_total"),
        "model_spread_pure": row.get("model_spread_pure"),
        "model_spread_final": row.get("model_spread"),
        "market_spread": row.get("market_spread"),
        "edge": row.get("edge"),
        "best_market": row.get("best_market"),
        "best_edge": row.get("best_edge"),
        "movement": {
            "ml_move": (adjustment.get("ml_move")),
            "total_move": (adjustment.get("total_move")),
            "spread_move": (adjustment.get("spread_move")),
        },
        "adjustment": {
            "applied": adjustment.get("applied"),
            "mode": adjustment.get("mode"),
            "w_ml": adjustment.get("w_ml"),
            "w_total": adjustment.get("w_total"),
            "w_spread": adjustment.get("w_spread"),
            "w_prob": adjustment.get("w_prob"),
            "odds_age_hours": adjustment.get("odds_age_hours"),
        },
    }
    entry["closing_ml_prob"] = closing.get("closing_ml_prob")
    entry["closing_total"] = closing.get("closing_total")
    entry["closing_spread"] = closing.get("closing_spread")
    entry["closing_is_true"] = closing.get("closing_is_true")
    market_prob = entry.get("market_prob")
    close_prob = entry.get("closing_ml_prob")
    entry["clv_prob"] = (
        round(float(close_prob) - float(market_prob), 4)
        if close_prob is not None and market_prob is not None
        else None
    )
    market_total = entry.get("market_total")
    close_total = entry.get("closing_total")
    entry["clv_total"] = (
        round(float(close_total) - float(market_total), 3)
        if close_total is not None and market_total is not None
        else None
    )
    market_spread = entry.get("market_spread")
    close_spread = entry.get("closing_spread")
    entry["clv_spread"] = (
        round(float(close_spread) - float(market_spread), 3)
        if close_spread is not None and market_spread is not None
        else None
    )
    return entry


def apply_score(entry: dict, scores: dict[str, dict]) -> dict:
    score = scores.get(str(entry.get("game_id")))
    if not score:
        entry["graded"] = False
        return entry
    home = score["home_score"]
    away = score["away_score"]
    entry.update(
        {
            "graded": True,
            "home_score": home,
            "away_score": away,
            "actual_home_win": 1 if home > away else 0,
            "actual_total": home + away,
            "actual_margin": home - away,
        }
    )
    return entry


def build(
    existing: dict,
    comparisons: list[dict],
    scores: dict,
    captured_at: str,
    closing: dict | None = None,
) -> dict:
    entries = existing.setdefault("entries", {})
    closing = closing or {}
    names = _team_names()
    for row in comparisons:
        if not isinstance(row, dict) or not row.get("game_id"):
            continue
        close_row = closing_for(row, closing, names)
        entry = entry_from_comparison(row, captured_at, close_row)
        key = str(entry["game_id"])
        prior = entries.get(key)
        if prior and prior.get("graded"):
            continue
        # Keep the latest pre-kickoff view; the first capture timestamp is
        # retained so a later run cannot hide how early the number was seen.
        if prior:
            entry["first_captured_at"] = prior.get("first_captured_at") or prior.get(
                "captured_at"
            )
        else:
            entry["first_captured_at"] = captured_at
        entries[key] = apply_score(entry, scores)
    # A game drops off the upcoming board as soon as it kicks off, so the
    # comparison loop above never sees it again. Re-score every stored entry
    # once results exist, otherwise finished games stay ungraded forever.
    for key, prior_entry in list(entries.items()):
        if not isinstance(prior_entry, dict) or prior_entry.get("graded"):
            continue
        entries[key] = apply_score(prior_entry, scores)
    existing["updated_at"] = captured_at
    return existing


def summarize(entries: dict) -> dict:
    rows = list(entries.values())
    graded = [row for row in rows if row.get("graded")]
    return {
        "games": len(rows),
        "graded": len(graded),
        "applied": sum(1 for row in rows if (row.get("adjustment") or {}).get("applied")),
        "with_movement": sum(
            1
            for row in rows
            if any(
                (row.get("movement") or {}).get(key) is not None
                for key in ("ml_move", "total_move", "spread_move")
            )
        ),
    }


def main() -> None:
    now = datetime.now(timezone.utc).isoformat()
    comparison = load_json(COMPARISON, {})
    rows = comparison.get("games", comparison if isinstance(comparison, list) else [])
    existing = load_json(OUTPUT, {"entries": {}})
    if not isinstance(existing, dict):
        existing = {"entries": {}}
    build(
        existing,
        rows if isinstance(rows, list) else [],
        load_scores(),
        now,
        load_closing(),
    )
    existing["summary"] = summarize(existing.get("entries", {}))
    write_json(OUTPUT, existing)
    print(
        f"Movement ledger: {existing['summary']['games']} games, "
        f"{existing['summary']['graded']} graded"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Movement ledger error: {exc}")
