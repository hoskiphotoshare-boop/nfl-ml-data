#!/usr/bin/env python3
"""One-off repair of the movement ledger's published spread sign.

Before the 2026-12-10 fix, ``market_adjust`` blended the book's home handicap
(negative = home favoured) into the model's home margin (positive = home
favoured) without converting the sign.  ``model_spread_final`` in the ledger is
therefore wrong for every graded entry that had a spread move.

The corrected value is recoverable exactly: the ledger stores the pure spread,
the spread weight and the book spread.  This script rewrites only that field,
marks the entry, and never touches probabilities, totals or CLV.

Run once:

    python scripts/repair_movement_ledger_spreads.py

It is idempotent: a second run finds nothing to change.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

LEDGER = "reports/movement_ledger.json"


def repaired_spread(entry: dict) -> float | None:
    adjustment = entry.get("adjustment") or {}
    pure = entry.get("model_spread_pure")
    book = entry.get("market_spread")
    weight = adjustment.get("w_spread")
    if pure is None or book is None or not weight:
        return None
    return round((1.0 - float(weight)) * float(pure) + float(weight) * (-float(book)), 1)


def main() -> None:
    with open(LEDGER, encoding="utf-8") as handle:
        ledger = json.load(handle)
    changed = 0
    checked = 0
    stamp = datetime.now(timezone.utc).isoformat()
    for entry in (ledger.get("entries") or {}).values():
        # Not only graded rows: the ledger keeps its first capture, so an
        # ungraded row captured before the fix would carry the wrong final
        # spread into the evaluation once the game finishes.
        if not (entry.get("adjustment") or {}).get("applied"):
            continue
        if not (entry.get("adjustment") or {}).get("w_spread"):
            continue
        checked += 1
        fixed = repaired_spread(entry)
        current = entry.get("model_spread_final")
        if fixed is None or current is None:
            continue
        if abs(float(current) - fixed) < 0.05:
            continue
        entry["model_spread_final_unfixed"] = current
        entry["model_spread_final"] = fixed
        entry["spread_sign_fix_at"] = stamp
        changed += 1
    with open(LEDGER, "w", encoding="utf-8") as handle:
        json.dump(ledger, handle, indent=2)
    print(f"Movement ledger spread repair: {changed} of {checked} blended entries rewritten")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Movement ledger spread repair error: {exc}")
