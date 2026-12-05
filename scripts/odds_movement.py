#!/usr/bin/env python3
"""Canonical opening/current/closing line-movement reader.

All movement consumers (``compare_market``, ``line_movement`` and
``backtest_market``) should use this module so that "pre-kickoff only" and
"closing" mean the same thing everywhere.
"""

from __future__ import annotations

import glob
import json
import os
import re
from datetime import datetime, timedelta, timezone

SNAPSHOT_RE = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})(\d{2})Z")
DEFAULT_CLOSING_WINDOW_MINUTES = 60


def snapshot_stamp(path: str) -> datetime | None:
    match = SNAPSHOT_RE.search(os.path.basename(path))
    if not match:
        return None
    try:
        return datetime.strptime(
            f"{match.group(1)}T{match.group(2)}{match.group(3)}Z",
            "%Y-%m-%dT%H%MZ",
        ).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def implied_prob(price) -> float | None:
    try:
        value = float(price)
    except (TypeError, ValueError):
        return None
    return 1.0 / value if value > 1 else None


def _num(value) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def load_snapshots(history_glob: str = "market/history/*.json") -> list[tuple[datetime, list[dict]]]:
    snapshots: list[tuple[datetime, list[dict]]] = []
    for path in sorted(glob.glob(history_glob)):
        stamp = snapshot_stamp(path)
        if stamp is None:
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                events = json.load(handle)
        except Exception:
            continue
        if isinstance(events, list):
            snapshots.append((stamp, events))
    return snapshots


def summarize_snapshots(
    snapshots: list[tuple[datetime, list[dict]]],
    *,
    closing_window_minutes: int = DEFAULT_CLOSING_WINDOW_MINUTES,
) -> list[dict]:
    """Return one rich movement record per game.

    Snapshots at or after kickoff are ignored.  ``closing`` is the last
    pre-kickoff snapshot; ``closing_is_true`` says it was within the closing
    window rather than merely the latest available snapshot.
    """
    by_game: dict[tuple, list[tuple[datetime, dict]]] = {}
    for stamp, events in snapshots:
        for event in events:
            if not isinstance(event, dict):
                continue
            try:
                kickoff = datetime.fromisoformat(
                    str(event.get("commence_time", "")).replace("Z", "+00:00")
                )
            except Exception:
                kickoff = None
            if kickoff is not None and stamp >= kickoff:
                continue
            key = (
                event.get("home_team"),
                event.get("away_team"),
                event.get("commence_time"),
            )
            if not key[0] or not key[1] or not key[2]:
                continue
            by_game.setdefault(key, []).append((stamp, event))

    rows: list[dict] = []
    for key, points in by_game.items():
        points.sort(key=lambda item: item[0])
        opening_stamp, opening = points[0]
        latest_stamp, latest = points[-1]
        close_stamp, close = points[-1]
        try:
            kickoff = datetime.fromisoformat(
                str(key[2]).replace("Z", "+00:00")
            )
        except Exception:
            kickoff = None
        closing_is_true = bool(
            kickoff is not None
            and close_stamp < kickoff
            and close_stamp >= kickoff - timedelta(minutes=closing_window_minutes)
        )

        def delta(first, last, field):
            a, b = _num(first.get(field)), _num(last.get(field))
            return round(b - a, 3) if a is not None and b is not None else None

        open_ml_prob = implied_prob(opening.get("home_moneyline"))
        latest_ml_prob = implied_prob(latest.get("home_moneyline"))
        close_ml_prob = implied_prob(close.get("home_moneyline"))
        row = {
            "home_team": key[0],
            "away_team": key[1],
            "commence_time": key[2],
            "snapshots": len(points),
            "opening_seen_at": opening_stamp.isoformat(),
            "latest_seen_at": latest_stamp.isoformat(),
            "closing_seen_at": close_stamp.isoformat(),
            "closing_is_true": closing_is_true,
            "opening_phase": opening.get("snapshot_phase"),
            "closing_phase": close.get("snapshot_phase"),
            "open_total": _num(opening.get("total")),
            "latest_total": _num(latest.get("total")),
            "close_total": _num(close.get("total")),
            "total_move": delta(opening, latest, "total"),
            "open_home_spread": _num(opening.get("home_spread")),
            "latest_home_spread": _num(latest.get("home_spread")),
            "close_home_spread": _num(close.get("home_spread")),
            "spread_move": delta(opening, latest, "home_spread"),
            "open_home_ml": _num(opening.get("home_moneyline")),
            "latest_home_ml": _num(latest.get("home_moneyline")),
            "close_home_ml": _num(close.get("home_moneyline")),
            "home_ml_move": delta(opening, latest, "home_moneyline"),
            "open_ml_prob": round(open_ml_prob, 4) if open_ml_prob is not None else None,
            "latest_ml_prob": round(latest_ml_prob, 4) if latest_ml_prob is not None else None,
            "close_ml_prob": round(close_ml_prob, 4) if close_ml_prob is not None else None,
            "ml_move": round(latest_ml_prob - open_ml_prob, 4)
            if open_ml_prob is not None and latest_ml_prob is not None
            else None,
            "close_ml_move": round(close_ml_prob - open_ml_prob, 4)
            if open_ml_prob is not None and close_ml_prob is not None
            else None,
        }
        # Compatibility aliases used by the two report writers.
        row.update(
            {
                "first_spread": row["open_home_spread"],
                "latest_spread": row["latest_home_spread"],
                "first_total": row["open_total"],
                "first_home_ml": row["open_home_ml"],
            }
        )
        rows.append(row)
    rows.sort(key=lambda row: (row["commence_time"], row["home_team"]))
    return rows


def movement_map(rows: list[dict]) -> dict[tuple, dict]:
    return {
        (row["home_team"], row["away_team"], row["commence_time"]): row
        for row in rows
    }


def movement_for_event(
    movements: dict, home: str, away: str, commence: str | None
) -> dict | None:
    if not commence:
        return None
    return movements.get((home, away, commence)) or movements.get(
        (away, home, commence)
    )
