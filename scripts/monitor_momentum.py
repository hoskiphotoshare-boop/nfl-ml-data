#!/usr/bin/env python3
"""Live, out-of-sample monitor for the player momentum layer.

The promotion gate is walk-forward, but the current season's remaining weeks
are still unseen.  This script keeps the first pre-kickoff projection for each
player-week, joins realised ``fantasy_points`` after the game, and reports
base-vs-momentum MAE/bias by position.

It is intentionally monitoring-only: it never changes a model or a projection.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import polars as pl

# Running this file as a script puts ``scripts/`` on sys.path, not the repo
# root, so ``from src.features import ...`` silently failed and the monitor
# graded raw nflverse points (kickers read 0.0). Add the root explicitly.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:  # imported as a script from the repo root
    from src.features import build_player_features
except Exception as exc:  # pragma: no cover - degrade to raw scoring if unavailable
    print(f"Scoring helper unavailable ({exc}); grading raw fantasy_points.")
    build_player_features = None

PLAYERS = "predictions/players_week.json"
STATS = "data/player_stats_latest.parquet"
LEDGER = "reports/momentum_live_ledger.json"
OUTPUT = "reports/momentum_live_monitor.json"

# A position needs this many graded player-weeks before a drift flag is
# actionable.  Below it, the report is descriptive only.
MIN_GROUP_N = 20
DRIFT_MAE = 0.15
DRIFT_BIAS = 0.5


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


def _key(entry: dict) -> str:
    return f"{entry.get('season')}_{entry.get('week')}_{entry.get('player_id')}"


def record_players(players: list[dict], ledger: dict, captured_at: str) -> int:
    """Keep the first pre-kickoff projection for each player-week."""
    entries = ledger.setdefault("entries", {})
    added = 0
    for player in players:
        if not isinstance(player, dict) or not player.get("player_id"):
            continue
        base = player.get("base_prediction")
        delta = player.get("momentum_delta")
        if base is None and player.get("projected_fantasy_points") is not None:
            base = float(player["projected_fantasy_points"]) - float(delta or 0.0)
        if base is None:
            continue
        entry = {
            "season": player.get("season"),
            "week": player.get("week"),
            "player_id": str(player.get("player_id")),
            "name": player.get("name"),
            "position": player.get("position"),
            "team": player.get("team"),
            "game_id": player.get("game_id"),
            "captured_at": captured_at,
            "base_prediction": round(float(base), 2),
            "momentum_delta": round(float(delta or 0.0), 2),
            "prediction": round(float(base) + float(delta or 0.0), 2),
            "published_prediction": player.get("projected_fantasy_points"),
        }
        key = _key(entry)
        if key not in entries:
            entries[key] = entry
            added += 1
    ledger["updated_at"] = captured_at
    return added


def _actuals() -> pl.DataFrame | None:
    if not os.path.exists(STATS):
        return None
    try:
        frame = pl.read_parquet(STATS)
    except Exception:
        return None
    required = {"player_id", "season", "week", "fantasy_points"}
    if not required.issubset(set(frame.columns)):
        return None
    # Grade on the scoring the models were trained on. The raw nflverse
    # ``fantasy_points`` column omits kicking entirely (every kicker reads 0.0)
    # and uses a different formula for RB/WR/TE, so comparing against it
    # measured the scoring mismatch, not the momentum layer. Kickoff
    # ``build_player_features`` recomputes half-PPR including fg_made/pat_made.
    # Only rebuild when the frame actually carries scoring inputs; a fixture
    # with just a ``fantasy_points`` column keeps the raw values.
    scoring_inputs = {
        "passing_yards",
        "rushing_yards",
        "receptions",
        "fg_made",
        "pat_made",
    }
    if build_player_features is not None and scoring_inputs & set(frame.columns):
        try:
            frame = frame.with_columns(
                build_player_features(frame)["fantasy_points"].alias("fantasy_points")
            )
        except Exception as exc:  # pragma: no cover - research guard
            print(f"Scoring rebuild unavailable ({exc}); grading raw fantasy_points.")
    return (
        frame.filter(pl.col("fantasy_points").is_not_null())
        .group_by(["player_id", "season", "week"])
        .agg(pl.col("fantasy_points").sum().alias("actual"))
    )


def summarize_entries(entries: list[dict]) -> dict:
    """Compute base-vs-momentum MAE/bias by position and pooled."""
    graded = [
        entry
        for entry in entries
        if entry.get("actual") is not None
        and entry.get("base_prediction") is not None
        and entry.get("momentum_delta") is not None
    ]
    groups: dict[str, list[dict]] = {}
    for entry in graded:
        groups.setdefault(str(entry.get("position") or "?"), []).append(entry)

    def metrics(rows: list[dict]) -> dict:
        if not rows:
            return {"n": 0}
        base_errors = [
            float(row["actual"]) - float(row["base_prediction"]) for row in rows
        ]
        mom_errors = [
            float(row["actual"])
            - (float(row["base_prediction"]) + float(row["momentum_delta"]))
            for row in rows
        ]
        return {
            "n": len(rows),
            "mae_base": round(sum(abs(e) for e in base_errors) / len(rows), 4),
            "mae_momentum": round(sum(abs(e) for e in mom_errors) / len(rows), 4),
            "bias_base": round(sum(base_errors) / len(rows), 4),
            "bias_momentum": round(sum(mom_errors) / len(rows), 4),
            "delta_mae": round(
                sum(abs(e) for e in mom_errors) / len(rows)
                - sum(abs(e) for e in base_errors) / len(rows),
                4,
            ),
        }

    # A position with no momentum applied has a structurally zero delta: base
    # and momentum are the same number, so `delta_mae == 0` carries no
    # information and any "bias" flag would describe the base model, not the
    # momentum layer. K is exactly this case. Report such positions as not
    # evaluated instead of flagging them.
    evaluable = {
        group: rows
        for group, rows in groups.items()
        if any(float(row.get("momentum_delta") or 0.0) != 0.0 for row in rows)
    }
    not_evaluated = {
        group: {"n": len(rows), "reason": "momentum_not_applied"}
        for group, rows in sorted(groups.items())
        if group not in evaluable
    }
    by_position = {group: metrics(rows) for group, rows in sorted(evaluable.items())}
    evaluated_rows = [row for group in sorted(evaluable) for row in evaluable[group]]
    pooled = metrics(evaluated_rows)
    flags = []
    for group, values in by_position.items():
        if values.get("n", 0) < MIN_GROUP_N:
            continue
        if values.get("delta_mae", 0.0) > DRIFT_MAE:
            flags.append(
                {
                    "position": group,
                    "reason": "mae_worse",
                    "delta_mae": values["delta_mae"],
                }
            )
        if abs(values.get("bias_momentum", 0.0)) > DRIFT_BIAS:
            flags.append(
                {
                    "position": group,
                    "reason": "bias",
                    "bias_momentum": values["bias_momentum"],
                }
            )
    return {
        "status": "evaluated" if pooled.get("n", 0) >= MIN_GROUP_N else "monitor_only",
        "graded": len(graded),
        "evaluated": len(evaluated_rows),
        "by_position": by_position,
        "not_evaluated": not_evaluated,
        "pooled": pooled,
        "flags": flags,
        "thresholds": {
            "min_group_n": MIN_GROUP_N,
            "drift_mae": DRIFT_MAE,
            "drift_bias": DRIFT_BIAS,
        },
    }


def rolling_summary(entries: list[dict], weeks: int = 4) -> dict:
    weeks_seen = sorted(
        {
            int(entry["week"])
            for entry in entries
            if entry.get("week") is not None and entry.get("actual") is not None
        }
    )
    if not weeks_seen:
        return {"weeks": [], **summarize_entries([])}
    keep = set(weeks_seen[-weeks:])
    return {
        "weeks": sorted(keep),
        **summarize_entries(
            [entry for entry in entries if entry.get("week") in keep]
        ),
    }


def main() -> None:
    now = datetime.now(timezone.utc).isoformat()
    ledger = load_json(LEDGER, {"entries": {}})
    if not isinstance(ledger, dict):
        ledger = {"entries": {}}
    players = load_json(PLAYERS, [])
    if isinstance(players, list):
        added = record_players(players, ledger, now)
    else:
        added = 0

    actuals = _actuals()
    entries = list((ledger.get("entries") or {}).values())
    if actuals is not None and entries:
        lookup = {
            (str(row["player_id"]), int(row["season"]), int(row["week"])): float(
                row["actual"]
            )
            for row in actuals.iter_rows(named=True)
        }
        for entry in entries:
            key = (
                str(entry.get("player_id")),
                int(entry.get("season") or 0),
                int(entry.get("week") or 0),
            )
            entry["actual"] = lookup.get(key)

    # Persist the ledger itself. Without this the monitor started from an empty
    # ledger on every run, so past projections were never kept and nothing could
    # ever be graded.
    write_json(LEDGER, ledger)

    report = {
        "generated_at": now,
        "added": added,
        "ledger_entries": len(entries),
        "all": summarize_entries(entries),
        "rolling_4w": rolling_summary(entries, 4),
        "note": (
            "Monitoring only. Base is the model before momentum; momentum adds "
            "momentum_delta. Weather is excluded from this comparison."
        ),
    }
    write_json(OUTPUT, report)
    print(
        f"Momentum monitor: {report['all'].get('graded', 0)} graded; "
        f"status {report['all'].get('status')}; flags {len(report['all'].get('flags', []))}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Momentum monitor error: {exc}")
