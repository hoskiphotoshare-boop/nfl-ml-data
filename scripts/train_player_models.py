#!/usr/bin/env python3
"""Train per-position player fantasy models and write player projections.

Builds pre-game rolling player features from ``features/player_features.parquet``,
trains a HistGradientBoosting regressor per position group, evaluates on the
latest season, and writes ``predictions/players_week.json``.
"""

from __future__ import annotations

import bisect
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(__file__) + "/../")

import joblib
import numpy as np
import polars as pl

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.momentum import (
    apply_momentum_models,
    build_momentum_features,
    inference_momentum_features,
    train_momentum_models,
)

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

_ET = ZoneInfo("America/New_York") if ZoneInfo is not None else None


def _kickoff_utc(gameday, gametime) -> datetime | None:
    """Schedule gameday/gametime (ET) as an aware UTC timestamp."""
    try:
        day = datetime.strptime(str(gameday)[:10], "%Y-%m-%d")
    except Exception:
        return None
    hour = minute = 0
    if gametime:
        try:
            parts = str(gametime).strip().split(":")
            hour, minute = int(parts[0]), int(parts[1])
        except Exception:
            hour = minute = 0
    if _ET is None:
        return day.replace(hour=hour, minute=minute, tzinfo=timezone.utc)
    return day.replace(hour=hour, minute=minute, tzinfo=_ET).astimezone(timezone.utc)


WINDOW = 4
POSITION_GROUPS = {
    "QB": ["QB"],
    "RB": ["RB", "FB", "HB"],
    "WR": ["WR"],
    "TE": ["TE"],
    "K": ["K"],
}
TREND_COLS = ["fantasy_points", "targets", "carries", "offense_pct"]
ROLL_COLS = [
    "fantasy_points",
    "targets",
    "receptions",
    "yards",
    "touchdowns",
    "passing_yards",
    "passing_tds",
    "passing_interceptions",
    "rushing_yards",
    "rushing_tds",
    "carries",
    "attempts",
    "completions",
    "fg_made",
    "fg_att",
    "pat_made",
    "pat_att",
    "offense_snaps",
    "offense_pct",
    "defense_snaps",
    "defense_pct",
    "st_snaps",
    "st_pct",
]

# Causal availability features (Fix 1). All are computed from information that
# is known strictly before the row's game.
AVAILABILITY_COLS = [
    "missed_team_games_prev",
    "weeks_since_last_game",
    "ret_from_miss",
    "missed_prior_4",
    "team_qb_changed_prior",
    "team_qb_starts_prior4",
]

# Causal own-team offense context (Fix 2), lagged so only prior games are used.
TEAM_CONTEXT_COLS = [
    "team_pass_attempts_roll4",
    "team_carries_roll4",
    "team_plays_roll4",
    "team_off_epa_roll4",
    "team_points_roll4",
]

NEW_FEATURE_COLS = AVAILABILITY_COLS + TEAM_CONTEXT_COLS


def audit_fixes_enabled() -> bool:
    """Audited availability/team-context features, on by default.

    Set ``PLAYER_AUDIT_FIXES=0`` to fall back to the frozen 31-feature
    baseline. K is excluded via ``POSITION_FEATURE_MASK`` (no audited hole).
    """
    return os.environ.get("PLAYER_AUDIT_FIXES", "1") != "0"


# K has no audited availability/team-strength hole, and team points/EPA are not
# meaningful kicker inputs. Every other group uses the full new feature set.
POSITION_FEATURE_MASK = {
    "QB": set(NEW_FEATURE_COLS),
    "RB": set(NEW_FEATURE_COLS),
    "WR": set(NEW_FEATURE_COLS),
    "TE": set(NEW_FEATURE_COLS),
    "K": set(),
}


def masked_new_features(df: pl.DataFrame, group: str) -> pl.DataFrame:
    """Zero new features a position group must not use (K)."""
    allowed = POSITION_FEATURE_MASK.get(group, set())
    drop = [c for c in NEW_FEATURE_COLS if c not in allowed and c in df.columns]
    if not drop:
        return df
    return df.with_columns([pl.lit(0.0).alias(c) for c in drop])


def load_player_features() -> pl.DataFrame:
    path = "features/player_features.parquet"
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pl.read_parquet(path)


def upcoming_week() -> tuple[int | None, int | None]:
    """Season and week of the next unplayed game.

    Used to bound player rows and roster snapshots to the games that are
    actually being predicted. ``None`` means "unknown", and callers fall back
    to the previous unfiltered behaviour rather than emptying the board.
    """
    try:
        schedules = pl.read_parquet("data/schedules.parquet")
    except Exception:
        return None, None
    if "season" not in schedules.columns:
        return None, None

    season = int(schedules["season"].max())
    scoped = schedules.filter(pl.col("season") == season)
    if "week" not in scoped.columns:
        return season, None
    if {"home_score", "away_score"}.issubset(set(scoped.columns)):
        unplayed = scoped.filter(
            pl.col("home_score").is_null() | pl.col("away_score").is_null()
        )
        if unplayed.height:
            return season, int(unplayed["week"].min())
    return season, int(scoped["week"].max())


def latest_per_player(
    df: pl.DataFrame,
    id_col: str,
    season: int | None,
    keep_ids: set[str] | None = None,
) -> pl.DataFrame:
    """One row per player, restricted to players active in ``season``.

    Taking the last row across all history kept retired players on the board
    forever: Tom Brady's 2022 Buccaneers line was projected as a live 2026
    game, and 39 of 250 published players had no appearance in the current
    season. Rolling features still use full history; only the row that becomes
    a projection is filtered.

    ``keep_ids`` carries players who are on a current-season roster but have
    not appeared yet (returning from injury, newly signed), so they are not
    dropped along with the retired.
    """
    latest = df.sort(["season", "week"]).group_by(id_col).agg(pl.all().last())
    if season is not None and "season" in latest.columns:
        current = pl.col("season") >= season
        if keep_ids and id_col in {"player_id", "gsis_id"}:
            current = current | pl.col(id_col).is_in(sorted(keep_ids))
        latest = latest.filter(current)
    return latest


def add_position_group(df: pl.DataFrame) -> pl.DataFrame:
    expr = pl.lit("OTHER")
    for group, positions in POSITION_GROUPS.items():
        expr = (
            pl.when(pl.col("position").is_in(positions))
            .then(pl.lit(group))
            .otherwise(expr)
        )
    return df.with_columns(expr.alias("pos_group"))


def enrich_defense_rating(df: pl.DataFrame) -> pl.DataFrame:
    if "pos_group" not in df.columns:
        return df

    agg = (
        df.filter(pl.col("fantasy_points").is_not_null())
        .group_by(["season", "week", "opponent_team", "pos_group"])
        .agg(pl.col("fantasy_points").mean().alias("pts_allowed"))
        .sort(["opponent_team", "pos_group", "season", "week"])
    )
    agg = agg.with_columns(
        pl.col("pts_allowed")
        .shift(1)
        .rolling_mean(window_size=4, min_samples=1)
        .over(["opponent_team", "pos_group"])
        .alias("opp_def_rating")
    )
    means = agg.group_by("pos_group").agg(pl.col("pts_allowed").mean().alias("_mean"))
    agg = (
        agg.join(means, on="pos_group", how="left")
        .with_columns(pl.col("opp_def_rating").fill_null(pl.col("_mean")))
        .drop("_mean")
    )
    return df.join(
        agg.select("season", "week", "opponent_team", "pos_group", "opp_def_rating"),
        on=["season", "week", "opponent_team", "pos_group"],
        how="left",
    )


def enrich_context(df: pl.DataFrame) -> pl.DataFrame:
    path = None
    for candidate in ["data/schedules.parquet", "data/schedules.csv"]:
        if os.path.exists(candidate):
            path = candidate
            break
    if path is None:
        return df

    sched = pl.read_parquet(path) if path.endswith(".parquet") else pl.read_csv(path)
    date_col = "gameday" if "gameday" in sched.columns else ("date" if "date" in sched.columns else None)
    if date_col is None or "game_id" not in sched.columns:
        return df

    sched = sched.with_columns(
        pl.col(date_col).cast(pl.Utf8).str.to_date(strict=False).alias("_game_date")
    )
    select_cols = ["game_id", "home_team", "away_team", "_game_date"]
    if "div_game" in sched.columns:
        select_cols.append("div_game")
    sched = sched.select(select_cols)

    # Drop any existing flag first so the join adds exactly one `div_game`
    # (joining twice produces `div_game_right` and raises).
    if "div_game" in df.columns:
        df = df.drop("div_game")
    out = df.join(sched, on="game_id", how="left")
    out = out.with_columns(
        (pl.col("team") == pl.col("home_team")).cast(pl.Int8).alias("is_home")
    )
    if "div_game" not in out.columns:
        out = out.with_columns(pl.lit(0).cast(pl.Int8).alias("div_game"))
    else:
        out = out.with_columns(pl.col("div_game").fill_null(0).cast(pl.Int8).alias("div_game"))

    home = sched.select(
        "game_id", pl.col("home_team").alias("team"), pl.col("_game_date").alias("game_date")
    )
    away = sched.select(
        "game_id", pl.col("away_team").alias("team"), pl.col("_game_date").alias("game_date")
    )
    rest = (
        pl.concat([home, away])
        .sort(["team", "game_date", "game_id"])
        .with_columns(
            pl.col("game_date").diff().dt.total_days().over("team").alias("rest_days")
        )
        .with_columns(pl.col("rest_days").fill_null(7).clip(0, 21))
        .select("game_id", "team", "rest_days")
    )
    return out.join(rest, on=["game_id", "team"], how="left")


def _load_points_map() -> pl.DataFrame:
    """Per team-game points scored, from the schedules table.

    Returns a frame with ``season``, ``week``, ``team``, ``points`` (null when a
    game has no score yet). An empty, correctly-typed frame is returned when the
    schedule is unavailable so callers can join unconditionally.
    """
    empty = pl.DataFrame(
        schema={"season": pl.Int32, "week": pl.Int32, "team": pl.Utf8, "points": pl.Float64}
    )
    path = None
    for candidate in ["data/schedules.parquet", "data/schedules.csv"]:
        if os.path.exists(candidate):
            path = candidate
            break
    if path is None:
        return empty
    sched = pl.read_parquet(path) if path.endswith(".parquet") else pl.read_csv(path)
    required = {"season", "week", "home_team", "away_team", "home_score", "away_score"}
    if not required.issubset(set(sched.columns)):
        return empty
    home = sched.select(
        "season",
        "week",
        pl.col("home_team").alias("team"),
        pl.col("home_score").cast(pl.Float64, strict=False).alias("points"),
    )
    away = sched.select(
        "season",
        "week",
        pl.col("away_team").alias("team"),
        pl.col("away_score").cast(pl.Float64, strict=False).alias("points"),
    )
    return pl.concat([home, away])


def _team_game_table(df: pl.DataFrame) -> pl.DataFrame:
    """One row per team-game with offense volume, EPA, points and primary QB.

    ``passing_epa`` + ``rushing_epa`` are summed per team-game (receiving EPA is
    deliberately excluded so a pass is not counted twice). The primary QB is the
    QB with the most ``attempts`` in that team-game.
    """
    if "team" not in df.columns or "season" not in df.columns or "week" not in df.columns:
        return pl.DataFrame(
            schema={
                "season": pl.Int32,
                "week": pl.Int32,
                "team": pl.Utf8,
                "pass_attempts": pl.Float64,
                "carries": pl.Float64,
                "plays": pl.Float64,
                "off_epa": pl.Float64,
                "points": pl.Float64,
                "qb_id": pl.Utf8,
            }
        )

    def _num(col: str) -> pl.Expr:
        return pl.col(col).cast(pl.Float64, strict=False).fill_null(0.0)

    attempts = _num("attempts") if "attempts" in df.columns else pl.lit(0.0)
    carries = _num("carries") if "carries" in df.columns else pl.lit(0.0)
    pass_epa = _num("passing_epa") if "passing_epa" in df.columns else pl.lit(0.0)
    rush_epa = _num("rushing_epa") if "rushing_epa" in df.columns else pl.lit(0.0)

    tg = (
        df.group_by(["season", "week", "team"])
        .agg(
            attempts.sum().alias("pass_attempts"),
            carries.sum().alias("carries"),
            (attempts + carries).sum().alias("plays"),
            (pass_epa + rush_epa).sum().alias("off_epa"),
        )
        .sort(["team", "season", "week"])
    )

    id_col = (
        "player_id"
        if "player_id" in df.columns
        else ("gsis_id" if "gsis_id" in df.columns else "player_name")
    )
    if {"position", "attempts", id_col}.issubset(df.columns):
        qb = df.filter(
            (pl.col("position") == "QB")
            & pl.col("attempts").is_not_null()
            & (pl.col("attempts") > 0)
        )
    else:
        qb = df.head(0)
    if qb.height:
        primary = (
            qb.sort(["team", "season", "week", "attempts"])
            .group_by(["season", "week", "team"])
            .agg(pl.col(id_col).last().alias("qb_id"))
        )
        tg = tg.join(primary, on=["season", "week", "team"], how="left")
    else:
        tg = tg.with_columns(pl.lit(None, dtype=pl.Utf8).alias("qb_id"))

    tg = tg.join(_load_points_map(), on=["season", "week", "team"], how="left").with_columns(
        pl.col("points").fill_null(0.0)
    )
    return tg


def _roll4(history: list[dict]) -> dict:
    """Mean of the (up to) four prior team-games for each team-context column."""
    n = len(history)
    if n == 0:
        return {col: 0.0 for col in TEAM_CONTEXT_COLS}

    def _mean(key: str) -> float:
        return float(sum(g.get(key) or 0.0 for g in history) / n)

    return {
        "team_pass_attempts_roll4": _mean("pass_attempts"),
        "team_carries_roll4": _mean("carries"),
        "team_plays_roll4": _mean("plays"),
        "team_off_epa_roll4": _mean("off_epa"),
        "team_points_roll4": _mean("points"),
    }


def _qb_prior_features(history: list[dict], prev_qb, prev2_qb) -> tuple[int, int]:
    """(team_qb_changed_prior, team_qb_starts_prior4) from prior team-games only."""
    if prev_qb is not None and prev2_qb is not None:
        changed = 1 if prev_qb != prev2_qb else 0
    else:
        changed = 0
    starts = len({g.get("qb_id") for g in history if g.get("qb_id") is not None})
    return changed, starts


def _team_context_from_table(tg: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Training (lagged) team-context columns and next-game values per team."""
    train_rows: list[dict] = []
    next_map: dict[str, dict] = {}
    if tg.height == 0:
        return pl.DataFrame(
            schema={
                "season": pl.Int32,
                "week": pl.Int32,
                "team": pl.Utf8,
                **{c: pl.Float64 for c in TEAM_CONTEXT_COLS},
                "team_qb_changed_prior": pl.Int32,
                "team_qb_starts_prior4": pl.Int32,
            }
        ), next_map

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in tg.sort(["team", "season", "week"]).to_dicts():
        groups[(row["team"], row["season"])].append(row)

    for (team, season), games in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        games.sort(key=lambda g: g["week"])
        for i, game in enumerate(games):
            history = games[max(0, i - 4):i]
            feat = _roll4(history)
            prev_qb = games[i - 1]["qb_id"] if i >= 1 else None
            prev2_qb = games[i - 2]["qb_id"] if i >= 2 else None
            changed, starts = _qb_prior_features(history, prev_qb, prev2_qb)
            feat.update(
                {
                    "season": season,
                    "week": game["week"],
                    "team": team,
                    "team_qb_changed_prior": changed,
                    "team_qb_starts_prior4": starts,
                }
            )
            train_rows.append(feat)

        # The next game after the most recent completed one.
        history = games[-4:]
        nxt = _roll4(history)
        prev_qb = games[-1]["qb_id"] if len(games) >= 1 else None
        prev2_qb = games[-2]["qb_id"] if len(games) >= 2 else None
        changed, starts = _qb_prior_features(history, prev_qb, prev2_qb)
        nxt.update({"team_qb_changed_prior": changed, "team_qb_starts_prior4": starts})
        next_map[team] = nxt

    schema = {
        "season": pl.Int32,
        "week": pl.Int32,
        "team": pl.Utf8,
        **{c: pl.Float64 for c in TEAM_CONTEXT_COLS},
        "team_qb_changed_prior": pl.Int32,
        "team_qb_starts_prior4": pl.Int32,
    }
    return pl.DataFrame(train_rows, schema=schema), next_map


def _availability_structure(df: pl.DataFrame, id_col: str):
    """Pre-compute team-game weeks, primary QBs and player appearances."""
    team_weeks: dict[tuple, list[int]] = defaultdict(list)
    for row in df.select("season", "week", "team").unique().to_dicts():
        team_weeks[(row["season"], row["team"])].append(int(row["week"]))
    for key in team_weeks:
        team_weeks[key] = sorted(set(team_weeks[key]))

    appear: dict[tuple, set[int]] = defaultdict(set)
    for row in df.select(id_col, "season", "week").to_dicts():
        appear[(row[id_col], row["season"])].add(int(row["week"]))
    return team_weeks, appear


def _availability_for(
    pid: str,
    season: int,
    team: str,
    prev_week: int | None,
    current_week: int,
    team_weeks: dict,
    appear: dict,
) -> dict:
    """Causal availability features for one player-week query."""
    weeks = team_weeks.get((season, team), [])
    if prev_week is None:
        missed_prev = 0
        weeks_since = 0
    else:
        lo = bisect.bisect_right(weeks, prev_week)
        hi = bisect.bisect_left(weeks, current_week)
        missed_prev = max(0, hi - lo)
        weeks_since = min(10, max(0, current_week - prev_week))

    lo_w, hi_w = current_week - 4, current_week - 1
    candidates = weeks[
        bisect.bisect_left(weeks, lo_w):bisect.bisect_right(weeks, hi_w)
    ]
    played = appear.get((pid, season), set())
    missed_prior4 = sum(1 for w in candidates if w not in played)

    return {
        "missed_team_games_prev": int(missed_prev),
        "weeks_since_last_game": int(weeks_since),
        "ret_from_miss": 1 if missed_prev >= 1 else 0,
        "missed_prior_4": int(missed_prior4),
    }


def _previous_week_expr(id_col: str) -> pl.Expr:
    """Previous appearance week within the same season (null on first game)."""
    prev = pl.col("week").shift(1).over(id_col)
    same = pl.col("season") == pl.col("season").shift(1).over(id_col)
    return pl.when(same).then(prev).otherwise(None)


def _add_availability_features(df: pl.DataFrame, id_col: str) -> pl.DataFrame:
    """Attach the causal availability columns to a player-level frame.

    Only the four per-player columns are added here; the two ``team_qb_*``
    columns come from the team-game table so they are identical for every
    player on a team.
    """
    base_cols = AVAILABILITY_COLS[:4]
    if "team" not in df.columns:
        return df.with_columns([pl.lit(0).alias(c) for c in base_cols])

    team_weeks, appear = _availability_structure(df, id_col)
    ordered = df.with_columns(_previous_week_expr(id_col).alias("_prev_week"))
    records = []
    for row in ordered.select(id_col, "season", "week", "team", "_prev_week").to_dicts():
        records.append(
            _availability_for(
                row[id_col],
                int(row["season"]),
                row["team"],
                row["_prev_week"],
                int(row["week"]),
                team_weeks,
                appear,
            )
        )
    avail = pl.DataFrame(records, schema={c: pl.Int32 for c in base_cols})
    return df.with_columns(avail)


def _availability_next(
    df: pl.DataFrame, id_col: str, week_by_team: dict
) -> dict[str, dict]:
    """Availability features for each player's next game."""
    if "team" not in df.columns or df.height == 0:
        return {}
    team_weeks, appear = _availability_structure(df, id_col)
    latest = (
        df.sort(["season", "week"]).group_by(id_col).agg(pl.all().last())
    )
    out: dict[str, dict] = {}
    for row in latest.iter_rows(named=True):
        team = row.get("team")
        season = int(row["season"])
        prev_week = int(row["week"])
        current_week = week_by_team.get(team, prev_week + 1)
        out[row[id_col]] = _availability_for(
            row[id_col], season, team, prev_week, int(current_week), team_weeks, appear
        )
    return out


def build_rolling(df: pl.DataFrame) -> tuple[pl.DataFrame, str]:
    id_col = "player_id" if "player_id" in df.columns else ("gsis_id" if "gsis_id" in df.columns else "player_name")
    df = df.sort([id_col, "season", "week"])

    exprs = []
    for col in ROLL_COLS:
        if col in df.columns:
            exprs.append(
                pl.col(col)
                .cast(pl.Float64, strict=False)
                .fill_null(0.0)
                .shift(1)
                .rolling_mean(window_size=WINDOW, min_samples=1)
                .over(id_col)
                .alias(f"roll_{col}")
            )
    exprs.append(
        pl.int_range(1, pl.len() + 1).over(id_col).alias("game_num")
    )
    out = df.with_columns(exprs)
    for col in TREND_COLS:
        if f"roll_{col}" in out.columns:
            out = out.with_columns(
                (
                    pl.col(col).cast(pl.Float64, strict=False).fill_null(0.0).shift(1).over(id_col)
                    - pl.col(f"roll_{col}")
                ).alias(f"trend_{col}")
            )
    out = out.with_columns((pl.col("game_num") - 1).alias("games_played"))

    if audit_fixes_enabled():
        # Fix 1: causal availability features (pre-game information only).
        out = _add_availability_features(out, id_col)

        # Fix 2: causal own-team offense context, lagged to prior team-games.
        if "team" in out.columns:
            team_train, _ = _team_context_from_table(_team_game_table(out))
            out = out.join(team_train, on=["season", "week", "team"], how="left")
        for col in TEAM_CONTEXT_COLS:
            if col not in out.columns:
                out = out.with_columns(pl.lit(0.0).alias(col))
            else:
                out = out.with_columns(pl.col(col).fill_null(0.0))
        for col in ("team_qb_changed_prior", "team_qb_starts_prior4"):
            if col not in out.columns:
                out = out.with_columns(pl.lit(0).alias(col))
            else:
                out = out.with_columns(pl.col(col).fill_null(0).cast(pl.Int32))

    return out, id_col


def inference_rolling(
    df: pl.DataFrame, id_col: str, week_by_team: dict | None = None
) -> dict[str, dict]:
    """Rolling features for the next game, including the last completed one.

    ``build_rolling`` shifts each row by one game because a row's features must
    not see its own result. The newest row therefore excludes the most recent
    game, which is exactly the game the next projection should learn from.

    ``week_by_team`` maps a team to the week of its upcoming game; it is used to
    compute the causal availability features for that game. When omitted the
    next week is assumed to be the player's last appearance week plus one.
    """
    week_by_team = week_by_team or {}
    infer_stats = (
        df.sort(["season", "week"])
        .group_by(id_col)
        .agg(
            [
                pl.col(c)
                .cast(pl.Float64, strict=False)
                .fill_null(0.0)
                .tail(WINDOW)
                .mean()
                .alias(f"roll_{c}")
                for c in ROLL_COLS
                if c in df.columns
            ]
            + [
                pl.col(c)
                .cast(pl.Float64, strict=False)
                .fill_null(0.0)
                .last()
                .alias(f"_last_{c}")
                for c in TREND_COLS
                if c in df.columns
            ]
        )
    )
    result = {row[id_col]: row for row in infer_stats.iter_rows(named=True)}

    if audit_fixes_enabled():
        # Fix 1: causal availability features for the upcoming game.
        for pid, feat in _availability_next(df, id_col, week_by_team).items():
            result.setdefault(pid, {}).update(feat)

        # Fix 2: causal own-team offense context for the upcoming game.
        if "team" in df.columns and df.height:
            _, next_map = _team_context_from_table(_team_game_table(df))
            latest = df.sort(["season", "week"]).group_by(id_col).agg(pl.all().last())
            for row in latest.iter_rows(named=True):
                nf = next_map.get(row.get("team"))
                if nf:
                    result.setdefault(row[id_col], {}).update(nf)

        # Keep the schema stable even when a column could not be derived.
        for row in result.values():
            for col in NEW_FEATURE_COLS:
                row.setdefault(col, 0)
    return result


def feature_cols(df: pl.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("roll_")]
    cols += [c for c in df.columns if c.startswith("trend_")]
    # Weather columns are kept in the feature table for display, but the
    # current schedules have too many null forecasts to improve the models.
    for extra in ["is_home", "rest_days", "opp_def_rating", "div_game"]:
        if extra in df.columns:
            cols.append(extra)
    if audit_fixes_enabled():
        for extra in NEW_FEATURE_COLS:
            if extra in df.columns:
                cols.append(extra)
    return cols


def _fit_quantile(X, y, quantile: float):
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        max_iter=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )
    model.fit(X, y)
    return model


def _adaptive_conformity_offset(
    data: pl.DataFrame,
    features: list[str],
    prior_seasons: list[int],
    pct: float,
) -> float:
    """Pooled CQR offset from prior seasons' out-of-fold conformity scores.

    For each prior season ``p`` a quantile model is trained on seasons ``< p``
    and scored on ``p`` (expanding-window, out-of-fold). The conformity scores
    are pooled and reduced with ``pct`` (0.82 by default) so the interval adapts
    to recent seasons instead of reusing one stale constant.
    """
    scores: list[float] = []
    cols = [c for c in features if c in data.columns]
    if not cols:
        return 0.0
    for p in prior_seasons:
        train = data.filter(pl.col("season") < p)
        test = data.filter(pl.col("season") == p)
        if train.height < 50 or test.height < 10:
            continue
        X_train = train.select(cols).to_numpy()
        y_train = train["fantasy_points"].to_numpy()
        X_test = test.select(cols).to_numpy()
        y_test = test["fantasy_points"].to_numpy()
        q10 = _fit_quantile(X_train, y_train, 0.1)
        q90 = _fit_quantile(X_train, y_train, 0.9)
        scores.extend(
            np.maximum(q10.predict(X_test) - y_test, y_test - q90.predict(X_test)).tolist()
        )
    if not scores:
        return 0.0
    return float(np.quantile(scores, pct))


def interval_offset(pooled_offset: float) -> float:
    """Signed CQR offset, floored so one bad fold cannot collapse a range.

    The offset is estimated walk-forward from prior seasons only, so it is out
    of fold for the season being calibrated. It may be negative: positions
    whose raw 80% range already over-covers (TE, occasionally WR) need a
    narrower interval, not another widening.
    """
    return max(float(pooled_offset), -2.0)


def train_group(df: pl.DataFrame, group: str, positions: list[str]):
    data = df.filter(
        pl.col("position").is_in(positions)
        & (pl.col("games_played") >= 1)
        & pl.col("roll_fantasy_points").is_not_null()
    )
    if audit_fixes_enabled():
        data = masked_new_features(data, group)
    if data.height < 50:
        print(f"{group}: only {data.height} rows; using rolling average fallback.")
        return None, {}, {}

    seasons = sorted(int(s) for s in data["season"].unique().to_list())
    if len(seasons) < 2:
        print(f"{group}: need at least two seasons; using fallback.")
        return None, {}, {}

    test_season = seasons[-1]
    train = data.filter(pl.col("season") < test_season)
    test = data.filter(pl.col("season") == test_season)
    if train.height < 50 or test.height < 10:
        print(f"{group}: split too small; using fallback.")
        return None, {}, {}

    cols = feature_cols(data)
    X_train = train.select(cols).to_numpy()
    y_train = train["fantasy_points"].to_numpy()
    X_test = test.select(cols).to_numpy()
    y_test = test["fantasy_points"].to_numpy()

    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    residuals = y_test - pred
    quantiles = {}
    q10_pred = q90_pred = None
    for label, quantile in (("q10", 0.1), ("q90", 0.9)):
        q_model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )
        q_model.fit(X_train, y_train)
        quantiles[label] = q_model
        forecast = q_model.predict(X_test)
        if label == "q10":
            q10_pred = forecast
        else:
            q90_pred = forecast
    coverage = float(np.mean((y_test >= q10_pred) & (y_test <= q90_pred)))
    # Conformal-style interval calibration. The offset is pooled from prior
    # seasons' out-of-fold conformity at the nominal 80% level and applied
    # signed: widening stops under-coverage (QB/K) while shrinking trims
    # over-wide ranges (WR/RB). The old max() with the in-sample current-season
    # quantile forced the offset positive and over-widened QB/K to 84-86%.
    conformity = np.maximum(q10_pred - y_test, y_test - q90_pred)
    if audit_fixes_enabled():
        prior_seasons = [s for s in seasons if s < test_season][-2:]
        offset = interval_offset(
            _adaptive_conformity_offset(data, cols, prior_seasons, 0.80)
        )
    else:
        offset = float(np.quantile(conformity, 0.8))
    adjusted_coverage = float(
        np.mean((y_test >= (q10_pred - offset)) & (y_test <= (q90_pred + offset)))
    )
    metrics = {
        "rows": int(len(y_test)),
        "mae": round(float(mean_absolute_error(y_test, pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
        "q10": round(float(np.quantile(residuals, 0.1)), 3),
        "q90": round(float(np.quantile(residuals, 0.9)), 3),
        "coverage_80": round(coverage, 3),
        "cqr_offset": round(offset, 3),
        "coverage_80_adj": round(adjusted_coverage, 3),
    }
    print(
        f"{group}: n={metrics['rows']} MAE={metrics['mae']} RMSE={metrics['rmse']} "
        f"80% coverage={metrics['coverage_80']} → {metrics['coverage_80_adj']} "
        f"(+{metrics['cqr_offset']} pts)"
    )
    return model, metrics, quantiles


def _usable_features(frame: pl.DataFrame, features: list[str]) -> list[str]:
    """Drop missing, all-null or constant features; HGB cannot use them."""
    keep = []
    for name in features:
        if name not in frame.columns:
            continue
        values = frame[name].to_numpy().astype(float)
        if float(np.nanstd(values)) == 0.0:
            continue
        keep.append(name)
    return keep


def oof_base_frame(
    rolling: pl.DataFrame, features: list[str], seasons: list[int]
) -> pl.DataFrame:
    """Expanding-window out-of-fold base predictions for momentum training."""
    rows = []
    for group, positions in POSITION_GROUPS.items():
        group_df = rolling.filter(pl.col("position").is_in(positions))
        if group_df.height < 100:
            continue
        for season in seasons:
            train = group_df.filter(pl.col("season") < season)
            test = group_df.filter(pl.col("season") == season)
            if train.height < 100 or test.height < 10:
                continue
            cols = _usable_features(train, features)
            if not cols:
                continue
            model = HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=42,
            )
            model.fit(
                train.select(cols).to_numpy().astype(float),
                train["fantasy_points"].to_numpy(),
            )
            pred = model.predict(test.select(cols).to_numpy().astype(float))
            rows.append(
                test.select(
                    [
                        "player_id",
                        "season",
                        "week",
                        "position",
                        "pos_group",
                        "fantasy_points",
                    ]
                ).with_columns(pl.Series("base_pred", pred))
            )
    return pl.concat(rows) if rows else pl.DataFrame()


def train_momentum_layer(rolling: pl.DataFrame, current_season: int) -> None:
    """Train and save the per-position residual (momentum) models.

    The base predictions are out-of-fold (train on seasons before each test
    season) because the momentum target is the base residual. The live model
    trains only on seasons before ``current_season``, matching the gate.
    """
    if os.environ.get("PLAYER_MOMENTUM", "1") == "0":
        return
    state_path = "features/player_state_features.parquet"
    if not os.path.exists(state_path):
        print("Momentum: state table missing; skipping.")
        return
    base_features = trained_feature_names()
    if not base_features:
        print("Momentum: base feature list missing; skipping.")
        return
    seasons = sorted(int(s) for s in rolling["season"].unique().to_list())
    oof_seasons = [s for s in seasons if current_season - 3 <= s <= current_season]
    oof = oof_base_frame(rolling, base_features, oof_seasons)
    if oof.height < 200:
        print(f"Momentum: only {oof.height} OOF rows; skipping.")
        return
    state = pl.read_parquet(state_path)
    joined, _ = build_momentum_features(state, oof)
    joined = joined.with_columns(
        (pl.col("fantasy_points") - pl.col("base_pred")).alias("base_resid")
    )
    train = joined.filter(pl.col("season") < current_season)
    if train.height < 200:
        print("Momentum: too few training rows; skipping.")
        return
    bundle = train_momentum_models(train)
    if not bundle["models"]:
        print("Momentum: no models trained; skipping.")
        return
    joblib.dump(bundle["models"], "models/momentum_models.joblib")
    with open("models/momentum_meta.json", "w", encoding="utf-8") as f:
        json.dump(bundle["meta"], f, indent=2)
    print(
        f"Momentum: trained {', '.join(sorted(bundle['models']))} on "
        f"{train.height} rows."
    )


def trained_feature_names() -> list[str] | None:
    """Feature order the saved models were trained with."""
    path = "models/player_features.json"
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            features = json.load(f).get("features")
        return list(features) if features else None
    except Exception:
        return None


def predict_latest(
    df: pl.DataFrame,
    models: dict,
    id_col: str,
    quantiles: dict | None = None,
    offsets: dict | None = None,
    feature_names: list[str] | None = None,
) -> list[dict]:
    season, _ = upcoming_week()
    upcoming_ctx: dict[str, dict] = {}
    try:
        schedules = pl.read_parquet("data/schedules.parquet")
        if {"season", "home_team", "away_team", "div_game"}.issubset(set(schedules.columns)):
            current = season if season is not None else schedules["season"].max()
            team_dates: dict[str, list[datetime]] = {}
            for scheduled in schedules.filter(pl.col("season") == current).iter_rows(
                named=True
            ):
                day = scheduled.get("gameday")
                if not day:
                    continue
                try:
                    game_day = datetime.fromisoformat(str(day)[:10])
                except ValueError:
                    continue
                for team in (scheduled["home_team"], scheduled["away_team"]):
                    team_dates.setdefault(team, []).append(game_day)
            for team in team_dates:
                team_dates[team] = sorted(set(team_dates[team]))

            unplayed = schedules.filter(
                (pl.col("season") == current)
                & (pl.col("home_score").is_null() | pl.col("away_score").is_null())
            ).sort(["week", "gameday"] if "gameday" in schedules.columns else ["week"])
            now = datetime.now(timezone.utc)
            for game in unplayed.iter_rows(named=True):
                day = game.get("gameday")
                try:
                    game_day = datetime.fromisoformat(str(day)[:10]) if day else None
                except ValueError:
                    game_day = None
                # A game can be unscored for hours after it ends (or, mid-slate,
                # days later because the score feed lags). Without this guard
                # every team's "next game" was a completed week-12 game, so
                # week-13 projections priced the wrong opponent and venue.
                kickoff = _kickoff_utc(day, game.get("gametime"))
                if kickoff is not None and kickoff <= now:
                    continue
                for team, opponent, is_home in (
                    (game["home_team"], game["away_team"], 1),
                    (game["away_team"], game["home_team"], 0),
                ):
                    # Keep the next game only; later weeks should not overwrite it.
                    if team in upcoming_ctx:
                        continue
                    rest = 7
                    if game_day is not None:
                        prior = [
                            prior_day
                            for prior_day in team_dates.get(team, [])
                            if prior_day < game_day
                        ]
                        if prior:
                            rest = max(0, min(21, (game_day - prior[-1]).days))
                    upcoming_ctx[team] = {
                        "opponent": opponent,
                        "is_home": is_home,
                        "rest_days": rest,
                        "div_game": int(game.get("div_game") or 0),
                        "week": int(game.get("week") or 0),
                        "gameday": str(day) if day else None,
                    }
    except Exception as exc:
        # Missing/broken schedules used to leave an empty context, which
        # silently priced every player with a neutral opponent and venue.
        print(f"Upcoming game context unavailable: {exc}")
        raise

    # Opponent-position rating entering the *next* game. Training stores
    # opp_def_rating as the mean over the prior four games entering each game
    # (shift applied), so using `.last()` here re-used the rating entering the
    # opponent's most recent game — one week stale. Recompute the same rolling
    # mean including the last completed game instead.
    rating_map: dict[tuple[str, str], float] = {}
    if {"opponent_team", "pos_group", "fantasy_points"}.issubset(set(df.columns)):
        allowed = (
            df.filter(pl.col("fantasy_points").is_not_null())
            .group_by(["season", "week", "opponent_team", "pos_group"])
            .agg(pl.col("fantasy_points").mean().alias("pts_allowed"))
            .sort(["opponent_team", "pos_group", "season", "week"])
        )
        allowed = allowed.with_columns(
            pl.col("pts_allowed")
            .rolling_mean(window_size=4, min_samples=1)
            .over(["opponent_team", "pos_group"])
            .alias("next_rating")
        )
        means = allowed.group_by("pos_group").agg(
            pl.col("pts_allowed").mean().alias("_mean")
        )
        allowed = (
            allowed.join(means, on="pos_group", how="left")
            .with_columns(pl.col("next_rating").fill_null(pl.col("_mean")))
        )
        latest_rating = (
            allowed.sort(["season", "week"])
            .group_by(["opponent_team", "pos_group"])
            .agg(pl.col("next_rating").last())
        )
        rating_map = {
            (row["opponent_team"], row["pos_group"]): float(row["next_rating"])
            for row in latest_rating.iter_rows(named=True)
            if row["next_rating"] is not None
        }
        pos_mean = {
            row["pos_group"]: float(row["_mean"])
            for row in means.iter_rows(named=True)
            if row["_mean"] is not None
        }
    else:
        pos_mean = {}

    intervals = {}
    path = "models/player_intervals.json"
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                intervals = json.load(f)
        except Exception:
            intervals = {}
    # Latest row per player, limited to players who have appeared this season
    # (or are on a current roster but have not played yet).
    snapshot = roster_snapshot() or {}
    active_ids = {
        gsis_id for gsis_id, row in snapshot.items() if row.get("status") == "ACT"
    }
    latest = latest_per_player(df, id_col, season, keep_ids=active_ids)

    # Training builds each row's roll_* from the games *before* that row, so the
    # newest row's stored features still exclude the most recent completed game.
    # The next game's features must include it (a QB who threw for 300 yards in
    # his last start was being priced as if that game never happened).
    infer_map = inference_rolling(
        df,
        id_col,
        {
            team: ctx.get("week")
            for team, ctx in upcoming_ctx.items()
            if ctx.get("week") is not None
        },
    )

    momentum_bundle = None
    if os.environ.get("PLAYER_MOMENTUM", "1") != "0":
        if os.path.exists("models/momentum_models.joblib") and os.path.exists(
            "models/momentum_meta.json"
        ):
            try:
                with open("models/momentum_meta.json", encoding="utf-8") as handle:
                    momentum_bundle = {
                        "models": joblib.load("models/momentum_models.joblib"),
                        "meta": json.load(handle),
                    }
            except Exception as exc:
                print(f"Momentum models unavailable: {exc}")

    momentum_map: dict[str, float] = {}
    if (
        momentum_bundle is not None
        and season is not None
        and "pos_group" in latest.columns
    ):
        try:
            state_path = "features/player_state_features.parquet"
            if os.path.exists(state_path):
                state = pl.read_parquet(state_path)
                targets = []
                for row in latest.iter_rows(named=True):
                    player_id = row.get(id_col)
                    team = row.get("team") or ""
                    ctx = upcoming_ctx.get(team, {})
                    week = ctx.get("week")
                    if not player_id or week is None:
                        continue
                    targets.append(
                        {
                            "player_id": player_id,
                            "season": season,
                            "week": int(week),
                            "team": team,
                            "position": row.get("position"),
                        }
                    )
                if targets:
                    mom = inference_momentum_features(state, pl.DataFrame(targets))
                    if mom.height:
                        mom = mom.join(
                            latest.select(
                                [pl.col(id_col).alias("player_id"), "pos_group"]
                            ),
                            on="player_id",
                            how="left",
                        )
                        mom = apply_momentum_models(mom, momentum_bundle)
                        momentum_map = {
                            row["player_id"]: float(row["mom_delta"])
                            for row in mom.iter_rows(named=True)
                        }
        except Exception as exc:
            print(f"Momentum inference unavailable: {exc}")

    recent_cols = [
        "fantasy_points",
        "targets",
        "receptions",
        "yards",
        "touchdowns",
        "passing_yards",
        "passing_tds",
        "passing_interceptions",
        "completions",
        "attempts",
        "rushing_yards",
        "rushing_tds",
        "fg_made",
        "fg_att",
        "pat_made",
    ]
    recent = (
        df.sort(["season", "week"])
        .group_by(id_col)
        .agg(
            [
                pl.col(col).tail(6).alias(f"recent_{col}")
                for col in recent_cols
                if col in df.columns
            ]
        )
    )
    recent_map = {row[id_col]: row for row in recent.iter_rows(named=True)}

    records = []
    feature_vectors: dict[str, dict] = {}
    for row in latest.iter_rows(named=True):
        stats = row
        roster_row = snapshot.get(stats.get(id_col)) or {}
        # The roster is authoritative for the upcoming game: a player who has
        # not appeared this season (so his last stats row is from a prior
        # season, possibly another team) must be placed on his current team.
        team = roster_row.get("team") or stats.get("team") or ""
        pos = roster_row.get("position") or stats.get("position") or ""
        group = next((g for g, ps in POSITION_GROUPS.items() if pos in ps), None)
        if group is None:
            continue

        model = models.get(group)
        ctx = upcoming_ctx.get(team, {})
        infer = infer_map.get(stats.get(id_col)) or {}
        values = None
        momentum_delta = 0.0
        base_prediction = None
        if model is not None:
            cols = list(feature_names) if feature_names else feature_cols(df)
            values = []
            for c in cols:
                if c == "is_home":
                    values.append(float(ctx.get("is_home", 0.5)))
                elif c == "rest_days":
                    values.append(float(ctx.get("rest_days", 7.0)))
                elif c == "opp_def_rating":
                    group_key = stats.get("pos_group")
                    rating = rating_map.get((ctx.get("opponent"), group_key))
                    if rating is None:
                        # 0.0 would mean "opponent allows no points"; fall back
                        # to the position-group average instead.
                        rating = pos_mean.get(group_key, 0.0)
                    values.append(float(rating))
                elif c == "div_game":
                    values.append(float(ctx.get("div_game", 0.0)))
                elif c.startswith("roll_"):
                    values.append(float(infer.get(c) or 0.0))
                elif c.startswith("trend_"):
                    base = c[len("trend_"):]
                    values.append(
                        float(
                            (infer.get(f"_last_{base}") or 0.0)
                            - (infer.get(f"roll_{base}") or 0.0)
                        )
                    )
                elif c in NEW_FEATURE_COLS:
                    # Availability / team-context features are computed for the
                    # upcoming game in the inference map; never read the stale
                    # pre-game value stored on the player's last stats row.
                    if c in POSITION_FEATURE_MASK.get(group, set()):
                        values.append(float(infer.get(c) or 0.0))
                    else:
                        values.append(0.0)
                else:
                    values.append(float(stats.get(c) or 0.0))
            base_prediction = float(model.predict([values])[0])
            momentum_delta = float(momentum_map.get(str(stats.get(id_col)), 0.0))
            fantasy = max(0.0, base_prediction + momentum_delta)
            feature_vectors[str(stats.get(id_col))] = {
                c: float(v) for c, v in zip(cols, values)
            }
        else:
            fantasy = float(infer.get("roll_fantasy_points") or 0.0)
            base_prediction = fantasy

        interval = intervals.get(group, {})
        residual_floor = max(0.0, fantasy + float(interval.get("q10", 0.0)))
        residual_ceiling = max(0.0, fantasy + float(interval.get("q90", 0.0)))
        floor = residual_floor
        ceiling = residual_ceiling
        if values is not None and quantiles and group in quantiles:
            try:
                q10 = float(quantiles[group]["q10"].predict([values])[0])
                q90 = float(quantiles[group]["q90"].predict([values])[0])
                pad = float((offsets or {}).get(group, 0.0))
                q10 -= pad
                q90 += pad
                # Envelope: conditional models can regress too far toward the
                # position mean for elite players, so keep at least the
                # unconditional residual bound.
                floor = max(0.0, max(q10, residual_floor))
                ceiling = max(0.0, max(q90, residual_ceiling))
                floor = min(floor, fantasy)
                ceiling = max(ceiling, fantasy)
            except Exception:
                pass

        # Quantile crossing can still happen when the point model has no
        # usable feature vector or the conditional models disagree. The
        # displayed floor/ceiling must bracket the point projection.
        floor = min(floor, fantasy)
        ceiling = max(ceiling, fantasy)

        recent_row = recent_map.get(stats.get(id_col)) or {}
        recent_stats = {}
        for col in recent_cols:
            values = recent_row.get(f"recent_{col}") or []
            recent_stats[col] = [
                round(float(value), 1) if value is not None else 0.0 for value in values
            ]

        records.append(
            {
                "player_id": stats.get(id_col),
                "name": stats.get("player_name") or stats.get("player_display_name") or stats.get(id_col),
                "team": team,
                "position": pos,
                "season": season,
                "week": ctx.get("week"),
                "opponent": ctx.get("opponent"),
                "projected_targets": round(float(infer.get("roll_targets") or 0.0), 1),
                "projected_receptions": round(float(infer.get("roll_receptions") or 0.0), 1),
                "projected_yards": round(float(infer.get("roll_yards") or 0.0), 1),
                "projected_tds": round(float(infer.get("roll_touchdowns") or 0.0), 2),
                "projected_fantasy_points": round(fantasy, 1),
                "base_prediction": round(base_prediction, 1)
                if base_prediction is not None
                else None,
                "momentum_delta": round(momentum_delta, 2),
                "floor_fantasy_points": round(floor, 1),
                "ceiling_fantasy_points": round(ceiling, 1),
                "projected_pass_yards": round(float(infer.get("roll_passing_yards") or 0.0), 1)
                if pos == "QB"
                else None,
                "projected_pass_tds": round(float(infer.get("roll_passing_tds") or 0.0), 2)
                if pos == "QB"
                else None,
                "projected_interceptions": round(
                    float(infer.get("roll_passing_interceptions") or 0.0), 2
                )
                if pos == "QB"
                else None,
                "projected_rush_yards": round(float(infer.get("roll_rushing_yards") or 0.0), 1)
                if pos == "QB"
                else None,
                "projected_rush_tds": round(float(infer.get("roll_rushing_tds") or 0.0), 2)
                if pos == "QB"
                else None,
                "projected_fg": round(float(infer.get("roll_fg_made") or 0.0), 1)
                if pos == "K"
                else None,
                "projected_fg_att": round(float(infer.get("roll_fg_att") or 0.0), 1)
                if pos == "K"
                else None,
                "projected_xp": round(float(infer.get("roll_pat_made") or 0.0), 1)
                if pos == "K"
                else None,
                "recent_fantasy_points": recent_stats.get("fantasy_points", []),
                "recent_stats": recent_stats,
            }
        )

    records.sort(
        key=lambda r: (-r["projected_fantasy_points"], str(r.get("player_id")))
    )
    os.makedirs("models", exist_ok=True)
    with open("models/player_feature_vectors.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "features": feature_cols(df),
                "players": feature_vectors,
            },
            f,
            indent=2,
        )
    return records


def apply_injury_adjustments(records: list[dict]) -> list[dict]:
    path = "data/injuries_latest.parquet"
    if not os.path.exists(path):
        return records
    try:
        inj = pl.read_parquet(path)
        required = {"season", "week"}
        if not required.issubset(set(inj.columns)):
            return records
        season, _ = upcoming_week()
        if season is None:
            season = inj["season"].max()
        inj = inj.filter(pl.col("season") == season)
        id_col = next(
            (c for c in ["gsis_id", "player_id", "full_name", "player_name"] if c in inj.columns),
            None,
        )
        if id_col is None:
            return records

        from add_match_context import derive_status

        # Key by (week, player). The report for the week a player is actually
        # projected for is the only valid one: on Monday of week 12 the board
        # already points most teams at week 13, and applying the week-12 report
        # there both dropped players already ruled out last week and discounted
        # others who are healthy for the upcoming game.
        status_map = {}
        for row in inj.iter_rows(named=True):
            pid = row.get(id_col)
            week = row.get("week")
            if pid is None or week is None:
                continue
            status = derive_status(row.get("report_status"), row.get("practice_status"))
            if status:
                status_map[(int(week), pid)] = status

        multipliers = {
            "out": 0.0,
            "doubtful": 0.25,
            "questionable": 0.75,
            "probable": 1.0,
        }
        stat_keys = [
            "projected_targets",
            "projected_receptions",
            "projected_yards",
            "projected_tds",
            "projected_fantasy_points",
            "projected_pass_yards",
            "projected_pass_tds",
            "projected_rush_yards",
            "projected_rush_tds",
            "projected_interceptions",
            "floor_fantasy_points",
            "ceiling_fantasy_points",
        ]
        for record in records:
            week = record.get("week")
            if week is None:
                continue
            # No report yet for this game week: leave the projection intact
            # rather than reusing an older week's injury status.
            status = status_map.get((int(week), record.get("player_id")))
            if not status:
                continue
            mult = multipliers.get(status, 1.0)
            record["injury_status"] = status
            for key in stat_keys:
                if record.get(key) is not None:
                    record[key] = round(record[key] * mult, 2)
        records.sort(
            key=lambda r: (-r.get("projected_fantasy_points", 0), str(r.get("player_id")))
        )
    except Exception as exc:  # pragma: no cover
        print(f"Injury adjustment skipped: {exc}")
    return records


def clamp_ranges(records: list[dict]) -> list[dict]:
    """Keep the displayed 80% range bracketing the point projection."""
    for record in records:
        proj = record.get("projected_fantasy_points")
        if proj is None:
            continue
        floor = record.get("floor_fantasy_points")
        ceiling = record.get("ceiling_fantasy_points")
        if floor is not None:
            record["floor_fantasy_points"] = round(min(float(floor), float(proj)), 1)
        if ceiling is not None:
            record["ceiling_fantasy_points"] = round(max(float(ceiling), float(proj)), 1)
    return records


def apply_depth_chart_adjustments(records: list[dict]) -> list[dict]:
    path = "data/depth_charts_latest.parquet"
    if not os.path.exists(path):
        return records
    try:
        dc = pl.read_parquet(path)
        if "gsis_id" not in dc.columns or "pos_rank" not in dc.columns or "dt" not in dc.columns:
            return records

        latest = dc.filter(pl.col("dt") == dc["dt"].max())
        # Depth charts list a player at several slots (returner, guard/tackle,
        # etc.). Iterating rows and letting the last one win made the multiplier
        # depend on parquet row order; a WR5 who also returns punts could inherit
        # his special-teams rank 1 and keep full volume. Restrict to the base
        # offensive formation and take his best offensive rank.
        if "pos_grp" in latest.columns:
            offense = latest.filter(pl.col("pos_grp") == "3WR 1TE")
            if offense.height:
                latest = offense
        rank_map: dict[str, int] = {}
        for row in latest.iter_rows(named=True):
            pid = row.get("gsis_id")
            rank = row.get("pos_rank")
            if pid is None or rank is None:
                continue
            rank_map[pid] = min(rank_map.get(pid, int(rank)), int(rank))

        multipliers = {1: 1.0, 2: 0.7, 3: 0.4}
        stat_keys = [
            "projected_targets",
            "projected_receptions",
            "projected_yards",
            "projected_tds",
            "projected_fantasy_points",
            "projected_pass_yards",
            "projected_pass_tds",
            "projected_rush_yards",
            "projected_rush_tds",
            "projected_interceptions",
            "floor_fantasy_points",
            "ceiling_fantasy_points",
        ]
        for record in records:
            rank = rank_map.get(record.get("player_id"))
            if rank is None:
                continue
            mult = multipliers.get(rank, 0.2)
            record["depth_rank"] = rank
            for key in stat_keys:
                if record.get(key) is not None:
                    record[key] = round(record[key] * mult, 2)
        records.sort(
            key=lambda r: (-r.get("projected_fantasy_points", 0), str(r.get("player_id")))
        )
    except Exception as exc:  # pragma: no cover
        print(f"Depth-chart adjustment skipped: {exc}")
    return records


def roster_snapshot() -> dict[str, dict] | None:
    """Latest roster row per player for the season/week being predicted.

    Returns ``None`` when no usable snapshot exists, so callers can fall back
    to the unfiltered behaviour instead of emptying the board.
    """
    # Prefer the freshest weekly snapshot; the history file is the fallback
    # for repos where only one file exists (it is also updated, but later).
    path = None
    for candidate in [
        "data/rosters_weekly_latest.parquet",
        "data/rosters_weekly_history.parquet",
    ]:
        if os.path.exists(candidate):
            path = candidate
            break
    if path is None:
        return None
    try:
        rosters = pl.read_parquet(path)
        required = {"season", "week", "gsis_id", "status"}
        if not required.issubset(set(rosters.columns)):
            return None

        # Scope to the season/week being predicted. A whole-history `.last()`
        # picked a retired player's final 2022 status ("ACT") and resurrected
        # him on the current board.
        season, week = upcoming_week()
        if season is None:
            return None
        rosters = rosters.filter(pl.col("season") == season)
        if week is not None:
            rosters = rosters.filter(pl.col("week") <= week)
        if rosters.height == 0:
            return None

        latest = rosters.sort(["season", "week"]).group_by("gsis_id").agg(
            pl.all().last()
        )
        return {row["gsis_id"]: row for row in latest.iter_rows(named=True)}
    except Exception as exc:
        print(f"Roster snapshot unavailable ({path}): {exc}")
        return None


def apply_roster_status(records: list[dict]) -> list[dict]:
    snapshot = roster_snapshot()
    if snapshot is None:
        return records
    available = {"ACT"}
    kept = []
    for record in records:
        row = snapshot.get(record.get("player_id")) or {}
        state = row.get("status")
        record["roster_status"] = state
        # No current-season row means no current roster spot.
        if state not in available:
            continue
        kept.append(record)
    return kept


def predict_only() -> None:
    """Refresh player projections from fixed models and the latest context."""
    df = load_player_features()
    if df.height == 0:
        print("No player features found; skipping player predictions.")
        return
    if not os.path.exists("models/player_models.joblib"):
        print("No trained player models found; skipping predictions.")
        return

    df = enrich_context(df)
    df = add_position_group(df)
    df = enrich_defense_rating(df)
    rolling, id_col = build_rolling(df)
    models = joblib.load("models/player_models.joblib")
    feature_names = trained_feature_names()
    if feature_names:
        missing = [c for c in feature_names if c not in rolling.columns]
        if missing:
            # A partial nflverse download (e.g. one stats release arrives
            # truncated) silently produced a narrower feature table. Refuse to
            # publish projections built from the wrong inputs.
            raise SystemExit(
                f"player feature table is missing {len(missing)} trained columns "
                f"({missing[:6]}); refusing to publish degraded projections. "
                "Check scripts/download_data.py output."
            )
    quantiles = {}
    if os.path.exists("models/player_quantiles.joblib"):
        try:
            quantiles = joblib.load("models/player_quantiles.joblib")
        except Exception:
            quantiles = {}

    offsets = {}
    if os.path.exists("models/player_offsets.json"):
        try:
            with open("models/player_offsets.json", encoding="utf-8") as f:
                offsets = json.load(f)
        except Exception:
            offsets = {}

    records = predict_latest(
        rolling, models, id_col, quantiles, offsets, feature_names
    )
    records = apply_depth_chart_adjustments(records)
    records = apply_injury_adjustments(records)
    records = apply_roster_status(records)
    records = clamp_ranges(records)
    records = [r for r in records if r["projected_fantasy_points"] > 0][:250]

    os.makedirs("predictions", exist_ok=True)
    with open("predictions/players_week.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"Wrote {len(records)} player projections with fixed models (no retraining).")


def main() -> None:
    df = load_player_features()
    if df.height == 0:
        print("No player features found; skipping player models.")
        return

    df = enrich_context(df)
    df = add_position_group(df)
    df = enrich_defense_rating(df)
    rolling, id_col = build_rolling(df)
    models = {}
    metrics = {}
    quantiles = {}

    for group, positions in POSITION_GROUPS.items():
        model, group_metrics, group_quantiles = train_group(rolling, group, positions)
        models[group] = model
        metrics[group] = group_metrics
        quantiles[group] = group_quantiles

    os.makedirs("models", exist_ok=True)
    joblib.dump(models, "models/player_models.joblib")
    joblib.dump(quantiles, "models/player_quantiles.joblib")
    feature_names = feature_cols(rolling)
    with open("models/player_features.json", "w", encoding="utf-8") as f:
        json.dump({"features": feature_names}, f, indent=2)

    season, _ = upcoming_week()
    if season is not None:
        train_momentum_layer(rolling, season)

    os.makedirs("reports", exist_ok=True)
    with open("reports/player_backtest.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    intervals = {
        group: {"q10": m.get("q10", 0.0), "q90": m.get("q90", 0.0)}
        for group, m in metrics.items()
        if m
    }
    with open("models/player_intervals.json", "w", encoding="utf-8") as f:
        json.dump(intervals, f, indent=2)

    offsets = {
        group: m.get("cqr_offset", 0.0) for group, m in metrics.items() if m
    }
    with open("models/player_offsets.json", "w", encoding="utf-8") as f:
        json.dump(offsets, f, indent=2)

    records = predict_latest(
        rolling, models, id_col, quantiles, offsets, feature_names
    )
    records = apply_depth_chart_adjustments(records)
    records = apply_injury_adjustments(records)
    records = apply_roster_status(records)
    records = clamp_ranges(records)
    records = [r for r in records if r["projected_fantasy_points"] > 0][:250]

    os.makedirs("predictions", exist_ok=True)
    with open("predictions/players_week.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    print(f"Wrote models/player_models.joblib and {len(records)} player projections.")


if __name__ == "__main__":
    try:
        if "--predict-only" in sys.argv:
            predict_only()
        else:
            main()
    except Exception as exc:  # pragma: no cover
        print(f"Player model error: {exc}")
        raise
    sys.exit(0)