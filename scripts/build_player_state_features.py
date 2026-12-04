#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build per-player-week state features for the player-state model.

This is the data layer for a two-stage (opportunity + efficiency) player model.
It joins the free nflverse/ffverse feeds downloaded by ``download_data.py`` onto
the existing player-week table and derives:

* role (snaps, participation, shares, routes)
* efficiency (EPA, CPOE, aDOT, separation, pressure, drops)
* opportunity (expected fantasy points and the actual-minus-expected gap)
* health (injury/practice status, roster status, ramp)
* team environment (pass rate, EPA, points)
* priors (age, draft capital, contract, career scoring)
* teammate vacancy (trailing shares of Out/Doubtful teammates)
* momentum (shifted rolling means/trends, CUSUM, change-point flags)

Every ``state_roll_*`` / ``state_trend_*`` / ``cusum_*`` / ``change_point_*``
column is computed from weeks strictly before the row's week, so the table can
be joined to a training row without leakage. The raw contemporaneous state
columns describe the row's own game and must not be used as pre-game features.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FEATURES = ROOT / "features"

FANTASY_POSITIONS = ["QB", "RB", "FB", "HB", "WR", "TE", "K"]

# Contemporaneous state columns that get shifted momentum versions.
STATE_COLUMNS = [
    "snap_share",
    "pass_play_participation",
    "target_share",
    "carry_share",
    "red_zone_share",
    "first_read_share",
    "route_participation",
    "epa_per_play",
    "cpoe",
    "yards_per_route",
    "adot",
    "yac_per_rec",
    "separation",
    "pressure_rate",
    "time_to_throw",
    "drop_rate",
    "broken_tackles",
    "expected_fantasy_points",
    "fantasy_points_over_expected",
    "team_pass_attempts",
    "team_rush_attempts",
    "team_pass_rate",
    "team_epa_per_play",
    "team_points",
    "vacated_target_share",
    "vacated_carry_share",
]

MOMENTUM_COLUMNS = ["target_share", "epa_per_play", "fantasy_points_over_expected"]

REQUIRED_OUTPUT = [
    "player_id",
    "season",
    "week",
    "team",
    "position",
    "snap_share",
    "pass_play_participation",
    "target_share",
    "carry_share",
    "red_zone_share",
    "first_read_share",
    "route_participation",
    "epa_per_play",
    "cpoe",
    "yards_per_route",
    "adot",
    "yac_per_rec",
    "separation",
    "pressure_rate",
    "time_to_throw",
    "drop_rate",
    "broken_tackles",
    "expected_fantasy_points",
    "fantasy_points_over_expected",
    "team_pass_attempts",
    "team_rush_attempts",
    "injury_status",
    "practice_status",
    "roster_status",
    "age",
    "draft_round",
    "draft_overall",
    "contract_apy",
    "contract_guaranteed",
    "career_fantasy_points_pg",
    "vacated_target_share",
    "vacated_carry_share",
    "state_ready",
]


def read(name: str) -> pl.DataFrame | None:
    """Read ``data/<name>_latest.parquet`` if present."""
    path = DATA / f"{name}_latest.parquet"
    if not path.exists():
        print(f"WARN: missing {path}; skipping")
        return None
    try:
        return pl.read_parquet(path)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"WARN: could not read {path}: {exc}")
        return None


def id_bridge() -> pl.DataFrame:
    """Map pfr_id -> gsis_id using the player metadata table."""
    players = read("players")
    if players is None or "pfr_id" not in players.columns:
        return pl.DataFrame(schema={"pfr_id": pl.Utf8, "gsis_id": pl.Utf8})
    return (
        players.select(
            pl.col("pfr_id").cast(pl.Utf8),
            pl.col("gsis_id").cast(pl.Utf8),
        )
        .drop_nulls()
        .unique(subset=["pfr_id"], keep="first")
    )


def birth_dates() -> pl.DataFrame:
    players = read("players")
    if players is None or "birth_date" not in players.columns:
        return pl.DataFrame(schema={"player_id": pl.Utf8, "birth_date": pl.Utf8})
    return players.select(
        pl.col("gsis_id").cast(pl.Utf8).alias("player_id"),
        pl.col("birth_date").cast(pl.Utf8),
    ).drop_nulls().unique(subset=["player_id"], keep="first")


def snap_table(base: pl.DataFrame) -> pl.DataFrame:
    snaps = read("snap_counts")
    if snaps is None:
        return base.select("game_id", "player_id", "season", "week").with_columns(
            pl.lit(None, dtype=pl.Float64).alias("snap_share")
        )
    bridge = id_bridge()
    snaps = (
        snaps.select(
            pl.col("game_id").cast(pl.Utf8),
            pl.col("season").cast(pl.Int64),
            pl.col("week").cast(pl.Int64),
            pl.col("pfr_player_id").cast(pl.Utf8),
            pl.col("offense_pct").cast(pl.Float64),
        )
        .join(bridge, left_on="pfr_player_id", right_on="pfr_id", how="left")
        .select(
            pl.col("game_id"),
            pl.col("season"),
            pl.col("week"),
            pl.col("gsis_id").cast(pl.Utf8).alias("player_id"),
            pl.col("offense_pct").alias("snap_share"),
        )
        .drop_nulls("player_id")
        .unique(subset=["game_id", "player_id"], keep="last")
    )
    return snaps


def nextgen_table() -> pl.DataFrame:
    frames = []
    passing = read("nextgen_passing")
    if passing is not None:
        frames.append(
            passing.select(
                pl.col("season").cast(pl.Int64),
                pl.col("week").cast(pl.Int64),
                pl.col("player_gsis_id").cast(pl.Utf8).alias("player_id"),
                pl.col("completion_percentage_above_expectation")
                .cast(pl.Float64)
                .alias("cpoe"),
                pl.col("avg_time_to_throw").cast(pl.Float64).alias("time_to_throw"),
                pl.col("avg_intended_air_yards").cast(pl.Float64).alias("adot"),
            )
        )
    receiving = read("nextgen_receiving")
    if receiving is not None:
        frames.append(
            receiving.select(
                pl.col("season").cast(pl.Int64),
                pl.col("week").cast(pl.Int64),
                pl.col("player_gsis_id").cast(pl.Utf8).alias("player_id"),
                pl.col("avg_separation").cast(pl.Float64).alias("separation"),
                pl.col("avg_intended_air_yards").cast(pl.Float64).alias("adot_rec"),
                pl.col("avg_yac").cast(pl.Float64).alias("yac_per_rec"),
                pl.col("avg_cushion").cast(pl.Float64).alias("cushion"),
            )
        )
    rushing = read("nextgen_rushing")
    if rushing is not None:
        frames.append(
            rushing.select(
                pl.col("season").cast(pl.Int64),
                pl.col("week").cast(pl.Int64),
                pl.col("player_gsis_id").cast(pl.Utf8).alias("player_id"),
                pl.col("rush_yards_over_expected_per_att")
                .cast(pl.Float64)
                .alias("ryoe_per_att"),
            )
        )
    if not frames:
        return pl.DataFrame(schema={"player_id": pl.Utf8, "season": pl.Int64, "week": pl.Int64})
    out = frames[0]
    for frame in frames[1:]:
        out = out.join(frame, on=["player_id", "season", "week"], how="full", coalesce=True)
    return out


def pfr_table() -> pl.DataFrame:
    bridge = id_bridge()
    frames = []
    passing = read("pfr_pass")
    if passing is not None:
        frames.append(
            passing.select(
                pl.col("season").cast(pl.Int64),
                pl.col("week").cast(pl.Int64),
                pl.col("pfr_player_id").cast(pl.Utf8),
                pl.col("times_pressured_pct").cast(pl.Float64).alias("pressure_rate"),
                pl.col("passing_drops").cast(pl.Float64).alias("pass_drops"),
            )
        )
    receiving = read("pfr_rec")
    if receiving is not None:
        frames.append(
            receiving.select(
                pl.col("season").cast(pl.Int64),
                pl.col("week").cast(pl.Int64),
                pl.col("pfr_player_id").cast(pl.Utf8),
                (pl.col("receiving_drop_pct").cast(pl.Float64) / 100.0).alias("drop_rate"),
                pl.col("receiving_broken_tackles")
                .cast(pl.Float64)
                .alias("rec_broken_tackles"),
            )
        )
    rushing = read("pfr_rush")
    if rushing is not None:
        frames.append(
            rushing.select(
                pl.col("season").cast(pl.Int64),
                pl.col("week").cast(pl.Int64),
                pl.col("pfr_player_id").cast(pl.Utf8),
                pl.col("rushing_broken_tackles")
                .cast(pl.Float64)
                .alias("rush_broken_tackles"),
                pl.col("rushing_yards_before_contact_avg")
                .cast(pl.Float64)
                .alias("ybc_per_att"),
            )
        )
    if not frames:
        return pl.DataFrame(schema={"player_id": pl.Utf8, "season": pl.Int64, "week": pl.Int64})
    out = frames[0]
    for frame in frames[1:]:
        out = out.join(
            frame,
            on=["season", "week", "pfr_player_id"],
            how="full",
            coalesce=True,
        )
    out = out.join(bridge, left_on="pfr_player_id", right_on="pfr_id", how="left")
    out = out.select(
        pl.col("season"),
        pl.col("week"),
        pl.col("gsis_id").cast(pl.Utf8).alias("player_id"),
        pl.exclude("season", "week", "pfr_player_id", "gsis_id"),
    ).drop_nulls("player_id")
    return out


def pbp_team_points() -> pl.DataFrame:
    pbp = read("pbp")
    if pbp is None:
        return pl.DataFrame(schema={"season": pl.Int64, "week": pl.Int64, "team": pl.Utf8, "team_points": pl.Float64})
    cols = {"season", "week", "game_id", "home_team", "away_team", "total_home_score", "total_away_score"}
    if not cols.issubset(set(pbp.columns)):
        return pl.DataFrame(schema={"season": pl.Int64, "week": pl.Int64, "team": pl.Utf8, "team_points": pl.Float64})
    g = (
        pbp.group_by(["season", "week", "game_id", "home_team", "away_team"])
        .agg(
            pl.col("total_home_score").max().alias("home_score"),
            pl.col("total_away_score").max().alias("away_score"),
        )
    )
    home = g.select(
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
        pl.col("home_team").alias("team"),
        pl.col("home_score").cast(pl.Float64).alias("team_points"),
    )
    away = g.select(
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
        pl.col("away_team").alias("team"),
        pl.col("away_score").cast(pl.Float64).alias("team_points"),
    )
    return pl.concat([home, away]).unique(subset=["season", "week", "team"], keep="last")


def team_table() -> pl.DataFrame:
    stats = read("team_stats")
    points = pbp_team_points()
    if stats is None:
        return points
    stats = stats.select(
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
        pl.col("team").cast(pl.Utf8),
        pl.col("attempts").cast(pl.Float64),
        pl.col("carries").cast(pl.Float64),
        pl.col("passing_epa").cast(pl.Float64),
        pl.col("rushing_epa").cast(pl.Float64),
    ).with_columns(
        (
            pl.col("attempts")
            / (pl.col("attempts") + pl.col("carries")).replace(0, None)
        ).alias("team_pass_rate"),
        (
            (pl.col("passing_epa").fill_null(0.0) + pl.col("rushing_epa").fill_null(0.0))
            / (pl.col("attempts") + pl.col("carries")).replace(0, None)
        ).alias("team_epa_per_play"),
    )
    stats = stats.select(
        "season", "week", "team", "team_pass_rate", "team_epa_per_play", "carries"
    ).rename({"carries": "team_carries"})
    return stats.join(points, on=["season", "week", "team"], how="full", coalesce=True)


def participation_table() -> pl.DataFrame:
    part = read("participation")
    pbp = read("pbp")
    if part is None or pbp is None:
        return pl.DataFrame(
            schema={
                "player_id": pl.Utf8,
                "season": pl.Int64,
                "week": pl.Int64,
                "pass_play_participation": pl.Float64,
            }
        )
    pbp = pbp.select(
        pl.col("game_id").cast(pl.Utf8),
        pl.col("play_id").cast(pl.Int64),
        pl.col("posteam").cast(pl.Utf8),
        pl.col("qb_dropback").cast(pl.Int8),
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
    )
    part = part.select(
        pl.col("nflverse_game_id").cast(pl.Utf8),
        pl.col("play_id").cast(pl.Int64),
        pl.col("possession_team").cast(pl.Utf8),
        pl.col("offense_players").cast(pl.Utf8),
        pl.col("was_pressure").cast(pl.Boolean),
        pl.col("time_to_throw").cast(pl.Float64),
        pl.col("route").cast(pl.Utf8),
    )
    joined = part.join(
        pbp,
        left_on=["nflverse_game_id", "play_id"],
        right_on=["game_id", "play_id"],
        how="inner",
    ).filter(pl.col("posteam") == pl.col("possession_team"))

    dropbacks = joined.filter(pl.col("qb_dropback") == 1)
    team = dropbacks.group_by(["season", "week", "posteam"]).agg(
        pl.col("play_id").n_unique().alias("team_pass_plays")
    )
    exploded = (
        dropbacks.select(
            "season",
            "week",
            "posteam",
            "play_id",
            "offense_players",
            "was_pressure",
            "time_to_throw",
            "route",
        )
        .with_columns(pl.col("offense_players").str.split(";"))
        .explode("offense_players")
        .rename({"offense_players": "player_id"})
        .filter(pl.col("player_id").str.len_chars() > 0)
    )
    per_player = exploded.group_by(["season", "week", "posteam", "player_id"]).agg(
        pl.col("play_id").n_unique().alias("pass_plays"),
        pl.col("was_pressure").mean().alias("pressure_rate"),
        pl.col("time_to_throw").mean().alias("time_to_throw"),
        pl.when(pl.col("route").is_not_null())
        .then(pl.col("play_id"))
        .otherwise(None)
        .n_unique()
        .alias("routes"),
    )
    out = per_player.join(
        team, on=["season", "week", "posteam"], how="left"
    ).with_columns(
        (pl.col("pass_plays") / pl.col("team_pass_plays").replace(0, None)).alias(
            "pass_play_participation"
        ),
        (pl.col("routes") / pl.col("team_pass_plays").replace(0, None)).alias(
            "route_participation"
        ),
    )
    return out.select(
        pl.col("player_id"),
        pl.col("season"),
        pl.col("week"),
        "pass_play_participation",
        "route_participation",
        "pressure_rate",
        "time_to_throw",
        "routes",
    )


def ftn_table() -> pl.DataFrame:
    ftn = read("ftn_charting")
    pbp = read("pbp")
    if ftn is None or pbp is None:
        return pl.DataFrame(
            schema={
                "player_id": pl.Utf8,
                "season": pl.Int64,
                "week": pl.Int64,
                "first_read_share": pl.Float64,
            }
        )
    pbp = pbp.select(
        pl.col("game_id").cast(pl.Utf8),
        pl.col("play_id").cast(pl.Int64),
        pl.col("posteam").cast(pl.Utf8),
        pl.col("pass_attempt").cast(pl.Int8),
        pl.col("receiver_player_id").cast(pl.Utf8),
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
    )
    ftn = ftn.select(
        pl.col("nflverse_game_id").cast(pl.Utf8),
        pl.col("nflverse_play_id").cast(pl.Int64),
        pl.col("read_thrown").cast(pl.Utf8),
        pl.col("is_motion").cast(pl.Boolean),
        pl.col("is_play_action").cast(pl.Boolean),
        pl.col("is_rpo").cast(pl.Boolean),
        pl.col("n_blitzers").cast(pl.Float64),
        pl.col("n_pass_rushers").cast(pl.Float64),
    )
    joined = ftn.join(
        pbp,
        left_on=["nflverse_game_id", "nflverse_play_id"],
        right_on=["game_id", "play_id"],
        how="inner",
    )
    attempts = (
        pbp.filter(pl.col("pass_attempt") == 1)
        .group_by(["season", "week", "posteam"])
        .agg(pl.col("play_id").n_unique().alias("team_pass_attempts"))
    )
    first_read = (
        joined.filter((pl.col("read_thrown") == "1") & pl.col("receiver_player_id").is_not_null())
        .group_by(["season", "week", "posteam", "receiver_player_id"])
        .agg(pl.col("nflverse_play_id").n_unique().alias("first_read_targets"))
        .rename({"receiver_player_id": "player_id"})
        .join(attempts, on=["season", "week", "posteam"], how="left")
        .with_columns(
            (
                pl.col("first_read_targets")
                / pl.col("team_pass_attempts").replace(0, None)
            ).alias("first_read_share")
        )
        .select("player_id", "season", "week", "first_read_share")
    )
    return first_read


def red_zone_table() -> pl.DataFrame:
    pbp = read("pbp")
    if pbp is None:
        return pl.DataFrame(
            schema={"player_id": pl.Utf8, "season": pl.Int64, "week": pl.Int64, "red_zone_share": pl.Float64}
        )
    need = {"season", "week", "posteam", "play_id", "yardline_100", "rush_attempt", "pass_attempt", "rusher_player_id", "receiver_player_id"}
    if not need.issubset(set(pbp.columns)):
        return pl.DataFrame(
            schema={"player_id": pl.Utf8, "season": pl.Int64, "week": pl.Int64, "red_zone_share": pl.Float64}
        )
    rz = pbp.filter(
        (pl.col("yardline_100") <= 20)
        & ((pl.col("rush_attempt") == 1) | (pl.col("pass_attempt") == 1))
    ).select(
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
        pl.col("posteam").cast(pl.Utf8),
        pl.col("play_id").cast(pl.Int64),
        pl.col("rusher_player_id").cast(pl.Utf8),
        pl.col("receiver_player_id").cast(pl.Utf8),
    )
    team = rz.group_by(["season", "week", "posteam"]).agg(
        pl.col("play_id").n_unique().alias("team_rz_plays")
    )
    long = pl.concat(
        [
            rz.select(
                "season",
                "week",
                "posteam",
                "play_id",
                pl.col("rusher_player_id").alias("player_id"),
            ),
            rz.select(
                "season",
                "week",
                "posteam",
                "play_id",
                pl.col("receiver_player_id").alias("player_id"),
            ),
        ]
    ).filter(pl.col("player_id").is_not_null())
    per = long.group_by(["season", "week", "posteam", "player_id"]).agg(
        pl.col("play_id").n_unique().alias("rz_plays")
    )
    return (
        per.join(team, on=["season", "week", "posteam"], how="left")
        .with_columns(
            (pl.col("rz_plays") / pl.col("team_rz_plays").replace(0, None)).alias(
                "red_zone_share"
            )
        )
        .select("player_id", "season", "week", "red_zone_share")
    )


def opportunity_table() -> pl.DataFrame:
    opp = read("ff_opportunity")
    if opp is None:
        return pl.DataFrame(
            schema={
                "player_id": pl.Utf8,
                "season": pl.Int64,
                "week": pl.Int64,
                "expected_fantasy_points": pl.Float64,
            }
        )
    return opp.select(
        pl.col("player_id").cast(pl.Utf8),
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
        pl.col("total_fantasy_points_exp").cast(pl.Float64).alias("expected_fantasy_points"),
        pl.col("total_fantasy_points_diff").cast(pl.Float64).alias("fantasy_points_over_expected"),
        pl.col("pass_attempt_team").cast(pl.Float64).alias("team_pass_attempts"),
        pl.col("rush_attempt_team").cast(pl.Float64).alias("team_rush_attempts"),
        pl.col("rec_attempt_team").cast(pl.Float64).alias("team_targets"),
        pl.col("rec_attempt").cast(pl.Float64).alias("player_targets"),
        pl.col("rush_attempt").cast(pl.Float64).alias("player_carries"),
    ).unique(subset=["player_id", "season", "week"], keep="last")


def contracts_table() -> pl.DataFrame:
    contracts = read("contracts")
    if contracts is None:
        return pl.DataFrame(schema={"player_id": pl.Utf8, "contract_apy": pl.Float64})
    df = contracts
    if "is_active" in df.columns:
        df = df.filter(pl.col("is_active") == True)  # noqa: E712
    if "year_signed" in df.columns:
        df = df.sort("year_signed", descending=True)
    return df.select(
        pl.col("gsis_id").cast(pl.Utf8).alias("player_id"),
        pl.col("apy").cast(pl.Float64).alias("contract_apy"),
        pl.col("guaranteed").cast(pl.Float64).alias("contract_guaranteed"),
        pl.col("years").cast(pl.Float64).alias("contract_years"),
    ).drop_nulls("player_id").unique(subset=["player_id"], keep="first")


def draft_table() -> pl.DataFrame:
    draft = read("draft_picks")
    if draft is None:
        return pl.DataFrame(schema={"player_id": pl.Utf8, "draft_round": pl.Float64})
    return draft.select(
        pl.col("gsis_id").cast(pl.Utf8).alias("player_id"),
        pl.col("round").cast(pl.Float64).alias("draft_round"),
        pl.col("pick").cast(pl.Float64).alias("draft_overall"),
    ).drop_nulls("player_id").unique(subset=["player_id"], keep="first")


def combine_table() -> pl.DataFrame:
    combine = read("combine")
    if combine is None:
        return pl.DataFrame(schema={"player_id": pl.Utf8, "forty": pl.Float64})
    bridge = id_bridge()
    return (
        combine.select(
            pl.col("pfr_id").cast(pl.Utf8),
            pl.col("forty").cast(pl.Float64),
            pl.col("vertical").cast(pl.Float64),
            pl.col("broad_jump").cast(pl.Float64),
            pl.col("cone").cast(pl.Float64),
            pl.col("shuttle").cast(pl.Float64),
        )
        .join(bridge, left_on="pfr_id", right_on="pfr_id", how="left")
        .select(
            pl.col("gsis_id").cast(pl.Utf8).alias("player_id"),
            pl.exclude("pfr_id", "gsis_id"),
        )
        .drop_nulls("player_id")
        .unique(subset=["player_id"], keep="first")
    )


def injury_table() -> pl.DataFrame:
    injuries = read("injuries")
    if injuries is None:
        return pl.DataFrame(
            schema={
                "player_id": pl.Utf8,
                "season": pl.Int64,
                "week": pl.Int64,
                "injury_status": pl.Utf8,
            }
        )
    df = injuries
    if "date_modified" in df.columns:
        df = df.sort("date_modified", descending=True)
    return df.select(
        pl.col("gsis_id").cast(pl.Utf8).alias("player_id"),
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
        pl.col("report_status").cast(pl.Utf8).alias("injury_status"),
        pl.col("practice_status").cast(pl.Utf8).alias("practice_status"),
    ).drop_nulls("player_id").unique(
        subset=["player_id", "season", "week"], keep="first"
    )


def roster_table() -> pl.DataFrame:
    rosters = read("rosters_weekly")
    if rosters is None:
        return pl.DataFrame(
            schema={
                "player_id": pl.Utf8,
                "season": pl.Int64,
                "week": pl.Int64,
                "roster_status": pl.Utf8,
            }
        )
    return rosters.select(
        pl.col("gsis_id").cast(pl.Utf8).alias("player_id"),
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
        pl.col("status").cast(pl.Utf8).alias("roster_status"),
    ).drop_nulls("player_id").unique(
        subset=["player_id", "season", "week"], keep="last"
    )


def career_table(base: pl.DataFrame) -> pl.DataFrame:
    season_mean = (
        base.group_by(["player_id", "season"])
        .agg(pl.col("fantasy_points").mean().alias("season_fp"))
        .sort(["player_id", "season"])
    )
    season_mean = season_mean.with_columns(
        (
            pl.col("season_fp").shift(1).cum_sum().over("player_id")
            / pl.col("season_fp").is_not_null().shift(1).cum_sum().over("player_id")
        ).alias("career_fantasy_points_pg")
    )
    return season_mean.select("player_id", "season", "career_fantasy_points_pg")


def add_momentum(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort(["player_id", "season", "week"])
    exprs = []
    for col in STATE_COLUMNS:
        if col not in df.columns:
            continue
        series = pl.col(col).cast(pl.Float64)
        roll = series.shift(1).rolling_mean(4, min_samples=1).over("player_id")
        exprs.append(roll.alias(f"state_roll_{col}"))
        exprs.append(
            (series.shift(1).over("player_id") - roll).alias(f"state_trend_{col}")
        )
    df = df.with_columns(exprs)

    # Tabular CUSUM of standardized prior-week residuals.
    for col in MOMENTUM_COLUMNS:
        if col not in df.columns:
            continue
        series = pl.col(col).cast(pl.Float64)
        prior_mean = series.shift(1).rolling_mean(4, min_samples=1).over("player_id")
        prior_std = series.shift(1).rolling_std(4, min_samples=2).over("player_id")
        z = (
            pl.when(prior_std > 0)
            .then((series - prior_mean) / prior_std)
            .otherwise(0.0)
        ).clip(-5.0, 5.0)
        df = df.with_columns(
            z.fill_null(0.0).cum_sum().shift(1).over("player_id").alias(f"cusum_{col}")
        )

    # Change-point flag: fast (3-game) vs slow (6-game) prior mean.
    flags = []
    for col, threshold in [("target_share", 0.10), ("epa_per_play", 0.5)]:
        if col not in df.columns:
            continue
        series = pl.col(col).cast(pl.Float64)
        fast = series.shift(1).rolling_mean(3, min_samples=2).over("player_id")
        slow = series.shift(1).rolling_mean(6, min_samples=3).over("player_id")
        flags.append(((fast - slow).abs() > threshold).fill_null(False))
    if flags:
        expr = flags[0]
        for flag in flags[1:]:
            expr = expr | flag
        df = df.with_columns(expr.alias("change_point_flag"))
    else:
        df = df.with_columns(pl.lit(False).alias("change_point_flag"))

    prior_games = pl.int_range(1, pl.len() + 1).over("player_id") - 1
    df = df.with_columns((prior_games >= 1).alias("state_ready"))
    return df


def main() -> None:
    base_path = FEATURES / "player_features.parquet"
    if not base_path.exists():
        raise SystemExit(f"FATAL: missing {base_path}")
    base = pl.read_parquet(base_path)
    base = base.filter(pl.col("position").is_in(FANTASY_POSITIONS)).with_columns(
        pl.col("player_id").cast(pl.Utf8),
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
        pl.col("team").cast(pl.Utf8),
    )
    print(f"Base fantasy player-weeks: {base.height}")

    df = base.select(
        "player_id",
        "player_name",
        "player_display_name",
        "position",
        "season",
        "week",
        "game_id",
        "team",
        "opponent_team",
        "fantasy_points",
        "targets",
        "carries",
        "attempts",
        "receptions",
        "yards",
        "passing_epa",
        "rushing_epa",
        "receiving_epa",
        "target_share",
        "air_yards_share",
    )

    snaps = snap_table(base)
    df = df.join(snaps, on=["game_id", "player_id", "season", "week"], how="left")

    nextgen = nextgen_table()
    df = df.join(nextgen, on=["player_id", "season", "week"], how="left")
    if "adot_rec" in df.columns:
        df = df.with_columns(pl.coalesce(["adot", "adot_rec"]).alias("adot")).drop("adot_rec")

    pfr = pfr_table()
    if pfr.height:
        df = df.join(pfr, on=["player_id", "season", "week"], how="left")
        if "rec_broken_tackles" in df.columns or "rush_broken_tackles" in df.columns:
            df = df.with_columns(
                (
                    pl.col("rec_broken_tackles").fill_null(0.0)
                    + pl.col("rush_broken_tackles").fill_null(0.0)
                ).alias("broken_tackles")
            )
        if "pressure_rate" in df.columns:
            df = df.with_columns((pl.col("pressure_rate") / 100.0).alias("pressure_rate"))

    participation = participation_table()
    if participation.height:
        df = df.join(
            participation, on=["player_id", "season", "week"], how="left"
        )
        df = df.with_columns(
            (
                pl.col("yards")
                / pl.col("routes").replace(0, None)
            ).alias("yards_per_route")
        )
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("pass_play_participation"),
            pl.lit(None, dtype=pl.Float64).alias("route_participation"),
            pl.lit(None, dtype=pl.Float64).alias("yards_per_route"),
        )

    ftn = ftn_table()
    if ftn.height:
        df = df.join(ftn, on=["player_id", "season", "week"], how="left")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("first_read_share"))

    rz = red_zone_table()
    if rz.height:
        df = df.join(rz, on=["player_id", "season", "week"], how="left")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("red_zone_share"))

    opp = opportunity_table()
    if opp.height:
        df = df.with_columns(pl.col("target_share").cast(pl.Float64).alias("_base_target_share"))
        df = df.join(opp, on=["player_id", "season", "week"], how="left")
        df = df.with_columns(
            pl.coalesce(
                [
                    pl.col("player_targets") / pl.col("team_targets").replace(0, None),
                    pl.col("_base_target_share"),
                ]
            ).alias("target_share"),
            (pl.col("player_carries") / pl.col("team_rush_attempts").replace(0, None)).alias(
                "carry_share"
            ),
        ).drop("player_targets", "team_targets", "player_carries", "_base_target_share")
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("expected_fantasy_points"),
            pl.lit(None, dtype=pl.Float64).alias("fantasy_points_over_expected"),
            pl.lit(None, dtype=pl.Float64).alias("team_pass_attempts"),
            pl.lit(None, dtype=pl.Float64).alias("team_rush_attempts"),
            pl.col("target_share").cast(pl.Float64),
            pl.lit(None, dtype=pl.Float64).alias("carry_share"),
        )

    # EPA per play from the box score.
    df = df.with_columns(
        (
            (
                pl.col("passing_epa").fill_null(0.0)
                + pl.col("rushing_epa").fill_null(0.0)
                + pl.col("receiving_epa").fill_null(0.0)
            )
            / (pl.col("attempts").fill_null(0) + pl.col("carries").fill_null(0) + pl.col("targets").fill_null(0)).replace(0, None)
        ).alias("epa_per_play")
    )

    teams = team_table()
    if teams.height:
        df = df.join(teams, on=["season", "week", "team"], how="left")
        if "team_carries" in df.columns:
            df = df.with_columns(
                pl.coalesce(
                    [
                        pl.col("carry_share"),
                        pl.col("carries").cast(pl.Float64)
                        / pl.col("team_carries").replace(0, None),
                    ]
                ).alias("carry_share")
            )
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("team_pass_rate"),
            pl.lit(None, dtype=pl.Float64).alias("team_epa_per_play"),
            pl.lit(None, dtype=pl.Float64).alias("team_points"),
        )

    contracts = contracts_table()
    if contracts.height:
        df = df.join(contracts, on="player_id", how="left")
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("contract_apy"),
            pl.lit(None, dtype=pl.Float64).alias("contract_guaranteed"),
            pl.lit(None, dtype=pl.Float64).alias("contract_years"),
        )

    draft = draft_table()
    if draft.height:
        df = df.join(draft, on="player_id", how="left")
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("draft_round"),
            pl.lit(None, dtype=pl.Float64).alias("draft_overall"),
        )

    combine = combine_table()
    if combine.height:
        df = df.join(combine, on="player_id", how="left")

    births = birth_dates()
    if births.height:
        df = df.join(births, on="player_id", how="left").with_columns(
            (pl.col("season") - pl.col("birth_date").str.slice(0, 4).cast(pl.Int64)).alias(
                "age"
            )
        ).drop("birth_date")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Int64).alias("age"))

    career = career_table(base)
    df = df.join(career, on=["player_id", "season"], how="left")

    injuries = injury_table()
    if injuries.height:
        df = df.join(injuries, on=["player_id", "season", "week"], how="left")
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("injury_status"),
            pl.lit(None, dtype=pl.Utf8).alias("practice_status"),
        )

    rosters = roster_table()
    if rosters.height:
        df = df.join(rosters, on=["player_id", "season", "week"], how="left")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("roster_status"))

    # Trailing shares (prior games only) for teammate-vacancy accounting.
    df = df.sort(["player_id", "season", "week"]).with_columns(
        pl.col("target_share").cast(pl.Float64).shift(1).rolling_mean(4, min_samples=1).over("player_id").alias("_trail_target"),
        pl.col("carry_share").cast(pl.Float64).shift(1).rolling_mean(4, min_samples=1).over("player_id").alias("_trail_carry"),
    )
    flagged = df.filter(pl.col("injury_status").is_in(["Out", "Doubtful"]))
    vacancy = flagged.group_by(["season", "week", "team"]).agg(
        pl.col("_trail_target").sum().alias("_vac_target"),
        pl.col("_trail_carry").sum().alias("_vac_carry"),
    )
    df = df.join(vacancy, on=["season", "week", "team"], how="left")
    df = df.with_columns(
        (
            pl.col("_vac_target").fill_null(0.0)
            - pl.when(pl.col("injury_status").is_in(["Out", "Doubtful"]))
            .then(pl.col("_trail_target").fill_null(0.0))
            .otherwise(0.0)
        ).alias("vacated_target_share"),
        (
            pl.col("_vac_carry").fill_null(0.0)
            - pl.when(pl.col("injury_status").is_in(["Out", "Doubtful"]))
            .then(pl.col("_trail_carry").fill_null(0.0))
            .otherwise(0.0)
        ).alias("vacated_carry_share"),
    ).drop("_vac_target", "_vac_carry", "_trail_target", "_trail_carry")

    df = add_momentum(df)

    # Ensure every required output exists, then keep IDs + state columns.
    for col in REQUIRED_OUTPUT:
        if col not in df.columns:
            df = df.with_columns(pl.lit(None).alias(col))
    keep = ["player_id", "player_name", "player_display_name", "position", "season", "week", "game_id", "team", "opponent_team"]
    keep += [c for c in df.columns if c not in keep and not c.startswith("_")]
    df = df.select(keep)

    out_path = FEATURES / "player_state_features.parquet"
    df.write_parquet(out_path)
    print(f"Wrote {out_path} ({df.height} rows x {df.width} cols)")

    coverage = {}
    for season in sorted(df["season"].unique().to_list()):
        sub = df.filter(pl.col("season") == season)
        coverage[str(season)] = {
            col: round(float(sub[col].is_not_null().mean()), 4)
            for col in [
                "expected_fantasy_points",
                "snap_share",
                "pass_play_participation",
                "route_participation",
                "first_read_share",
                "target_share",
                "epa_per_play",
                "injury_status",
            ]
            if col in sub.columns
        }
        if "state_ready" in sub.columns:
            coverage[str(season)]["state_ready_true_rate"] = round(
                float(sub["state_ready"].cast(pl.Float64).mean()), 4
            )
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": df.height,
        "columns": df.width,
        "column_names": df.columns,
        "coverage": coverage,
        "proxy_notes": {
            "route_participation": (
                "2026 nulls are left null; a snap-share proxy was tested and "
                "rejected (see reports/momentum_proxy_gate.json)"
            )
        },
        "leakage_rule": "state_roll_*/state_trend_*/cusum_*/change_point_flag use weeks < current week only",
    }
    meta_path = FEATURES / "player_state_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
