#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download the latest NFL data using nflreadpy and write Parquet files.

The script discovers the current NFL season (2026 for the 2026/27 season) and
fetches the most recent schedules, play-by-play, player stats, and team stats.
It writes ``*_latest.parquet`` files under ``data/`` so downstream feature
engineering always uses the freshest data.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__) + "/../")

from nflreadpy import get_current_season, get_current_week

from src.ingest import (
    fetch_schedules,
    fetch_pbp,
    fetch_player_stats,
    fetch_team_stats,
    fetch_injuries,
    fetch_trades,
    fetch_rosters_weekly,
    fetch_depth_charts,
    fetch_players,
    fetch_snap_counts,
    fetch_nextgen_stats,
    fetch_pfr_advstats,
    fetch_participation,
    fetch_ftn_charting,
    fetch_ff_opportunity,
    fetch_contracts,
    fetch_draft_picks,
    fetch_combine,
    fetch_ff_playerids,
)
import polars as pl


def with_retries(label: str, fetch, attempts: int = 4, delay: float = 5.0):
    """Retry a dataset download; nflverse release files occasionally arrive
    truncated ("must end with PAR1 or PARE") and a fresh request fixes it."""
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fetch()
        except Exception as exc:  # noqa: BLE001 - retry any transport/parse error
            last = exc
            print(f"{label} attempt {attempt}/{attempts} failed: {exc}")
            if attempt < attempts:
                time.sleep(delay)
    raise RuntimeError(f"{label} failed after {attempts} attempts") from last


def optional(label: str, fetch):
    """Best-effort dataset: research inputs may not exist in the offseason."""
    try:
        return with_retries(label, fetch)
    except Exception as exc:  # noqa: BLE001
        print(f"{label} unavailable after retries ({exc}); continuing without it.")
        return None


def main() -> None:
    os.makedirs("data", exist_ok=True)

    current_season = get_current_season()
    current_week = get_current_week()
    print(f"Current NFL season: {current_season}, week: {current_week}")

    # 1) Schedules: all seasons (1999-present) so the match model has history.
    print("Fetching schedules (all seasons)…")
    schedules = with_retries("schedules", fetch_schedules)
    schedules.write_parquet("data/schedules.parquet")
    print(f"Wrote schedules: {schedules.shape[0]} rows x {schedules.shape[1]} cols")

    # Use the current season plus four prior seasons for model training.
    seasons_for_model = list(range(max(current_season - 4, 1999), current_season + 1))

    # 2) Play-by-play for the recent seasons (all available weeks).
    print(f"Fetching pbp ({seasons_for_model})…")
    pbp = with_retries("pbp", lambda: fetch_pbp(season=seasons_for_model))
    pbp.write_parquet("data/pbp_latest.parquet")
    print(f"Wrote pbp: {pbp.shape[0]} rows x {pbp.shape[1]} cols")

    # 3) Player stats for the recent seasons.
    print(f"Fetching player_stats ({seasons_for_model})…")
    players = with_retries(
        "player_stats", lambda: fetch_player_stats(season=seasons_for_model)
    )
    players.write_parquet("data/player_stats_latest.parquet")
    print(f"Wrote player_stats: {players.shape[0]} rows x {players.shape[1]} cols")

    # 4) Team stats for the recent seasons.
    print(f"Fetching team_stats ({seasons_for_model})…")
    teams = with_retries(
        "team_stats", lambda: fetch_team_stats(season=seasons_for_model)
    )
    teams.write_parquet("data/team_stats_latest.parquet")
    print(f"Wrote team_stats: {teams.shape[0]} rows x {teams.shape[1]} cols")

    # 5) Snap counts for the recent seasons.
    print(f"Fetching snap_counts ({seasons_for_model})…")
    snaps = with_retries(
        "snap_counts", lambda: fetch_snap_counts(season=seasons_for_model)
    )
    snaps.write_parquet("data/snap_counts_latest.parquet")
    print(f"Wrote snap_counts: {snaps.shape[0]} rows x {snaps.shape[1]} cols")

    # 6) Next-gen stats (passing, rushing, receiving).
    for stat_type in ["passing", "rushing", "receiving"]:
        print(f"Fetching nextgen_stats ({stat_type}, {seasons_for_model})…")
        ng = optional(
            f"nextgen_{stat_type}",
            lambda stat_type=stat_type: fetch_nextgen_stats(
                season=seasons_for_model, stat_type=stat_type
            ),
        )
        if ng is not None:
            ng.write_parquet(f"data/nextgen_{stat_type}_latest.parquet")
            print(f"Wrote nextgen_{stat_type}: {ng.shape[0]} rows x {ng.shape[1]} cols")

    # 7) PFR advanced stats (pass, rush, rec, def).
    for stat_type in ["pass", "rush", "rec", "def"]:
        print(f"Fetching pfr_advstats ({stat_type}, {seasons_for_model})…")
        pfr = optional(
            f"pfr_{stat_type}",
            lambda stat_type=stat_type: fetch_pfr_advstats(
                season=seasons_for_model, stat_type=stat_type
            ),
        )
        if pfr is not None:
            pfr.write_parquet(f"data/pfr_{stat_type}_latest.parquet")
            print(f"Wrote pfr_{stat_type}: {pfr.shape[0]} rows x {pfr.shape[1]} cols")

    # 8) Participation (may only be available through the previous season).
    print("Fetching participation…")
    part = optional(
        "participation", lambda: fetch_participation(season=seasons_for_model)
    )
    if part is None:
        fallback = seasons_for_model[:-1]
        part = optional(
            "participation_fallback", lambda: fetch_participation(season=fallback)
        )
    if part is not None:
        part.write_parquet("data/participation_latest.parquet")
        print(f"Wrote participation: {part.shape[0]} rows x {part.shape[1]} cols")

    # 9) FTN charting (may only be available through the previous season).
    print("Fetching FTN charting…")
    ftn = optional(
        "ftn_charting", lambda: fetch_ftn_charting(season=seasons_for_model)
    )
    if ftn is None:
        fallback = seasons_for_model[:-1]
        ftn = optional(
            "ftn_charting_fallback", lambda: fetch_ftn_charting(season=fallback)
        )
    if ftn is not None:
        ftn.write_parquet("data/ftn_charting_latest.parquet")
        print(f"Wrote FTN charting: {ftn.shape[0]} rows x {ftn.shape[1]} cols")

    # 10) Injury reports for the recent seasons.
    print(f"Fetching injuries ({seasons_for_model})…")
    injuries = with_retries(
        "injuries", lambda: fetch_injuries(season=seasons_for_model)
    )
    injuries.write_parquet("data/injuries_latest.parquet")
    print(f"Wrote injuries: {injuries.shape[0]} rows x {injuries.shape[1]} cols")

    # 6) Trades, weekly rosters, depth charts, and player metadata.
    print("Fetching trades…")
    trades = optional("trades", fetch_trades)
    if trades is not None:
        trades.write_parquet("data/trades_latest.parquet")
        print(f"Wrote trades: {trades.shape[0]} rows x {trades.shape[1]} cols")

    print(f"Fetching rosters_weekly ({seasons_for_model})…")
    rosters = with_retries(
        "rosters_weekly", lambda: fetch_rosters_weekly(season=seasons_for_model)
    )
    rosters.write_parquet("data/rosters_weekly_latest.parquet")
    print(f"Wrote rosters_weekly: {rosters.shape[0]} rows x {rosters.shape[1]} cols")

    print(f"Fetching depth_charts ({current_season})…")
    depth = with_retries(
        "depth_charts", lambda: fetch_depth_charts(season=current_season)
    )
    depth.write_parquet("data/depth_charts_latest.parquet")
    print(f"Wrote depth_charts: {depth.shape[0]} rows x {depth.shape[1]} cols")

    print("Fetching players…")
    players_master = with_retries("players", fetch_players)
    players_master.write_parquet("data/players_latest.parquet")
    print(f"Wrote players: {players_master.shape[0]} rows x {players_master.shape[1]} cols")

    # 11) Player-state inputs: expected points, contracts, draft/combine, IDs.
    print(f"Fetching ff_opportunity ({seasons_for_model})…")
    opportunity = optional(
        "ff_opportunity",
        lambda: fetch_ff_opportunity(season=seasons_for_model),
    )
    if opportunity is not None:
        opportunity.write_parquet("data/ff_opportunity_latest.parquet")
        print(
            f"Wrote ff_opportunity: {opportunity.shape[0]} rows x "
            f"{opportunity.shape[1]} cols"
        )

    print("Fetching contracts…")
    contracts = optional("contracts", fetch_contracts)
    if contracts is not None:
        contracts.write_parquet("data/contracts_latest.parquet")
        print(f"Wrote contracts: {contracts.shape[0]} rows x {contracts.shape[1]} cols")

    print("Fetching draft picks…")
    draft = optional("draft_picks", fetch_draft_picks)
    if draft is not None:
        draft.write_parquet("data/draft_picks_latest.parquet")
        print(f"Wrote draft picks: {draft.shape[0]} rows x {draft.shape[1]} cols")

    print("Fetching combine…")
    combine = optional("combine", fetch_combine)
    if combine is not None:
        combine.write_parquet("data/combine_latest.parquet")
        print(f"Wrote combine: {combine.shape[0]} rows x {combine.shape[1]} cols")

    print("Fetching fantasy player IDs…")
    player_ids = optional("ff_playerids", fetch_ff_playerids)
    if player_ids is not None:
        player_ids.write_parquet("data/player_ids_latest.parquet")
        print(f"Wrote player IDs: {player_ids.shape[0]} rows x {player_ids.shape[1]} cols")

    print("Latest data downloaded and written to data/.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Error during data download: {exc}")
        raise
    sys.exit(0)