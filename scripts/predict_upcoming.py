#!/usr/bin/env python3
"""Predict upcoming NFL games using the trained match model.

Builds a feature vector for each unplayed game from the most recent
team-level feature row, then writes ``predictions/upcoming_games.json``.
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from statistics import NormalDist
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(__file__) + "/../")

import joblib
import polars as pl

try:
    import fetch_weather as _fw
except Exception:
    _fw = None
try:
    import weather_features as _wf
except Exception:
    _wf = None
try:
    import weather_policy as _policy
except Exception:
    _policy = None
try:
    import market_adjust as _ma
except Exception:
    _ma = None


ET = ZoneInfo("America/New_York")


def kickoff_utc(gameday, gametime) -> datetime | None:
    """Convert a schedule gameday/gametime (ET) to an aware UTC timestamp."""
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
    return day.replace(hour=hour, minute=minute, tzinfo=ET).astimezone(timezone.utc)


WEATHER_FIELDS = (
    "temp",
    "wind",
    "gust",
    "precip",
    "precip_mm",
    "snow",
    "weather_code",
    "humidity",
    "weather_fetched_at",
    "weather_source",
    "forecast_issued_at",
    "weather_missing",
)


def merge_weather(row: dict, previous: dict | None, fresh: dict | None = None) -> dict:
    """Publish the forecast this run actually used.

    The model prices the total from a forecast computed in-process. The card
    used to be refreshed by a separate step, so the two could disagree (or go
    stale when that step failed). ``fresh`` wins; a fallback to the previous
    values is flagged when it is old enough to matter.
    """
    if fresh:
        weather = {
            field: fresh[field]
            for field in WEATHER_FIELDS
            if fresh.get(field) is not None
        }
        weather["weather_fetched_at"] = fresh.get("weather_fetched_at") or datetime.now(
            timezone.utc
        ).isoformat()
        weather["weather_source"] = fresh.get("weather_source", "open-meteo")
        weather["forecast_issued_at"] = fresh.get("forecast_issued_at")
        weather["weather_missing"] = bool(fresh.get("weather_missing", False))
        weather["weather_stale"] = False
        return weather

    weather = {
        field: previous.get(field)
        for field in WEATHER_FIELDS
        if previous and previous.get(field) is not None
    }
    weather["weather_stale"] = True
    weather.setdefault("weather_source", previous.get("weather_source") if previous else None)
    weather.setdefault(
        "forecast_issued_at", previous.get("forecast_issued_at") if previous else None
    )
    weather.setdefault(
        "weather_missing",
        not bool(weather.get("weather_fetched_at")) if previous else True,
    )
    fetched = weather.get("weather_fetched_at")
    if fetched:
        try:
            age = datetime.now(timezone.utc) - datetime.fromisoformat(fetched)
            weather["weather_stale"] = age > timedelta(hours=12)
        except ValueError:
            weather["weather_stale"] = True
    return weather


def load_schedules() -> pl.DataFrame | None:
    for path in ["data/schedules.parquet", "data/schedules.csv"]:
        if os.path.exists(path):
            return pl.read_parquet(path) if path.endswith(".parquet") else pl.read_csv(path)
    return None


def load_platt():
    path = "models/platt.json"
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if data.get("enabled") else None
    except Exception:
        return None


def apply_platt(prob: float, platt: dict | None) -> float:
    if not platt:
        return prob
    p = min(max(prob, 1e-6), 1 - 1e-6)
    value = platt["a"] * math.log(p / (1 - p)) + platt["b"]
    return 1.0 / (1.0 + math.exp(-value))


def load_score_models():
    path = "models/score_models.joblib"
    if not os.path.exists(path):
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        return None


def load_component_models():
    path = "models/component_models.joblib"
    if not os.path.exists(path):
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        return None


def load_scoring_bridge():
    path = "models/scoring_bridge.joblib"
    if not os.path.exists(path):
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        return None


def load_match_features() -> pl.DataFrame | None:
    path = "features/match_features.parquet"
    if not os.path.exists(path):
        return None
    return pl.read_parquet(path)


def current_records(schedules: pl.DataFrame, season: int) -> dict[str, dict]:
    """Current wins, games and point differential per team."""
    played = schedules.filter(
        (pl.col("season") == season)
        & pl.col("home_score").is_not_null()
        & pl.col("away_score").is_not_null()
    )
    home = played.select(
        pl.col("home_team").alias("team"),
        (pl.col("home_score") > pl.col("away_score")).cast(pl.Int8).alias("win"),
        pl.col("home_score").alias("pf"),
        pl.col("away_score").alias("pa"),
    )
    away = played.select(
        pl.col("away_team").alias("team"),
        (pl.col("away_score") > pl.col("home_score")).cast(pl.Int8).alias("win"),
        pl.col("away_score").alias("pf"),
        pl.col("home_score").alias("pa"),
    )
    long = pl.concat([home, away])
    agg = long.group_by("team").agg(
        pl.col("win").sum().alias("wins"),
        pl.len().alias("games"),
        pl.col("pf").sum().alias("pf"),
        pl.col("pa").sum().alias("pa"),
    )
    return {
        row["team"]: {
            "win_pct": round(row["wins"] / max(row["games"], 1), 4),
            "diff_pg": round((row["pf"] - row["pa"]) / max(row["games"], 1), 3),
            "prior_games": int(row["games"]),
        }
        for row in agg.iter_rows(named=True)
    }


def _derive_status(report_status, practice_status):
    """Delegate to the shared resolver so all three paths agree."""
    from add_match_context import derive_status

    return derive_status(report_status, practice_status)


def current_injury_context(season: int, week: int | None = None) -> dict[str, dict]:
    try:
        from add_match_context import injury_table, STATUS_WEIGHTS, POSITION_WEIGHTS

        table = injury_table()
        if table is None:
            return {}
        if week is None:
            # Fall back to the latest available week for the season.
            weeks = table.filter(pl.col("season") == season)["week"]
            week = int(weeks.max()) if weeks.len() else None
        if week is None:
            return {}
        # Starter availability lookup for adding QB loss once.
        starter_unavailable = set()
        try:
            import polars as pl
            dc_path = "data/depth_charts_latest.parquet"
            inj_path = "data/injuries_latest.parquet"
            if os.path.exists(dc_path) and os.path.exists(inj_path):
                dc = pl.read_parquet(dc_path)
                latest_dt = dc["dt"].max()
                dc_qb = dc.filter(
                    (pl.col("dt") == latest_dt)
                    & (pl.col("pos_abb") == "QB")
                    & (pl.col("pos_rank") == 1)
                )
                inj = pl.read_parquet(inj_path)
                inj = inj.filter(pl.col("season") == season, pl.col("week") == week)
                for row in inj.iter_rows(named=True):
                    st = _derive_status(row.get("report_status"), row.get("practice_status"))
                    if st in ("out", "doubtful"):
                        starter_unavailable.add((row.get("team"), row.get("gsis_id")))
                for row in dc_qb.iter_rows(named=True):
                    if (row.get("team"), row.get("gsis_id")) in starter_unavailable:
                        starter_unavailable.add(row.get("team"))
        except Exception:
            starter_unavailable = set()

        sub = table.filter((pl.col("season") == season) & (pl.col("week") == week))
        keys = [
            "inj_impact",
            "inj_qb",
            "inj_ol",
            "inj_skill",
            "inj_def",
        ]
        result = {}
        for row in sub.iter_rows(named=True):
            team = row["team"]
            values = {key: float(row.get(key) or 0.0) for key in keys}
            # Add QB loss if starter unavailable and not already counted.
            qb_loss = 0.0
            if team in starter_unavailable and float(row.get("inj_qb") or 0.0) == 0.0:
                qb_loss = STATUS_WEIGHTS.get("out", 4.0) * POSITION_WEIGHTS.get("QB", 4.0)
            if qb_loss:
                values["inj_impact"] = values["inj_impact"] + qb_loss
                values["inj_qb"] = values["inj_qb"] + qb_loss
            values["inj_missing"] = 0
            result[team] = values

        # Mark teams with no usable rows as missing. We cannot enumerate all teams
        # here; callers default missing teams to missing=1.
        return result
    except Exception:
        return {}


def current_roster_context(season: int) -> dict[str, dict]:
    try:
        from add_match_context import roster_table

        table = roster_table()
        if table is None:
            return {}
        latest = (
            table.filter(pl.col("season") == season)
            .sort("week")
            .group_by("team", maintain_order=True)
            .agg(pl.all().last())
        )
        return {
            row["team"]: {
                "roster_qb": int(row.get("roster_qb") or 0),
                "roster_ol": int(row.get("roster_ol") or 0),
                "roster_db": int(row.get("roster_db") or 0),
                "roster_missing": 0,
            }
            for row in latest.iter_rows(named=True)
        }
    except Exception:
        return {}


def current_qb_context(season: int, week: int | None = None) -> dict[str, dict]:
    """Trailing starter quality and QB-change flags for each team.

    ``week`` selects the injury report to read. Availability is only applied
    when the requested week actually has report rows: a week-12 "out" must not
    be carried into week 13, where no report exists yet.
    """
    path = "features/player_features.parquet"
    if not os.path.exists(path):
        return {}
    players = pl.read_parquet(path)
    qbs = players.filter(
        (pl.col("position") == "QB")
        & (pl.col("season") == season)
        & (pl.col("attempts").is_not_null())
        & (pl.col("attempts") > 0)
    )
    if qbs.height == 0:
        return {}

    primary = (
        qbs.sort(
            ["team", "week", "attempts"],
            descending=[False, False, True],
        )
        .group_by(["team", "week"], maintain_order=True)
        .agg(
            pl.col("player_id").first().alias("qb_id"),
            pl.col("player_name").first().alias("qb_name"),
            pl.col("attempts").first().alias("attempts"),
            pl.col("passing_epa").first().alias("passing_epa"),
        )
    )
    latest = (
        primary.sort(["team", "week"])
        .group_by("team", maintain_order=True)
        .agg(pl.all().last())
    )

    # Prefer the current depth-chart starter when available.
    starters_by_team = {}
    dc_path = "data/depth_charts_latest.parquet"
    if os.path.exists(dc_path):
        dc = pl.read_parquet(dc_path)
        latest_dt = dc["dt"].max()
        dc_qb = dc.filter(
            (pl.col("dt") == latest_dt) & (pl.col("pos_abb") == "QB")
        ).sort(["team", "pos_rank"])
        for row in dc_qb.iter_rows(named=True):
            starters_by_team.setdefault(row["team"], []).append(
                {"id": row.get("gsis_id"), "name": row.get("player_name"), "rank": row.get("pos_rank")}
            )

    # Injury availability lookup for the requested week.
    injury_lookup = {}
    try:
        inj_path = "data/injuries_latest.parquet"
        if os.path.exists(inj_path):
            inj = pl.read_parquet(inj_path)
            season_inj = inj.filter(pl.col("season") == season)
            cur_week = week
            if cur_week is None:
                weeks = season_inj["week"]
                cur_week = int(weeks.max()) if weeks.len() else None
            if cur_week is not None:
                inj = season_inj.filter(pl.col("week") == cur_week)
                for row in inj.iter_rows(named=True):
                    injury_lookup[(row.get("team"), row.get("gsis_id"))] = _derive_status(
                        row.get("report_status"), row.get("practice_status")
                    )
    except Exception:
        injury_lookup = {}

    def trailing_for(team, qb_id):
        """Trailing form as the team's primary QB, mirroring qb_week_table().

        Training defines ``qb_starts`` as prior weeks as the attempt leader and
        ``qb_prior_epa`` as the mean of the last three primary per-attempt EPA.
        Inference must use the same definition: counting any appearance turns a
        single relief attempt into a "start" with an extreme EPA (e.g. Mac Jones
        has one attempt for -0.57 EPA in 2026, not a one-start quarterback).
        """
        rows = primary.filter(
            (pl.col("team") == team) & (pl.col("qb_id") == qb_id)
        )
        if week is not None:
            rows = rows.filter(pl.col("week") < week)
        rows = rows.sort("week")
        if rows.height == 0:
            return 0.0, 0
        epa = rows["passing_epa"].to_list()[-3:]
        att = rows["attempts"].to_list()[-3:]
        values = [e / a for e, a in zip(epa, att) if a and e is not None]
        prior_epa = round(sum(values) / len(values), 4) if values else 0.0
        return prior_epa, int(rows.height)

    context = {}
    for row in latest.iter_rows(named=True):
        team = row["team"]
        starter_list = starters_by_team.get(team, [])
        starter = starter_list[0] if starter_list else None

        # default primary from player features
        qb_id = row["qb_id"]
        qb_name = row["qb_name"]

        # Determine starter availability.
        starter_unavailable = False
        starter_id_for_lookup = starter.get("id") if starter else None
        if starter and starter_id_for_lookup:
            st = injury_lookup.get((team, starter_id_for_lookup))
            if st in ("out", "doubtful"):
                starter_unavailable = True

        # starter trailing epa (for value lost) computed from player features
        lookup_id = qb_id
        if starter and (starter.get("id") or starter.get("name")):
            candidates = qbs.filter(
                (pl.col("team") == team)
                & (
                    (pl.col("player_id") == starter.get("id"))
                    if starter.get("id")
                    else (pl.col("player_name") == starter.get("name"))
                )
            )
            if candidates.height:
                lookup_id = candidates["player_id"][-1]
        starter_prior_epa, _ = trailing_for(team, lookup_id)

        if starter_unavailable:
            # Find backup: next depth-chart QB with attempts history.
            backup_found = False
            backup_id = None
            for cand in starter_list[1:]:
                cid = cand.get("id")
                if not cid:
                    continue
                rows = qbs.filter((pl.col("team") == team) & (pl.col("player_id") == cid))
                if rows.height > 0:
                    backup_id = cid
                    backup_found = True
                    break
            if backup_found and backup_id:
                backup_epa, backup_starts = trailing_for(team, backup_id)
                qb_id = backup_id
                # name not critical
                hist_rows = qbs.filter((pl.col("team") == team) & (pl.col("player_id") == backup_id))
                qb_name = hist_rows["player_name"][-1] if hist_rows.height else qb_name
            else:
                backup_epa, backup_starts = 0.0, 0

            # changed flag
            changed = 1

            context[team] = {
                "qb_prior_epa": backup_epa if backup_found else 0.0,
                "qb_starts": backup_starts if backup_found else 0,
                "qb_changed": changed,
                # Training defines qb_missing as "no quarterback identified"
                # (qb_id is null), not "the starter is out". When a backup is
                # found the id is known, so keep it 0 to match train-time data.
                "qb_missing": 0 if backup_found else 1,
                "qb_starter_out": 1,
                "qb_value_lost": float(starter_prior_epa),
            }
            continue

        # Normal path (starter available).
        if starter and (starter.get("id") or starter.get("name")):
            candidates = qbs.filter(
                (pl.col("team") == team)
                & (
                    (pl.col("player_id") == starter.get("id"))
                    if starter.get("id")
                    else (pl.col("player_name") == starter.get("name"))
                )
            )
            if candidates.height:
                qb_id = candidates["player_id"][-1]
                qb_name = candidates["player_name"][-1]

        hist = primary.filter((pl.col("team") == team) & (pl.col("qb_id") == qb_id)).sort("week")
        if hist.height == 0:
            # fallback to player rows
            prow = qbs.filter((pl.col("team") == team) & (pl.col("player_id") == qb_id))
            if prow.height == 0:
                context[team] = {
                    "qb_prior_epa": 0.0,
                    "qb_starts": 0,
                    "qb_changed": 1,
                    "qb_missing": 1,
                    "qb_starter_out": 0,
                    "qb_value_lost": 0.0,
                }
                continue

        epa = None
        # compute trailing from player rows
        prior_epa, starts = trailing_for(team, qb_id)

        cutoff = week if week is not None else row["week"]
        previous = primary.filter(
            (pl.col("team") == team) & (pl.col("week") < cutoff)
        ).sort("week")
        changed = 0
        if previous.height:
            changed = int(previous["qb_id"][-1] != qb_id)

        context[team] = {
            "qb_prior_epa": prior_epa,
            "qb_starts": starts,
            "qb_changed": changed,
            "qb_missing": 0,
            "qb_starter_out": 0,
            "qb_value_lost": 0.0,
        }
    return context


def team_latest_row(df: pl.DataFrame, team: str) -> dict:
    rows = df.filter((pl.col("home_team") == team) | (pl.col("away_team") == team)).sort(
        ["season", "week"]
    )
    if rows.height == 0:
        return {}
    return rows.tail(1).to_dicts()[0]


def team_stats_from_row(row: dict, team: str) -> dict:
    if not row:
        return {}
    prefix = "home_" if row.get("home_team") == team else "away_"
    stats = {}
    for key, value in row.items():
        if key.startswith(prefix):
            stats[key[len(prefix):]] = value
    return stats


def season_records(schedules: pl.DataFrame, season: int) -> dict[str, dict]:
    """W-L-T and last-five form for every team in the given season."""
    played = schedules.filter(
        (pl.col("season") == season)
        & pl.col("home_score").is_not_null()
        & pl.col("away_score").is_not_null()
    ).sort(["week", "gameday"] if "gameday" in schedules.columns else ["week"])

    records: dict[str, dict] = {}

    def bucket(team: str) -> dict:
        return records.setdefault(
            team, {"w": 0, "l": 0, "t": 0, "form": []}
        )

    for row in played.iter_rows(named=True):
        home, away = row["home_team"], row["away_team"]
        hs, as_ = int(row["home_score"]), int(row["away_score"])
        hb, ab = bucket(home), bucket(away)
        if hs > as_:
            hb["w"] += 1
            ab["l"] += 1
            hb["form"].append("W")
            ab["form"].append("L")
        elif as_ > hs:
            ab["w"] += 1
            hb["l"] += 1
            ab["form"].append("W")
            hb["form"].append("L")
        else:
            hb["t"] += 1
            ab["t"] += 1
            hb["form"].append("T")
            ab["form"].append("T")

    out = {}
    for team, rec in records.items():
        suffix = f"-{rec['t']}" if rec["t"] else ""
        out[team] = {
            "record": f"{rec['w']}-{rec['l']}{suffix}",
            "form": "".join(rec["form"][-5:]),
        }
    return out


def build_feature_vector(features: list[str], home_stats: dict, away_stats: dict, week: int, season: int, weather: dict | None = None) -> list[float]:
    values = []
    for feat in features:
        if feat == "week":
            values.append(float(week))
        elif feat == "season":
            values.append(float(season))
        elif feat == "div_game":
            values.append(float(home_stats.get("div_game") or 0.0))
        elif feat == "rest_diff":
            values.append(
                float(home_stats.get("rest_days") or 0) - float(away_stats.get("rest_days") or 0)
            )
        elif feat.startswith("home_"):
            values.append(float(home_stats.get(feat[5:]) or 0.0))
        elif feat.startswith("away_"):
            values.append(float(away_stats.get(feat[5:]) or 0.0))
        elif feat.startswith("wx_"):
            source = weather if weather is not None else home_stats
            values.append(float((source or {}).get(feat, 0.0) or 0.0))
        elif feat.endswith("_diff"):
            base = feat[: -len("_diff")]
            values.append(
                float(home_stats.get(base) or 0.0) - float(away_stats.get(base) or 0.0)
            )
        else:
            # Unknown feature: fill explicitly with 0.0 (documented default).
            values.append(0.0)
    return values


def main() -> None:
    schedules = load_schedules()
    features_df = load_match_features()
    if schedules is None or features_df is None:
        print("Missing schedules or features; skipping upcoming predictions.")
        return
    if not os.path.exists("models/match_model.joblib"):
        print("No trained model found; skipping upcoming predictions.")
        return

    bundle = joblib.load("models/match_model.joblib")
    model = bundle["model"]
    feature_names = bundle["features"]
    score_bundle = load_score_models()
    platt = load_platt()

    current_season = int(schedules["season"].max())
    upcoming = schedules.filter(
        (pl.col("season") == current_season)
        & (pl.col("home_score").is_null() | pl.col("away_score").is_null())
    ).sort(["week", "gameday"] if "gameday" in schedules.columns else ["week"])

    if upcoming.height == 0:
        print("No upcoming games found.")
        return

    # Batch-fetch forecasts for upcoming games (reuse fetch_weather helpers).
    game_weather: dict[str, dict] = {}
    game_weather_card: dict[str, dict] = {}
    upcoming_dicts = upcoming.to_dicts()
    _weather_cache: dict = {}
    if _fw is not None:
        try:
            _fw.prefetch_forecasts(upcoming_dicts, datetime.now(timezone.utc), _weather_cache)
        except Exception:
            _weather_cache = {}
    now = datetime.now(timezone.utc)
    for rd in upcoming_dicts:
        gid = str(rd.get("game_id"))
        try:
            if _wf is None:
                game_weather[gid] = {}
                continue
            roof = rd.get("roof")
            if str(roof or "").lower() in {"dome", "closed"}:
                game_weather[gid] = _wf.forecast_weather(roof=roof)
                game_weather_card[gid] = {
                    "roof": roof,
                    "weather_source": "dome",
                    "forecast_issued_at": now.isoformat(),
                    "weather_missing": False,
                }
                continue
            kickoff = kickoff_utc(rd.get("gameday"), rd.get("gametime"))
            if kickoff is None or _fw is None:
                game_weather[gid] = _wf.forecast_weather(roof=roof)
                game_weather_card[gid] = {
                    "roof": roof,
                    "weather_source": None,
                    "forecast_issued_at": None,
                    "weather_missing": True,
                }
                continue
            day = kickoff.strftime("%Y-%m-%d")
            hourly = _fw.fetch_forecast(rd.get("home_team"), day, _weather_cache)
            if not hourly:
                game_weather[gid] = _wf.forecast_weather(roof=roof)
                game_weather_card[gid] = {
                    "roof": roof,
                    "weather_source": None,
                    "forecast_issued_at": None,
                    "weather_missing": True,
                }
                continue
            temp = _fw.hourly_value(hourly, "temperature_2m", kickoff)
            wind = _fw.hourly_value(hourly, "wind_speed_10m", kickoff)
            gust = _fw.hourly_value(hourly, "wind_gusts_10m", kickoff)
            snow = _fw.hourly_value(hourly, "snowfall", kickoff)
            precip_mm = _fw.hourly_value(hourly, "precipitation", kickoff)
            game_weather[gid] = _wf.forecast_weather(
                temp=temp, wind=wind, gust=gust, snow=snow, precip_mm=precip_mm, roof=roof
            )
            # Same fetch, published for the card, so the displayed conditions
            # are exactly the ones the total model priced.
            game_weather_card[gid] = {
                "temp": temp,
                "wind": wind,
                "gust": gust,
                "snow": snow,
                "precip_mm": precip_mm,
                "precip": _fw.hourly_value(hourly, "precipitation_probability", kickoff),
                "humidity": _fw.hourly_value(hourly, "relative_humidity_2m", kickoff),
                "weather_code": _fw.hourly_value(hourly, "weather_code", kickoff),
                "roof": roof,
                "weather_source": "open-meteo",
                "forecast_issued_at": now.isoformat(),
                "weather_missing": not (temp is not None or wind is not None),
            }
        except Exception:
            game_weather[gid] = _wf.forecast_weather(roof=rd.get("roof")) if _wf else {}
            game_weather_card[gid] = {
                "roof": rd.get("roof"),
                "weather_source": None,
                "forecast_issued_at": None,
                "weather_missing": True,
            }

    stats_cache: dict[str, dict] = {}
    records = season_records(schedules, current_season)
    team_records = current_records(schedules, current_season)
    qb_contexts: dict[int, dict] = {}
    injury_contexts: dict[int, dict] = {}
    roster_context = current_roster_context(current_season)

    # Actual rest days for the upcoming game, using the previous scheduled game
    # (including unplayed weeks) so future weeks do not all look like long rests.
    team_dates: dict[str, list[datetime]] = {}
    season_games = schedules.filter(pl.col("season") == current_season)
    for scheduled in season_games.iter_rows(named=True):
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

    def rest_days(team: str, gameday) -> int:
        if not gameday:
            return 7
        try:
            game_day = datetime.fromisoformat(str(gameday)[:10])
        except ValueError:
            return 7
        prior = [day for day in team_dates.get(team, []) if day < game_day]
        if not prior:
            return 7
        return max(0, min(21, (game_day - prior[-1]).days))

    now = datetime.now(timezone.utc)
    previous_by_id: dict[str, dict] = {}
    previous_vectors: dict[str, dict] = {}
    previous_total_vectors: dict[str, dict] = {}
    if os.path.exists("predictions/upcoming_games.json"):
        try:
            with open("predictions/upcoming_games.json", encoding="utf-8") as f:
                for game in json.load(f):
                    if isinstance(game, dict) and game.get("game_id"):
                        previous_by_id[str(game["game_id"])] = game
        except Exception:
            previous_by_id = {}
    if os.path.exists("models/upcoming_feature_vectors.json"):
        try:
            with open("models/upcoming_feature_vectors.json", encoding="utf-8") as f:
                previous_payload = json.load(f) or {}
                previous_vectors = previous_payload.get("games", {})
                previous_total_vectors = previous_payload.get("total_vectors", {})
        except Exception:
            previous_vectors = {}
            previous_total_vectors = {}

    prediction_rows = []
    feature_vectors: dict[str, dict] = {}
    total_feature_vectors: dict[str, dict] = {}
    for row in upcoming.iter_rows(named=True):
        game_id = str(row.get("game_id"))
        # A started game must keep its last pre-kickoff prediction. Rebuilding
        # features after kickoff risks using the game itself and makes the card
        # disagree with the archived call.
        kickoff = kickoff_utc(row.get("gameday"), row.get("gametime"))
        if kickoff is not None and kickoff <= now:
            locked = previous_by_id.get(game_id)
            if locked:
                prediction_rows.append(locked)
                if game_id in previous_vectors:
                    feature_vectors[game_id] = previous_vectors[game_id]
                if game_id in previous_total_vectors:
                    total_feature_vectors[game_id] = previous_total_vectors[game_id]
            continue

        home = row["home_team"]
        away = row["away_team"]
        week = int(row["week"])

        if home not in stats_cache:
            stats_cache[home] = team_stats_from_row(
                team_latest_row(features_df, home), home
            )
            stats_cache[home].update(team_records.get(home, {}))
        if away not in stats_cache:
            stats_cache[away] = team_stats_from_row(
                team_latest_row(features_df, away), away
            )
            stats_cache[away].update(team_records.get(away, {}))

        # QB availability is week-specific (an "out" in week 12 must not leak
        # into week 13), so it is applied per row rather than cached once.
        if week not in qb_contexts:
            qb_contexts[week] = current_qb_context(current_season, week)
        week_qb = qb_contexts[week]
        # A team missing from the context is missing data, not a healthy
        # starter: default to the "unknown" values the model was trained on
        # instead of letting build_feature_vector fill zeros.
        unknown_qb = {
            "qb_prior_epa": 0.0,
            "qb_starts": 0,
            "qb_changed": 1,
            "qb_missing": 1,
            "qb_starter_out": 0,
            "qb_value_lost": 0.0,
        }
        stats_cache[home].update(week_qb.get(home, unknown_qb))
        stats_cache[away].update(week_qb.get(away, unknown_qb))

        # These change every week, so set them for both teams on every row.
        home_rest = rest_days(home, row.get("gameday"))
        away_rest = rest_days(away, row.get("gameday"))
        stats_cache[home].update(
            {
                "div_game": int(row.get("div_game") or 0),
                "rest_days": home_rest,
                "short_week": int(home_rest <= 4),
                **roster_context.get(
                    home, {"roster_qb": 0, "roster_ol": 0, "roster_db": 0, "roster_missing": 1}
                ),
            }
        )
        stats_cache[away].update(
            {
                "div_game": int(row.get("div_game") or 0),
                "rest_days": away_rest,
                "short_week": int(away_rest <= 4),
                **roster_context.get(
                    away, {"roster_qb": 0, "roster_ol": 0, "roster_db": 0, "roster_missing": 1}
                ),
            }
        )

        # Injury context is week-specific; never silently reuse an older week.
        if week not in injury_contexts:
            injury_contexts[week] = current_injury_context(current_season, week)
        week_inj = injury_contexts[week]
        for team, side_stats in ((home, stats_cache[home]), (away, stats_cache[away])):
            ctx = week_inj.get(team)
            if ctx is None:
                ctx = {
                    "inj_impact": 0.0,
                    "inj_qb": 0.0,
                    "inj_ol": 0.0,
                    "inj_skill": 0.0,
                    "inj_def": 0.0,
                    "inj_missing": 1,
                }
            side_stats.update(ctx)

        x = build_feature_vector(
            feature_names, stats_cache[home], stats_cache[away], week, current_season
        )
        feature_vectors[str(row.get("game_id"))] = {
            name: float(value) for name, value in zip(feature_names, x)
        }
        raw_proba = float(model.predict_proba([x])[0, 1])
        proba = apply_platt(raw_proba, platt)

        home_avg = float(stats_cache[home].get("avg_points") or 0.0)
        away_avg = float(stats_cache[away].get("avg_points") or 0.0)
        home_allowed = float(stats_cache[home].get("avg_allowed") or 0.0)
        away_allowed = float(stats_cache[away].get("avg_allowed") or 0.0)
        proj_home = (home_avg + away_allowed) / 2.0 if home_avg and away_allowed else None
        proj_away = (away_avg + home_allowed) / 2.0 if away_avg and home_allowed else None
        spread = (proj_home - proj_away) if proj_home is not None and proj_away is not None else None
        total = (proj_home + proj_away) if proj_home is not None and proj_away is not None else None

        # Keep the spread consistent with the win probability: convert the
        # model probability to a margin with the calibrated margin sigma. The
        # separate margin regressor can disagree with the classifier (e.g. a
        # 41% home team being projected as a 4-point favorite).
        sigma_margin = float(score_bundle.get("sigma_margin", 13.5)) if score_bundle else 13.5
        try:
            probit = NormalDist().inv_cdf(min(max(proba, 0.01), 0.99))
            spread = probit * sigma_margin
        except Exception:
            pass

        direct_total = None
        if score_bundle:
            try:
                _total_features = score_bundle.get("total_features") or score_bundle.get("features")
                # Use copies so stats_cache is not polluted with game weather.
                home_total_stats = dict(stats_cache[home])
                away_total_stats = dict(stats_cache[away])
                gw = game_weather.get(str(row.get("game_id")), {})
                for key, value in (gw or {}).items():
                    home_total_stats[key] = value
                    away_total_stats[key] = value
                sx = build_feature_vector(
                    _total_features,
                    home_total_stats,
                    away_total_stats,
                    week,
                    current_season,
                    weather=gw,
                )
                direct_total = float(score_bundle["total_model"].predict([sx])[0])
                total = direct_total
                total_feature_vectors[str(row.get("game_id"))] = {
                    name: float(value) for name, value in zip(_total_features, sx)
                }
            except Exception:
                direct_total = total

        # Component models -> reconstructed total + stat projection.
        stat_projection = None
        total_from_components = None
        component_bundle = load_component_models()
        bridge = load_scoring_bridge()
        gw = game_weather.get(str(row.get("game_id")), {})
        if component_bundle is not None and bridge is not None:
            try:
                import component_models as cm
                comps = cm.predict_components_from_stats(
                    stats_cache[home],
                    stats_cache[away],
                    week,
                    current_season,
                    weather=gw,
                    neutral=False,
                )
                neutral_comps = comps.get("_neutral_components", {})
                att40 = comps.get("c_fg_att_40p", 0.0)
                fg_make_prob_40p = comps.get("fg_make_prob_40p", 0.75)
                fg_points = comps.get("fg_points", 0.0)
                bridge_x = [comps[t] for t in bridge["features"]]
                total_from_components_raw = float(bridge["model"].predict([bridge_x])[0])
                # neutral total
                neutral_bridge_x = [neutral_comps.get(t, comps[t]) for t in bridge["features"]]
                total_neutral_raw = float(bridge["model"].predict([neutral_bridge_x])[0])
                delta_total = total_from_components_raw - total_neutral_raw
                total_delta_clamped = False
                if abs(delta_total) > 5.0:
                    scale = 5.0 / abs(delta_total)
                    total_from_components_raw = total_neutral_raw + delta_total * scale
                    total_delta_clamped = True
                total_from_components = total_from_components_raw
                if component_bundle.get("bias_correction_applied"):
                    total_from_components -= float(component_bundle.get("bias_correction_value", 0.0))
                total_neutral = total_neutral_raw
                if component_bundle.get("bias_correction_applied"):
                    total_neutral -= float(component_bundle.get("bias_correction_value", 0.0))
                gate_passed = bool(component_bundle.get("gate", {}).get("passed", False))
                if gate_passed:
                    total = total_from_components
                    source = "components"
                else:
                    source = "gate_fallback"
                clamped = bool(comps.get("weather_delta_clamped", False) or total_delta_clamped)
                # ratios for player adjustments
                def _r(a, n, lo, hi):
                    if n is None or abs(n) < 1e-9:
                        return 1.0
                    return min(max(a / n, lo), hi)
                pass_ratio = _r(comps["c_pass_yds"], neutral_comps.get("c_pass_yds", comps["c_pass_yds"]), 0.90, 1.10)
                rush_ratio = _r(comps["c_rush_yds"], neutral_comps.get("c_rush_yds", comps["c_rush_yds"]), 0.90, 1.10)
                fg_ratio = _r(fg_points, (3.0 * (neutral_comps.get("c_fg_att_short", comps["c_fg_att_short"]) * comps.get("fg_make_prob_short", 0.9) + neutral_comps.get("c_fg_att_40p", comps["c_fg_att_40p"]) * comps.get("fg_make_prob_40p", 0.75))), 0.85, 1.10)
                stat_projection = {
                    "pass_att": round(comps["c_pass_att"], 1),
                    "rush_att": round(comps["c_rush_att"], 1),
                    "pass_yds": round(comps["c_pass_yds"], 1),
                    "rush_yds": round(comps["c_rush_yds"], 1),
                    "fg_att_40p": round(comps["c_fg_att_40p"], 2),
                    "fg_make_prob_40p": round(fg_make_prob_40p, 3),
                    "fg_points": round(fg_points, 1),
                    "total_from_components": round(total_from_components, 1),
                    "stat_projection_source": source,
                    "weather_delta_clamped": clamped,
                    "pass_ratio": round(pass_ratio, 4),
                    "rush_ratio": round(rush_ratio, 4),
                    "fg_ratio": round(fg_ratio, 4),
                }
            except Exception:
                pass

        weather = merge_weather(
            row, previous_by_id.get(game_id), game_weather_card.get(str(game_id))
        )
        # One shared verdict for the card, the market comparison and admin, so
        # the badge and the suppression rule cannot disagree.
        try:
            verdict = _policy.severity(
                roof=weather.get("roof") if weather.get("roof") is not None else row.get("roof"),
                wind=weather.get("wind"),
                gust=weather.get("gust"),
                snow=weather.get("snow"),
                temp=weather.get("temp"),
                precip=weather.get("precip"),
            )
        except Exception:
            verdict = {
                "severe": False,
                "reasons": [],
                "indoor": False,
                "wet": False,
                "wet_reasons": [],
            }
        if weather.get("weather_missing") or weather.get("weather_stale"):
            # A fallback or missing forecast cannot support a weather claim.
            verdict = {**verdict, "missing": True}
        prediction_rows.append(
            {
                "game_id": row.get("game_id"),
                "season": current_season,
                "week": week,
                "home_team": home,
                "away_team": away,
                "home_win_prob": round(proba, 3),
                "raw_home_win_prob": round(raw_proba, 3),
                "home_record": records.get(home, {}).get("record"),
                "away_record": records.get(away, {}).get("record"),
                "home_form": records.get(home, {}).get("form"),
                "away_form": records.get(away, {}).get("form"),
                "spread": round(spread, 1) if spread is not None else None,
                "total": round(total, 1) if total is not None else None,
                "model_total": round(total, 1) if total is not None else None,
                "model_total_direct": round(direct_total, 1) if direct_total is not None else None,
                "stat_projection": stat_projection,
                "gameday": str(row.get("gameday")) if row.get("gameday") is not None else None,
                "gametime": str(row.get("gametime")) if row.get("gametime") is not None else None,
                "location": row.get("location"),
                "stadium": row.get("stadium"),
                "roof": row.get("roof"),
                "surface": row.get("surface"),
                "div_game": row.get("div_game"),
                "weather_severity": verdict,
                **weather,
            }
        )

    try:
        if _ma is not None:
            _ma.apply_market_adjustment(prediction_rows, datetime.now(timezone.utc))
    except Exception as _exc:
        print(f"Market adjustment skipped: {_exc}")

    os.makedirs("predictions", exist_ok=True)
    with open("predictions/upcoming_games.json", "w", encoding="utf-8") as f:
        json.dump(prediction_rows, f, indent=2)

    # Current-slate fallback. The frontend and compare_market fall back to
    # games_week.json when upcoming_games.json cannot be read; keeping it as the
    # earliest unplayed week means the fallback is never a stale completed slate.
    if prediction_rows:
        slate_week = min(int(row["week"]) for row in prediction_rows if row.get("week") is not None)
        slate = [row for row in prediction_rows if row.get("week") == slate_week]
        with open("predictions/games_week.json", "w", encoding="utf-8") as f:
            json.dump(slate, f, indent=2)
    os.makedirs("models", exist_ok=True)
    _total_features = None
    if score_bundle:
        _total_features = score_bundle.get("total_features") or score_bundle.get("features")
    with open("models/upcoming_feature_vectors.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "season": current_season,
                "features": feature_names,
                "games": feature_vectors,
                "total_features": _total_features,
                "total_vectors": total_feature_vectors,
            },
            f,
            indent=2,
        )
    with open("predictions/meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "games": len(prediction_rows),
                "season": current_season,
                "week": int(prediction_rows[0]["week"]) if prediction_rows else None,
            },
            f,
            indent=2,
        )
    print(f"Wrote predictions/upcoming_games.json ({len(prediction_rows)} games)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Upcoming prediction error: {exc}")
        raise
    sys.exit(0)