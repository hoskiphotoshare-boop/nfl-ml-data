import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from datetime import datetime, timezone

from predict_upcoming import kickoff_utc


def test_kickoff_utc_uses_eastern_time():
    got = kickoff_utc("2026-11-26", "13:00")
    assert got == datetime(2026, 11, 26, 18, 0, tzinfo=timezone.utc)


def test_kickoff_utc_handles_missing_time():
    got = kickoff_utc("2026-11-26", None)
    assert got.hour == 5  # 00:00 ET is 05:00 UTC in November


def test_kickoff_utc_rejects_bad_date():
    assert kickoff_utc("not-a-date", "13:00") is None


def test_merge_weather_prefers_the_forecast_that_was_priced():
    from datetime import datetime, timedelta, timezone

    from predict_upcoming import merge_weather

    now = datetime.now(timezone.utc)
    previous = {
        "temp": 33.5,
        "wind": 13.8,
        "gust": 40.5,
        "snow": 2.9,
        "weather_fetched_at": (now - timedelta(days=2)).isoformat(),
    }

    # No forecast this run: keep the last published values but flag them.
    merged = merge_weather({"temp": None, "wind": None}, previous)
    assert merged["temp"] == 33.5
    assert merged["gust"] == 40.5
    assert merged["snow"] == 2.9
    assert merged["weather_stale"] is True

    # Recent fallback is not flagged stale.
    recent = merge_weather({}, {**previous, "weather_fetched_at": now.isoformat()})
    assert recent["weather_stale"] is False

    # A fresh forecast wins outright and is stamped now, so the card shows
    # exactly the conditions the total model priced.
    fresh = merge_weather(
        {}, previous, {"temp": 40.0, "wind": 8.0, "gust": 22.0, "snow": 0.0}
    )
    assert fresh["temp"] == 40.0
    assert fresh["wind"] == 8.0
    assert fresh["gust"] == 22.0
    assert fresh["weather_stale"] is False
    assert fresh["weather_fetched_at"] != previous["weather_fetched_at"]
