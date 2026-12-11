import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from weather_policy import THRESHOLDS, is_indoor, is_severe, is_wet, severity


def test_severe_thresholds_are_real_playing_conditions():
    assert is_severe({"gust": 30})
    assert is_severe({"wind": 20})
    assert is_severe({"snow": 0.1})
    assert is_severe({"temp": 20})
    assert not is_severe({"gust": 29, "wind": 19, "snow": 0, "temp": 21, "precip": 49})


def test_precipitation_chance_is_a_watch_not_severe():
    """A chance of rain alone must never suppress a total.

    The PIT@JAX shape: 56% precipitation, 0.2 mm forecast, 64°F, calm. Calling
    that "severe" zeroed a 24-point Over edge for no reason.
    """
    verdict = severity({"roof": "outdoors", "temp": 64.2, "wind": 2.1, "gust": 6, "precip": 56})
    assert verdict["severe"] is False
    assert verdict["reasons"] == []
    assert verdict["wet"] is True
    assert any("precipitation" in reason for reason in verdict["wet_reasons"])
    assert is_wet({"precip": 56})
    assert not is_severe({"precip": 56})


def test_rain_on_top_of_wind_is_severe_through_the_wind_only():
    verdict = severity({"roof": "outdoors", "wind": 24, "precip": 70})
    assert verdict["severe"] is True
    assert any("wind" in reason for reason in verdict["reasons"])
    assert verdict["wet"] is True


def test_indoor_is_exempt():
    assert is_indoor("dome")
    assert is_indoor("closed")
    assert is_indoor("indoor")
    assert not is_indoor("outdoors")
    assert not is_severe({"roof": "dome", "gust": 50, "snow": 5})
    assert not is_severe({"roof": "closed", "wind": 40})
    assert not is_wet({"roof": "dome", "precip": 90})


def test_severity_returns_reasons():
    result = severity({"roof": "outdoors", "wind": 22, "temp": 18, "precip": 60})
    assert result["severe"] is True
    assert result["indoor"] is False
    assert any("wind" in reason for reason in result["reasons"])
    assert any("°F" in reason for reason in result["reasons"])
    assert any("precipitation" in reason for reason in result["wet_reasons"])


def test_thresholds_are_documented_values():
    assert THRESHOLDS["wind_mph"] == 20.0
    assert THRESHOLDS["gust_mph"] == 30.0
    assert THRESHOLDS["temp_f"] == 20.0
    assert THRESHOLDS["precip_prob"] == 50.0


def test_compare_market_uses_shared_policy():
    import compare_market

    assert compare_market.weather_severe({"wind": 20}) is True
    assert compare_market.weather_severe({"temp": 20}) is True
    assert compare_market.weather_severe({"precip": 50}) is False
    assert compare_market.weather_severe({"roof": "dome", "wind": 40}) is False
    assert compare_market.weather_severe({"wind": 19, "temp": 21, "precip": 49}) is False
