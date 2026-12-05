#!/usr/bin/env python3
"""Single source of truth for severe-weather policy.

The model, market comparison, UI copy and admin all need to agree on what
"severe" means.  Keep the thresholds here and mirror them in
``frontend/app.js`` (the frontend cannot import Python).
"""

from __future__ import annotations

from typing import Any

# Thresholds are deliberately conservative: they describe conditions where a
# model total edge should not be presented as clean.  They are not a claim that
# football cannot be played.
THRESHOLDS = {
    "wind_mph": 20.0,
    "gust_mph": 30.0,
    "snow": 0.0,  # any snow
    "temp_f": 20.0,
    "precip_prob": 50.0,
}

INDOOR_ROOFS = {"dome", "closed", "indoor"}


def _num(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def is_indoor(roof: Any) -> bool:
    return str(roof or "").strip().lower() in INDOOR_ROOFS


def severity(
    game: dict | None = None,
    *,
    roof: Any = None,
    wind: Any = None,
    gust: Any = None,
    snow: Any = None,
    temp: Any = None,
    precip: Any = None,
    **kwargs: Any,
) -> dict:
    """Return ``{"severe": bool, "reasons": [...], "indoor": bool}``.

    ``game`` may be supplied instead of individual values.  Missing roof is
    treated as outdoor, matching the historical behaviour.
    """
    source = game or {}
    roof = roof if roof is not None else source.get("roof")
    wind = wind if wind is not None else source.get("wind")
    gust = gust if gust is not None else source.get("gust")
    snow = snow if snow is not None else source.get("snow")
    temp = temp if temp is not None else source.get("temp")
    precip = precip if precip is not None else source.get("precip")

    indoor = is_indoor(roof)
    if indoor:
        return {"severe": False, "reasons": [], "indoor": True}

    reasons: list[str] = []
    wind_v = _num(wind)
    gust_v = _num(gust)
    snow_v = _num(snow)
    temp_v = _num(temp)
    precip_v = _num(precip)

    if gust_v is not None and gust_v >= THRESHOLDS["gust_mph"]:
        reasons.append(f"gusts {gust_v:g} mph")
    if wind_v is not None and wind_v >= THRESHOLDS["wind_mph"]:
        reasons.append(f"wind {wind_v:g} mph")
    if snow_v is not None and snow_v > THRESHOLDS["snow"]:
        reasons.append(f"snow {snow_v:g}")
    if temp_v is not None and temp_v <= THRESHOLDS["temp_f"]:
        reasons.append(f"{temp_v:g}°F")
    if precip_v is not None and precip_v >= THRESHOLDS["precip_prob"]:
        reasons.append(f"{precip_v:g}% precipitation")

    return {"severe": bool(reasons), "reasons": reasons, "indoor": False}


def is_severe(game: dict | None = None, **kwargs: Any) -> bool:
    return bool(severity(game, **kwargs)["severe"])
