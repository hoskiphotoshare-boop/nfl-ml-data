import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from monitor_momentum import summarize_entries


def _entry(position, base, delta, actual, week=13):
    return {
        "position": position,
        "week": week,
        "base_prediction": base,
        "momentum_delta": delta,
        "actual": actual,
    }


def test_summarize_reports_base_and_momentum_metrics():
    rows = [
        _entry("QB", 20.0, 1.0, 22.0),
        _entry("QB", 18.0, -1.0, 18.0),
        _entry("WR", 10.0, 0.5, 11.0),
    ]
    report = summarize_entries(rows)
    assert report["graded"] == 3
    assert report["by_position"]["QB"]["n"] == 2
    assert report["by_position"]["QB"]["mae_base"] == 1.0
    assert report["by_position"]["QB"]["mae_momentum"] == 1.0
    assert report["by_position"]["WR"]["delta_mae"] == -0.5


def test_small_sample_is_monitor_only():
    report = summarize_entries([_entry("QB", 20.0, 1.0, 21.0)])
    assert report["status"] == "monitor_only"
    assert report["flags"] == []


def test_drift_flag_needs_enough_rows():
    rows = [_entry("QB", 20.0, 2.0, 20.0) for _ in range(20)]
    report = summarize_entries(rows)
    assert report["status"] == "evaluated"
    assert any(flag["reason"] == "mae_worse" for flag in report["flags"])
