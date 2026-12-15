import json
import os
import subprocess
import sys

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import monitor_momentum as mm
from monitor_momentum import summarize_entries


def _entry(position, base, delta, actual, week=13):
    return {
        "position": position,
        "week": week,
        "base_prediction": base,
        "momentum_delta": delta,
        "actual": actual,
    }


def _player(player_id, week, base, delta):
    return {
        "player_id": player_id,
        "season": 2026,
        "week": week,
        "name": f"Player {player_id}",
        "position": "QB",
        "team": "KC",
        "game_id": f"2026_{week:02d}_KC_BUF",
        "base_prediction": base,
        "momentum_delta": delta,
        "projected_fantasy_points": base + delta,
    }


def _configure(tmp_path, monkeypatch, players, stats=None):
    (tmp_path / "players.json").write_text(json.dumps(players), encoding="utf-8")
    stats_path = tmp_path / "stats.parquet"
    if stats is not None:
        pl.DataFrame(stats).write_parquet(stats_path)
    monkeypatch.setattr(mm, "PLAYERS", str(tmp_path / "players.json"))
    monkeypatch.setattr(mm, "STATS", str(stats_path))
    monkeypatch.setattr(mm, "LEDGER", str(tmp_path / "ledger.json"))
    monkeypatch.setattr(mm, "OUTPUT", str(tmp_path / "monitor.json"))
    return tmp_path


def test_ledger_persists_and_accumulates_across_runs(tmp_path, monkeypatch):
    base = _configure(tmp_path, monkeypatch, [_player("1", 14, 19.0, 1.0)])
    mm.main()
    first = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert len(first["entries"]) == 1

    # Next run's upcoming board only has a different player; the earlier
    # player-week must survive so it can be graded after the game.
    _configure(
        tmp_path,
        monkeypatch,
        [_player("2", 15, 12.0, 0.5)],
    )
    mm.main()
    second = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert set(second["entries"]) == {"2026_14_1", "2026_15_2"}

    report = json.loads((tmp_path / "monitor.json").read_text(encoding="utf-8"))
    assert report["ledger_entries"] == 2
    assert report["all"]["graded"] == 0


def test_ledger_grades_once_weekly_stats_arrive(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch, [_player("1", 14, 19.0, 1.0)])
    mm.main()

    # Stats for week 14 land on the next run; the stored projection grades.
    _configure(
        tmp_path,
        monkeypatch,
        [],
        stats=[
            {"player_id": "1", "season": 2026, "week": 14, "fantasy_points": 21.0}
        ],
    )
    mm.main()
    ledger = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    entry = ledger["entries"]["2026_14_1"]
    assert entry["actual"] == 21.0
    report = json.loads((tmp_path / "monitor.json").read_text(encoding="utf-8"))
    assert report["all"]["graded"] == 1
    assert report["all"]["by_position"]["QB"]["n"] == 1


def test_momentum_ledger_is_committed_so_ci_keeps_history():
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "reports/momentum_live_ledger.json"],
        cwd=ROOT,
        check=False,
    )
    assert ignored.returncode != 0, (
        "reports/momentum_live_ledger.json must be committed; if it is ignored "
        "or absent, every CI run starts empty and nothing ever grades"
    )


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


def test_position_without_momentum_is_not_evaluated():
    """K has no momentum layer, so a base-vs-momentum flag would be a lie.

    K entries carry momentum_delta 0.0 on every row (momentum is not applied to
    kickers), which made ``delta_mae`` exactly 0 while the raw kicker actuals
    (all zero in the stats file) produced a phantom "-7.2 bias" flag.
    """
    rows = [_entry("K", 7.2, 0.0, 0.0) for _ in range(31)]
    rows += [_entry("QB", 20.0, 1.0, 22.0) for _ in range(21)]
    report = summarize_entries(rows)
    assert "K" not in report["by_position"]
    assert report["not_evaluated"]["K"] == {"n": 31, "reason": "momentum_not_applied"}
    assert not any(flag["position"] == "K" for flag in report["flags"])
    # The pooled comparison is about momentum, so it uses evaluated rows only.
    assert report["pooled"]["n"] == 21
    assert report["graded"] == 52
    assert report["evaluated"] == 21


def test_actuals_use_the_trained_scoring_not_raw_kicker_zeroes(tmp_path, monkeypatch):
    """Kicker points must be rebuilt from fg/pat, not read as 0.0.

    nflverse's raw ``fantasy_points`` omits kicking entirely, so grading
    against it measured a scoring mismatch for every position.
    """
    stats = [
        {
            "player_id": "k1",
            "season": 2026,
            "week": 14,
            "position": "K",
            "fantasy_points": 0.0,
            "fg_made": 3,
            "pat_made": 2,
        }
    ]
    _configure(tmp_path, monkeypatch, [], stats=stats)
    actuals = mm._actuals()
    assert actuals is not None
    row = actuals.filter(pl.col("player_id") == "k1").row(0, named=True)
    assert row["actual"] == 3 * 3.0 + 2 * 1.0


def test_script_mode_can_rebuild_scoring():
    """`python scripts/monitor_momentum.py` must still import src.features.

    Running the file as a script puts ``scripts/`` on sys.path, not the repo
    root, so the scoring helper used to fail silently and the monitor graded
    raw kicker zeroes. This runs the import exactly that way.
    """
    code = (
        "import sys; sys.path.insert(0, 'scripts'); import monitor_momentum as m; "
        "assert m.build_player_features is not None, 'scoring helper missing in script mode'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_small_sample_is_monitor_only():
    report = summarize_entries([_entry("QB", 20.0, 1.0, 21.0)])
    assert report["status"] == "monitor_only"
    assert report["flags"] == []


def test_drift_flag_needs_enough_rows():
    rows = [_entry("QB", 20.0, 2.0, 20.0) for _ in range(20)]
    report = summarize_entries(rows)
    assert report["status"] == "evaluated"
    assert any(flag["reason"] == "mae_worse" for flag in report["flags"])
