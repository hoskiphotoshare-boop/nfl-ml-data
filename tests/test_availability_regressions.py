"""Regressions for availability/records defects found in the 2026-11-29 audit.

Each test pins a specific bug that produced wrong live predictions:

* injury status was dropped when ``report_status`` was null (the QB-out hole);
* record features lagged one week at train time and were nulled in week 1;
* model selection could flip class on a single season.

The records test builds a small synthetic schedule so it does not depend on the
current season, and the injury test uses the shared resolver directly.
"""

from __future__ import annotations

import os
import sys

import polars as pl
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from add_match_context import add_record_features, derive_status  # noqa: E402


def _schedule():
    """Two teams, three weeks, deterministic results."""
    return pl.DataFrame(
        {
            "season": [2026, 2026, 2026],
            "week": [1, 2, 3],
            "home_team": ["AAA", "BBB", "AAA"],
            "away_team": ["BBB", "AAA", "BBB"],
            "home_score": [20, 10, 30],
            "away_score": [10, 24, 27],
        }
    )


def test_records_are_pre_game_for_the_same_week():
    """A week-2 game must see week 1's result, not week 0's."""
    out = add_record_features(_schedule()).sort("week")

    week1 = out.filter(pl.col("week") == 1)
    week2 = out.filter(pl.col("week") == 2)
    week3 = out.filter(pl.col("week") == 3)

    # Week 1 has no history: neutral 0.5, not a null filled to 0.0.
    assert week1["home_prior_games"][0] == 0
    assert week1["home_win_pct"][0] == 0.5
    assert week1["home_diff_pg"][0] == 0.0

    # Week 2 sees exactly one prior game (AAA beat BBB by 10).
    assert week2["home_prior_games"][0] == 1
    assert week2["home_win_pct"][0] == 0.0  # BBB lost week 1
    assert week2["away_win_pct"][0] == 1.0  # AAA won week 1

    # Week 3 sees two prior games for both sides.
    assert week3["home_prior_games"][0] == 2
    assert week3["away_prior_games"][0] == 2


@pytest.mark.parametrize(
    "report,practice,expected",
    [
        ("Out", "Full Participation in Practice", "out"),
        ("Doubtful", None, "doubtful"),
        ("Questionable", None, "questionable"),
        (None, "Did Not Participate In Practice", "out"),
        (None, "Limited Participation in Practice", "questionable"),
        (None, "Full Participation in Practice", None),
        (None, None, None),
        ("", "Did Not Participate In Practice", "out"),
    ],
)
def test_injury_status_falls_back_to_practice(report, practice, expected):
    """A null report must not read as healthy when practice says otherwise."""
    assert derive_status(report, practice) == expected


def test_spread_edge_uses_a_single_sign_convention():
    """model_spread is a home margin; the book spread is its negation."""
    from compare_market import home_margin_edge

    # Model: home +0.2. Book: home +1.5 (home is the underdog).
    # Model therefore likes the home side by 1.7 points.
    assert home_margin_edge(0.2, 1.5) == pytest.approx(1.7)
    # Model: home -6.9. Book: home +13.0 -> model likes home by 6.1.
    assert home_margin_edge(-6.9, 13.0) == pytest.approx(6.1)
    # Agreement in different conventions is a zero edge, not a double count.
    assert home_margin_edge(-7.0, 7.0) == pytest.approx(0.0)
    assert home_margin_edge(None, 3.0) is None
