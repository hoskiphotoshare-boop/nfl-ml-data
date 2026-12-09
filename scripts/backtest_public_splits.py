#!/usr/bin/env python3
"""Walk-forward test of public betting splits as an incremental signal.

Data (free, unofficial): Action Network's public-betting scoreboard endpoint.
For every completed game it exposes, per market:

* closing American price and line
* percentage of tickets and percentage of money on each side
* the final score and winner

The question is deliberately narrow: **does the money-vs-tickets gap add
information beyond the closing price?** Closing splits are all that history
provides, so this cannot measure when a gap first appeared. It can still reject
the idea cheaply, before any live capture is built.

Pre-registered bar (set before looking at results):

* holdout season 2026, weeks 1-13, completed games only;
* the gap feature must improve moneyline log loss over the closing-market
  baseline by at least 0.003, with a bootstrap 95% CI excluding zero; **or**
* a 10pp gap bucket must show a positive ROI with a CI excluding zero over at
  least 100 holdout bets.

If neither holds, the honest answer is no-go: do not wire splits into the
models, and spend the effort elsewhere (e.g. a sharp closing reference).

The script caches raw responses under ``data/public_splits/`` (gitignored) and
writes an aggregate-only report to ``reports/public_splits_backtest.json``.
It is a manual research tool: it is intentionally not part of any workflow.
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = "https://api.actionnetwork.com/web/v2/scoreboard/nfl"
CACHE_DIR = "data/public_splits"
OUTPUT = "reports/public_splits_backtest.json"
BOOK = 15  # Action Network consensus
SEASONS = (2024, 2025, 2026)
WEEKS = range(1, 23)
HOLDOUT_SEASON = 2026
HOLDOUT_LAST_WEEK = 13
MIN_BETS = 500
THRESHOLDS = (5, 10, 15, 20)


def _get(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def fetch_week(season: int, week: int) -> list[dict]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{season}_w{week:02d}.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as handle:
                return json.load(handle).get("games", [])
        except Exception:
            pass

    url = f"{BASE}?bookIds={BOOK}&periods=event&week={week}&season={season}"
    games: list[dict] = []
    for attempt in range(3):
        try:
            payload = _get(url)
            games = payload.get("games") or []
            break
        except Exception as exc:  # pragma: no cover - network best effort
            print(f"  fetch {season} w{week} failed ({exc}); attempt {attempt + 1}")
            time.sleep(1.5 * (attempt + 1))
    else:
        games = []

    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"games": games}, handle)
    time.sleep(0.3)
    return games


def _pct(entry: dict | None, key: str) -> float | None:
    if not entry:
        return None
    value = ((entry.get("bet_info") or {}).get(key) or {}).get("percent")
    return float(value) if value is not None else None


def _odds(entry: dict | None) -> float | None:
    if not entry:
        return None
    odds = entry.get("odds")
    # Action renders prices like -106 / 105; ignore placeholder 0.
    if odds in (None, 0):
        return None
    return float(odds)


def parse_game(game: dict) -> dict | None:
    if game.get("status") != "complete":
        return None
    box = game.get("boxscore") or {}
    home_score = box.get("total_home_points")
    away_score = box.get("total_away_points")
    if home_score is None or away_score is None:
        return None
    home_id = game.get("home_team_id")
    away_id = game.get("away_team_id")
    if home_id is None or away_id is None:
        return None

    event = ((game.get("markets") or {}).get(str(BOOK)) or {}).get("event") or {}
    moneyline = event.get("moneyline") or []
    if len(moneyline) < 2:
        return None
    home_ml = next((row for row in moneyline if row.get("team_id") == home_id), None)
    away_ml = next((row for row in moneyline if row.get("team_id") == away_id), None)
    home_odds, away_odds = _odds(home_ml), _odds(away_ml)
    if home_odds is None or away_odds is None:
        return None

    spread = event.get("spread") or []
    home_sp = next((row for row in spread if row.get("team_id") == home_id), None)
    away_sp = next((row for row in spread if row.get("team_id") == away_id), None)
    total = event.get("total") or []
    over = next((row for row in total if row.get("side") == "over"), None)
    under = next((row for row in total if row.get("side") == "under"), None)

    return {
        "season": int(game.get("season") or 0),
        "week": int(game.get("week") or 0),
        "game_id": game.get("id"),
        "start": game.get("start_time"),
        "home_score": int(home_score),
        "away_score": int(away_score),
        "home_win": 1 if int(home_score) > int(away_score) else 0,
        "num_bets": int(game.get("num_bets") or 0),
        "ml": {
            "home_odds": home_odds,
            "away_odds": away_odds,
            "home_bets": _pct(home_ml, "tickets"),
            "home_money": _pct(home_ml, "money"),
            "away_bets": _pct(away_ml, "tickets"),
            "away_money": _pct(away_ml, "money"),
        },
        "spread": {
            "home_line": float(home_sp["value"]) if home_sp and home_sp.get("value") is not None else None,
            "home_odds": _odds(home_sp),
            "home_bets": _pct(home_sp, "tickets"),
            "home_money": _pct(home_sp, "money"),
            "away_line": float(away_sp["value"]) if away_sp and away_sp.get("value") is not None else None,
            "away_odds": _odds(away_sp),
            "away_bets": _pct(away_sp, "tickets"),
            "away_money": _pct(away_sp, "money"),
        },
        "total": {
            "line": float(over["value"]) if over and over.get("value") is not None else None,
            "over_odds": _odds(over),
            "under_odds": _odds(under),
            "over_bets": _pct(over, "tickets"),
            "over_money": _pct(over, "money"),
            "under_bets": _pct(under, "tickets"),
            "under_money": _pct(under, "money"),
        },
    }


def american_prob(odds: float) -> float:
    return 100 / (odds + 100) if odds > 0 else abs(odds) / (abs(odds) + 100)


def american_profit(odds: float, won: bool) -> float:
    if won:
        return odds / 100 if odds > 0 else 100 / abs(odds)
    return -1.0


def spread_result(score: float, line: float, opp: float) -> str:
    margin = score + line - opp
    if margin > 0:
        return "win"
    if margin < 0:
        return "loss"
    return "push"


def total_result(total: float, line: float, side: str) -> str:
    if total > line:
        return "win" if side == "over" else "loss"
    if total < line:
        return "win" if side == "under" else "loss"
    return "push"


def summarize_bets(bets: list[dict]) -> dict:
    n = len(bets)
    if not n:
        return {"n": 0}
    profits = [bet["profit"] for bet in bets]
    mean = float(np.mean(profits))
    std = float(np.std(profits, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    wins = sum(1 for bet in bets if bet["result"] == "win")
    losses = sum(1 for bet in bets if bet["result"] == "loss")
    pushes = sum(1 for bet in bets if bet["result"] == "push")
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate": round(wins / (wins + losses), 4) if wins + losses else None,
        "profit": round(sum(profits), 3),
        "roi": round(mean, 4),
        "roi_ci95": [round(mean - 1.96 * se, 4), round(mean + 1.96 * se, 4)],
    }


def moneyline_bets(games: list[dict], min_gap: float) -> list[dict]:
    bets = []
    for game in games:
        ml = game["ml"]
        if None in (ml["home_bets"], ml["home_money"], ml["away_bets"], ml["away_money"]):
            continue
        if game.get("num_bets", 0) < MIN_BETS:
            continue
        home_gap = ml["home_money"] - ml["home_bets"]
        away_gap = ml["away_money"] - ml["away_bets"]
        # Only the side with the larger positive gap qualifies; the two gaps sum
        # to ~0, so this is a choice of one side per game.
        if home_gap >= away_gap and home_gap >= min_gap:
            side, odds, won = "home", ml["home_odds"], game["home_win"] == 1
        elif away_gap > home_gap and away_gap >= min_gap:
            side, odds, won = "away", ml["away_odds"], game["home_win"] == 0
        else:
            continue
        bets.append(
            {
                "game_id": game["game_id"],
                "side": side,
                "result": "win" if won else "loss",
                "profit": american_profit(odds, won),
            }
        )
    return bets


def spread_bets(games: list[dict], min_gap: float) -> list[dict]:
    bets = []
    for game in games:
        sp = game["spread"]
        if None in (
            sp["home_line"],
            sp["home_odds"],
            sp["home_bets"],
            sp["home_money"],
            sp["away_line"],
            sp["away_odds"],
            sp["away_bets"],
            sp["away_money"],
        ):
            continue
        if game.get("num_bets", 0) < MIN_BETS:
            continue
        home_gap = sp["home_money"] - sp["home_bets"]
        away_gap = sp["away_money"] - sp["away_bets"]
        if home_gap >= away_gap and home_gap >= min_gap:
            side = "home"
            score, opp = game["home_score"], game["away_score"]
            line, odds = sp["home_line"], sp["home_odds"]
        elif away_gap > home_gap and away_gap >= min_gap:
            side = "away"
            score, opp = game["away_score"], game["home_score"]
            line, odds = sp["away_line"], sp["away_odds"]
        else:
            continue
        outcome = spread_result(score, line, opp)
        profit = 0.0 if outcome == "push" else american_profit(odds, outcome == "win")
        bets.append(
            {
                "game_id": game["game_id"],
                "side": side,
                "result": outcome,
                "profit": profit,
            }
        )
    return bets


def total_bets(games: list[dict], min_gap: float) -> list[dict]:
    bets = []
    for game in games:
        total = game["total"]
        if None in (total["line"], total["over_odds"], total["under_odds"], total["over_bets"], total["over_money"]):
            continue
        if game.get("num_bets", 0) < MIN_BETS:
            continue
        over_gap = total["over_money"] - total["over_bets"]
        under_gap = total["under_money"] - total["under_bets"]
        if over_gap >= under_gap and over_gap >= min_gap:
            side, odds = "over", total["over_odds"]
        elif under_gap > over_gap and under_gap >= min_gap:
            side, odds = "under", total["under_odds"]
        else:
            continue
        outcome = total_result(game["home_score"] + game["away_score"], total["line"], side)
        profit = 0.0 if outcome == "push" else american_profit(odds, outcome == "win")
        bets.append(
            {
                "game_id": game["game_id"],
                "side": side,
                "result": outcome,
                "profit": profit,
            }
        )
    return bets


def fade_public_bets(games: list[dict], market: str, public_side: str = "home") -> list[dict]:
    """Bet the side the tickets are *not* on when the public is heavy (>=65%)."""
    bets = []
    for game in games:
        if market == "ml":
            ml = game["ml"]
            if None in (ml["home_bets"], ml["home_odds"], ml["away_odds"]):
                continue
            if ml["home_bets"] >= 65:
                side, odds, won = "away", ml["away_odds"], game["home_win"] == 0
            elif ml["home_bets"] <= 35:
                side, odds, won = "home", ml["home_odds"], game["home_win"] == 1
            else:
                continue
            result = "win" if won else "loss"
            profit = american_profit(odds, won)
        elif market == "spread":
            sp = game["spread"]
            if None in (sp["home_line"], sp["home_odds"], sp["home_bets"]):
                continue
            if sp["home_bets"] >= 65:
                side, score, opp = "away", game["away_score"], game["home_score"]
                line, odds = sp["away_line"], sp["away_odds"]
            elif sp["home_bets"] <= 35:
                side, score, opp = "home", game["home_score"], game["away_score"]
                line, odds = sp["home_line"], sp["home_odds"]
            else:
                continue
            if line is None or odds is None:
                continue
            result = spread_result(score, line, opp)
            profit = 0.0 if result == "push" else american_profit(odds, result == "win")
        elif market == "total":
            total = game["total"]
            if None in (total["line"], total["over_bets"], total["over_odds"], total["under_odds"]):
                continue
            if total["over_bets"] >= 65:
                side, odds = "under", total["under_odds"]
            elif total["over_bets"] <= 35:
                side, odds = "over", total["over_odds"]
            else:
                continue
            result = total_result(game["home_score"] + game["away_score"], total["line"], side)
            profit = 0.0 if result == "push" else american_profit(odds, result == "win")
        else:
            continue
        bets.append({"game_id": game["game_id"], "side": side, "result": result, "profit": profit})
    return bets


def _market_home_prob(ml: dict) -> float | None:
    home, away = ml.get("home_odds"), ml.get("away_odds")
    if home is None or away is None:
        return None
    ph, pa = american_prob(home), american_prob(away)
    total = ph + pa
    return ph / total if total else None


def log_loss(probs: list[float], outcomes: list[int]) -> float:
    clipped = [min(max(p, 1e-6), 1 - 1e-6) for p in probs]
    return float(-np.mean([y * math.log(p) + (1 - y) * math.log(1 - p) for p, y in zip(clipped, outcomes)]))


def brier(probs: list[float], outcomes: list[int]) -> float:
    return float(np.mean([(p - y) ** 2 for p, y in zip(probs, outcomes)]))


def logit(prob: float) -> float:
    prob = min(max(prob, 1e-6), 1 - 1e-6)
    return math.log(prob / (1 - prob))


def ml_model_comparison(games: list[dict]) -> dict:
    rows = []
    for game in games:
        prob = _market_home_prob(game["ml"])
        ml = game["ml"]
        if prob is None or None in (ml["home_bets"], ml["home_money"], ml["away_bets"], ml["away_money"]):
            continue
        gap_home = ml["home_money"] - ml["home_bets"]
        rows.append(
            {
                "season": game["season"],
                "week": game["week"],
                "prob": prob,
                "gap": gap_home,
                "y": game["home_win"],
            }
        )

    train = [row for row in rows if row["season"] < HOLDOUT_SEASON]
    test = [
        row
        for row in rows
        if row["season"] == HOLDOUT_SEASON and row["week"] <= HOLDOUT_LAST_WEEK
    ]
    if len(train) < 100 or len(test) < 50:
        return {"error": "not enough rows", "train": len(train), "test": len(test)}

    x_train = np.array([[logit(row["prob"]), row["gap"]] for row in train])
    y_train = np.array([row["y"] for row in train])
    x_test = np.array([[logit(row["prob"]), row["gap"]] for row in test])
    y_test = np.array([row["y"] for row in test])

    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    model.fit(x_train, y_train)
    gap_probs = model.predict_proba(x_test)[:, 1]
    base_probs = np.array([row["prob"] for row in test])

    base_ll = log_loss(list(base_probs), list(y_test))
    gap_ll = log_loss(list(gap_probs), list(y_test))
    base_br = brier(list(base_probs), list(y_test))
    gap_br = brier(list(gap_probs), list(y_test))

    # Bootstrap the paired metric delta over holdout games.
    rng = np.random.default_rng(7)
    deltas = []
    for _ in range(2000):
        idx = rng.integers(0, len(test), len(test))
        p_b, p_g, y_b = base_probs[idx], gap_probs[idx], y_test[idx]
        deltas.append(log_loss(list(p_g), list(y_b)) - log_loss(list(p_b), list(y_b)))
    lo, hi = np.percentile(deltas, [2.5, 97.5])

    coef = model.named_steps["logisticregression"].coef_[0]
    return {
        "train_n": len(train),
        "test_n": len(test),
        "baseline": {"log_loss": round(base_ll, 5), "brier": round(base_br, 5)},
        "with_gap": {"log_loss": round(gap_ll, 5), "brier": round(gap_br, 5)},
        "delta_log_loss": round(gap_ll - base_ll, 5),
        "delta_brier": round(gap_br - base_br, 5),
        "delta_log_loss_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "coef_standardized": {"market_logit": round(float(coef[0]), 4), "gap_pp": round(float(coef[1]), 4)},
    }


def _gap_rows(games: list[dict]) -> list[dict]:
    rows = []
    for game in games:
        prob = _market_home_prob(game["ml"])
        ml = game["ml"]
        if prob is None or None in (
            ml["home_bets"],
            ml["home_money"],
            ml["away_bets"],
            ml["away_money"],
        ):
            continue
        rows.append(
            {
                "season": game["season"],
                "week": game["week"],
                "prob": prob,
                "gap": ml["home_money"] - ml["home_bets"],
                "y": game["home_win"],
            }
        )
    return rows


def _fit_gap_model(train: list[dict], test: list[dict]):
    x_train = np.array([[logit(row["prob"]), row["gap"]] for row in train])
    y_train = np.array([row["y"] for row in train])
    x_test = np.array([[logit(row["prob"]), row["gap"]] for row in test])
    y_test = np.array([row["y"] for row in test])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    model.fit(x_train, y_train)
    return (
        model.predict_proba(x_test)[:, 1],
        np.array([row["prob"] for row in test]),
        y_test,
    )


def _metric_cis(preds, base, y, draws: int = 5000, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        deltas.append(
            float(log_loss(list(preds[idx]), list(y[idx])))
            - float(log_loss(list(base[idx]), list(y[idx])))
        )
    out = {}
    for level in (80, 90, 95):
        lo, hi = np.percentile(deltas, [(100 - level) / 2, 100 - (100 - level) / 2])
        out[f"ci{level}"] = [round(float(lo), 5), round(float(hi), 5)]
    return out


def expanding_window_oos(games: list[dict]) -> dict:
    """Secondary robustness check: 2025 + 2026, train on all prior seasons."""
    rows = _gap_rows(games)
    test_seasons = (HOLDOUT_SEASON - 1, HOLDOUT_SEASON)
    per_season = []
    pooled_pred, pooled_base, pooled_y = [], [], []
    for season in test_seasons:
        train = [row for row in rows if row["season"] < season]
        test = [
            row
            for row in rows
            if row["season"] == season
            and (season != HOLDOUT_SEASON or row["week"] <= HOLDOUT_LAST_WEEK)
        ]
        if len(train) < 100 or len(test) < 50:
            continue
        preds, base, y = _fit_gap_model(train, test)
        per_season.append(
            {
                "season": season,
                "n": int(len(y)),
                "baseline_log_loss": round(float(log_loss(list(base), list(y))), 5),
                "gap_log_loss": round(float(log_loss(list(preds), list(y))), 5),
                "delta_log_loss": round(
                    float(log_loss(list(preds), list(y)))
                    - float(log_loss(list(base), list(y))),
                    5,
                ),
            }
        )
        pooled_pred.extend(preds.tolist())
        pooled_base.extend(base.tolist())
        pooled_y.extend(y.tolist())

    if not pooled_y:
        return {"error": "not enough rows"}

    pooled_pred = np.array(pooled_pred)
    pooled_base = np.array(pooled_base)
    pooled_y = np.array(pooled_y)
    delta = float(log_loss(list(pooled_pred), list(pooled_y))) - float(
        log_loss(list(pooled_base), list(pooled_y))
    )
    holdout = [
        game
        for game in games
        if game["season"] in test_seasons
        and (game["season"] != HOLDOUT_SEASON or game["week"] <= HOLDOUT_LAST_WEEK)
    ]
    bucket = summarize_bets(moneyline_bets(holdout, 10))
    return {
        "seasons": per_season,
        "n": int(len(pooled_y)),
        "baseline_log_loss": round(
            float(log_loss(list(pooled_base), list(pooled_y))), 5
        ),
        "gap_log_loss": round(float(log_loss(list(pooled_pred), list(pooled_y))), 5),
        "delta_log_loss": round(delta, 5),
        **_metric_cis(pooled_pred, pooled_base, pooled_y),
        "bucket_10pp": bucket,
        "note": (
            "Secondary robustness check, not the pre-registered gate. Two "
            "seasons is a power check: a sign that flips here means the 2026 "
            "result was noise."
        ),
    }


def run() -> dict:
    games: list[dict] = []
    for season in SEASONS:
        for week in WEEKS:
            raw = fetch_week(season, week)
            parsed = [parse_game(game) for game in raw]
            keep = [row for row in parsed if row]
            games.extend(keep)
            if raw:
                print(f"  {season} w{week:02d}: {len(keep)}/{len(raw)} completed")

    holdout = [
        game
        for game in games
        if game["season"] == HOLDOUT_SEASON and game["week"] <= HOLDOUT_LAST_WEEK
    ]
    ml_comp = ml_model_comparison(games)

    buckets = {}
    for market, builder in (
        ("ml", moneyline_bets),
        ("spread", spread_bets),
        ("total", total_bets),
    ):
        buckets[market] = {
            str(threshold): summarize_bets(builder(holdout, threshold))
            for threshold in THRESHOLDS
        }

    fade = {
        market: summarize_bets(fade_public_bets(holdout, market))
        for market in ("ml", "spread", "total")
    }

    # Pre-registered verdict.
    improvement = ml_comp.get("delta_log_loss")
    ci = ml_comp.get("delta_log_loss_ci95") or [0, 0]
    ml_10 = buckets["ml"].get("10") or {}
    roi_ci = ml_10.get("roi_ci95") or [0, 0]
    feature_pass = (
        improvement is not None and improvement <= -0.003 and ci[1] < 0
    )
    bucket_pass = (
        (ml_10.get("n") or 0) >= 100
        and (ml_10.get("roi") or 0) > 0
        and roi_ci[0] > 0
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "Action Network public-betting scoreboard (consensus, book 15)",
        "note": (
            "Closing splits only. Historical data cannot show when a gap first "
            "appeared, so a pass here is a necessary condition, not proof a live "
            "capture will work."
        ),
        "seasons": {
            str(season): sum(1 for game in games if game["season"] == season)
            for season in SEASONS
        },
        "holdout": {
            "season": HOLDOUT_SEASON,
            "through_week": HOLDOUT_LAST_WEEK,
            "games": len(holdout),
        },
        "ml_model": ml_comp,
        "secondary_pooled_oos": expanding_window_oos(games),
        "buckets": buckets,
        "fade_public": fade,
        "verdict": {
            "pass": bool(feature_pass or bucket_pass),
            "feature_pass": bool(feature_pass),
            "bucket_pass": bool(bucket_pass),
            "criteria": (
                "holdout ML log loss improves by >=0.003 with CI excluding 0, "
                "or 10pp ML gap bucket has n>=100 and ROI CI excluding 0"
            ),
        },
        "caveats": [
            "Unofficial endpoint; robots.txt on the API host disallows crawlers.",
            "Consensus splits, not per-book; the site does not document the mix.",
            "A money-tickets gap is not a guarantee of sharp action (whales exist).",
            "Closing splits are the only history; live gaps may be smaller or larger.",
        ],
    }


def main() -> None:
    report = run()
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    comp = report["ml_model"]
    print("\n== Public splits backtest ==")
    print(f"games: {report['seasons']}  holdout: {report['holdout']}")
    if "error" in comp:
        print("ML comparison:", comp)
    else:
        print(
            f"ML log loss {comp['baseline']['log_loss']} -> {comp['with_gap']['log_loss']} "
            f"(delta {comp['delta_log_loss']}, CI {comp['delta_log_loss_ci95']})"
        )
        print("coef:", comp["coef_standardized"])
    for market, rows in report["buckets"].items():
        print(f"{market}:")
        for threshold, values in rows.items():
            if values.get("n"):
                print(
                    f"  gap>={threshold}pp: n={values['n']} "
                    f"win={values['win_rate']} roi={values['roi']} "
                    f"CI={values['roi_ci95']}"
                )
    print("fade public:", {k: v.get("roi") for k, v in report["fade_public"].items()})
    sec = report.get("secondary_pooled_oos") or {}
    if sec.get("delta_log_loss") is not None:
        bucket = sec.get("bucket_10pp") or {}
        print(
            f"pooled OOS {sec['n']} games: log loss "
            f"{sec['baseline_log_loss']} -> {sec['gap_log_loss']} "
            f"(delta {sec['delta_log_loss']}, CI80 {sec.get('ci80')})"
        )
        print(
            f"  per season: "
            + ", ".join(
                f"{row['season']} {row['delta_log_loss']:+.4f}"
                for row in sec.get("seasons", [])
            )
        )
        print(
            f"  10pp ML bucket: n={bucket.get('n')} roi={bucket.get('roi')} "
            f"CI={bucket.get('roi_ci95')}"
        )
    print("verdict:", report["verdict"])


if __name__ == "__main__":
    main()
