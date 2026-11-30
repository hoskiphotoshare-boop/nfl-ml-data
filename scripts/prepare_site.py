#!/usr/bin/env python3
"""Assemble the static Pages artifact before a deploy.

`frontend/data/` is gitignored, so a manual `wrangler pages deploy` after a
pipeline run can silently ship stale JSON unless it is refreshed first. This
script mirrors the current predictions/reports, regenerates the team pages and
fails if the artifact is incomplete or the mirrored meta is stale.

Usage:
    .venv/bin/python scripts/prepare_site.py
    npx wrangler pages deploy frontend --project-name nfl-ml-data --commit-dirty=true
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"


def mirror(source: Path, target: Path) -> int:
    target.mkdir(parents=True, exist_ok=True)
    files = sorted(source.glob("*.json"))
    keep = {path.name for path in files}
    # Prune first: a report/prediction deleted upstream would otherwise stay
    # deployed forever because a plain copy never removes orphans.
    for stale in target.glob("*.json"):
        if stale.name not in keep:
            stale.unlink()
    for path in files:
        shutil.copy2(path, target / path.name)
    return len(files)


def _timestamp(payload: dict) -> datetime | None:
    raw = payload.get("generated_at") or payload.get("odds_fetched_at")
    if not raw:
        return None
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None


def main() -> None:
    predictions = mirror(ROOT / "predictions", FRONTEND / "data" / "predictions")
    reports = mirror(ROOT / "reports", FRONTEND / "data" / "reports")

    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_team_pages.py")],
        cwd=ROOT,
        check=True,
    )

    source_meta = json.loads((ROOT / "predictions" / "meta.json").read_text())
    mirror_meta = json.loads(
        (FRONTEND / "data" / "predictions" / "meta.json").read_text()
    )
    if source_meta.get("generated_at") != mirror_meta.get("generated_at"):
        raise SystemExit(
            "frontend/data/predictions/meta.json is stale: "
            f"{mirror_meta.get('generated_at')} != {source_meta.get('generated_at')}"
        )

    # A mirror can match the source and still be ancient if the inference step
    # was skipped. Refuse to publish a board built more than a day ago.
    generated = source_meta.get("generated_at")
    if generated:
        try:
            age = datetime.now(timezone.utc) - datetime.fromisoformat(generated)
        except ValueError:
            age = None
        if age is not None and age > timedelta(hours=24):
            raise SystemExit(
                f"predictions/meta.json is {age.total_seconds() / 3600:.1f}h old; "
                "run scripts/predict_upcoming.py before deploying"
            )

    players = json.loads(
        (FRONTEND / "data" / "predictions" / "players_week.json").read_text()
    )
    with_game = sum(1 for player in players if player.get("game_id"))
    if players and with_game == 0:
        raise SystemExit(
            "players_week.json has no game_id values; run "
            "scripts/add_player_matchups.py before deploying"
        )

    # Every published player must belong to the season being served. A
    # regression like the retired-player board (2022 rows under a 2026 stamp)
    # would otherwise pass every other check.
    meta_season = source_meta.get("season")
    wrong_season = [
        player.get("name")
        for player in players
        if meta_season is not None
        and player.get("season") is not None
        and player.get("season") != meta_season
    ]
    if wrong_season:
        raise SystemExit(
            f"players_week.json has {len(wrong_season)} players outside season "
            f"{meta_season} (e.g. {wrong_season[:5]}); rerun train_player_models.py"
        )

    # Artifact stamp check. Steps are allowed to be best-effort so one optional
    # report cannot fail the whole run, but silently deploying yesterday's copy
    # is not acceptable: each published report must have been rebuilt alongside
    # the predictions it describes.
    built = _timestamp(source_meta)
    if built is not None:
        tolerance = timedelta(hours=3)
        required = {
            "game_context.json": FRONTEND / "data" / "reports" / "game_context.json",
            "model_explanations.json": FRONTEND / "data" / "reports" / "model_explanations.json",
            "model_health.json": FRONTEND / "data" / "reports" / "model_health.json",
            "model_scorecard.json": FRONTEND / "data" / "reports" / "model_scorecard.json",
        }
        stale = {}
        for name, path in required.items():
            if not path.exists():
                stale[name] = "missing"
                continue
            stamp = _timestamp(json.loads(path.read_text()))
            if stamp is None or stamp < built - tolerance:
                stale[name] = None if stamp is None else stamp.isoformat()
        if stale:
            raise SystemExit(
                "published reports are older than predictions/meta.json "
                f"({source_meta.get('generated_at')}): {stale}"
            )

    context_path = FRONTEND / "data" / "reports" / "game_context.json"
    if not context_path.exists():
        raise SystemExit(
            "reports/game_context.json is missing; run scripts/build_game_context.py"
        )
    context = json.loads(context_path.read_text())
    if with_game and not (context.get("games") or {}):
        raise SystemExit(
            "game_context.json has no current-week games; run "
            "scripts/build_game_context.py"
        )

    pages = sorted((FRONTEND / "teams").glob("*.html"))
    if len(pages) < 33:
        raise SystemExit(f"only {len(pages)} team pages generated; expected at least 33")

    sitemap = (FRONTEND / "sitemap.xml").read_text()
    urls = sitemap.count("<loc>")
    if urls < 34:
        raise SystemExit(f"sitemap has {urls} URLs; expected at least 34")

    print(
        f"Prepared frontend: {predictions} prediction files, {reports} reports, "
        f"{len(pages)} team pages, {urls} sitemap URLs; "
        f"meta {source_meta.get('generated_at')}"
    )


if __name__ == "__main__":
    main()
