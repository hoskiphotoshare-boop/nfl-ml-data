"""Keep the local operator docs, GAS schedule and admin health congruent.

These tests run in CI. They deliberately avoid reading the generated reports:
the report contents change on every refresh, but the *structure* (the keys the
admin reads and the slots the dispatcher knows) must stay stable.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _check_ignored(path: str) -> bool:
    try:
        result = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=ROOT,
            check=False,
        )
    except Exception:
        return False
    return result.returncode == 0


def test_operator_readmes_are_local_only():
    for path in ("README.md", "gas/README.md", "worker/README.md"):
        assert _check_ignored(path), f"{path} must stay gitignored"
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.lower()
    assert "readme" not in tracked


def test_gas_readme_slots_match_code():
    readme_path = ROOT / "gas" / "README.md"
    if not readme_path.exists():
        # The operator README is local-only; CI checks the code side only.
        return
    code = (ROOT / "gas" / "Code.gs").read_text(encoding="utf-8")
    readme = readme_path.read_text(encoding="utf-8")
    code_slots = set(re.findall(r'id:\s*"([^"]+)"', code))
    readme_slots = set(re.findall(r"^\|\s*`([^`]+)`\s*\|", readme, re.MULTILINE))
    assert code_slots, "no dispatch slots found in Code.gs"
    assert code_slots == readme_slots, (
        f"GAS slot drift: only in Code.gs {sorted(code_slots - readme_slots)}, "
        f"only in README {sorted(readme_slots - code_slots)}"
    )


def test_public_frontend_does_not_reference_github():
    offenders = []
    for path in (ROOT / "frontend").rglob("*"):
        if not path.is_file():
            continue
        if any(part in {"data", "teams"} for part in path.parts):
            continue
        if path.suffix.lower() not in {".html", ".js", ".json", ".webmanifest", ".css"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        if re.search(r"github", text, re.IGNORECASE):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"public frontend references GitHub: {offenders}"


def test_admin_surfaces_movement_gate():
    admin = (ROOT / "frontend" / "admin-app.js").read_text(encoding="utf-8")
    gate = (ROOT / "scripts" / "evaluate_movement_ledger.py").read_text(encoding="utf-8")
    # The admin must read the mechanical verdict and its CI, not just the point
    # estimates, otherwise the card can look promising on a tiny sample.
    assert "movementEval.gate" in admin
    assert "ci80" in admin
    for verdict in ("promote", "hold", "insufficient_sample"):
        assert verdict in gate
    for rule in ("MIN_GRADED", "TOTAL_MAE_TOLERANCE", "paired bootstrap"):
        assert rule in gate, f"gate lost its pre-registered rule: {rule}"
    readme_path = ROOT / "README.md"
    if not readme_path.exists():
        # The operator README is local-only; CI checks the code side only.
        return
    readme = readme_path.read_text(encoding="utf-8")
    assert "insufficient_sample" in readme and "0.25" in readme


def test_health_report_and_admin_share_new_cards():
    health = (ROOT / "scripts" / "build_health_report.py").read_text(encoding="utf-8")
    admin = (ROOT / "frontend" / "admin-app.js").read_text(encoding="utf-8")
    for key in ("player_weather", "weather_total_gate", "movement_ledger", "participation"):
        assert f'"{key}"' in health, f"health report is missing {key}"
    for title in ("Player weather", "Weather total gate", "Movement ledger", "Route participation"):
        assert f'card("{title}"' in admin, f"admin is missing the {title} card"


def test_weather_policy_is_mirrored_in_frontend():
    app = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    assert "scripts/weather_policy.py" in app
    # The frontend cannot import Python; the comment is the contract.
    assert "Keep these thresholds in sync" in app
    for key in ("wind", "gust", "temp", "precip"):
        assert f"  {key}: " in app, f"frontend weather mirror is missing {key}"
    # Precipitation must stay a watch: treating it as severe zeroed a real edge.
    assert "wetReasons" in app and "severeReasons" in app
    severe_body = app.split("function severeReasons", 1)[1].split("function wetReasons", 1)[0]
    assert "precip" not in severe_body, "precipitation must not be a severe reason"


def test_severe_weather_alerts_are_clickable_explainers():
    """Every amber card badge must explain what it changes, per game."""
    app = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    for explainer in (
        "explainSevereWeather",
        "explainWetWeather",
        "explainMarketMoved",
        "explainMarketAdjusted",
    ):
        assert f"function {explainer}" in app, f"missing {explainer}"
    assert "explainBadge(card, 'severe'" in app
    assert "'moved'," in app and "explainBadge(" in app
    assert "explainMarketMoved(game, market)" in app
    assert "explainBadge(card, 'adjusted'" in app
    # The explainer for each badge must say what it does to the call.
    for claim in (
        "cannot become this game",
        "falls back to it",
        "blocks an Over total",
        "Any market without a warning badge is still eligible",
    ):
        assert claim in app, f"badge explainer lost its call-impact claim: {claim}"


def test_admin_health_fields_are_published():
    """Admin must not read a health key the builder never writes.

    The "open calls moved against" line read h.calls.open_calls_moved_against
    while build_health_report only published the raw summary, so admin said
    "no open call has moved against it" while six had.
    """
    health = (ROOT / "scripts" / "build_health_report.py").read_text(encoding="utf-8")
    for key in (
        "open_calls_moved_against",
        "moved_top_market",
        "moved_top_market_fell_back",
    ):
        assert key in health, f"admin reads this health field but it is never published: {key}"


def test_score_poll_survives_a_failed_request():
    """One failed /api/scores call must not freeze the score until a reload.

    scheduleScorePoll used to return when state.scoresUnavailable was set, so
    a single 502/timeout ended the poll loop; the live card then kept whatever
    score it had.
    """
    app = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    start = app.index("function scheduleScorePoll()")
    end = app.index("function archivedMarket", start)
    block = app[start:end]
    assert "document.hidden || state.scoresUnavailable" not in block
    assert "state.scoresUnavailable ? 60000" in block


def test_open_call_movement_note_is_rendered():
    """An open call whose line moved must say so on the card, and say it is not voided."""
    app = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    assert "calls_history.json" in app
    assert "openCallNote" in app
    assert "state.openCallByGame" in app
    assert "Tracked call" in app
    assert "Not voided" in app
    assert "stays open and is graded at the final score" in app
    assert "movement.against" in app


def test_admin_health_payload_stays_in_scope():
    """The diagnostics section must not read the health payload's local ``h``.

    ``h`` is declared inside the model-health ``try`` block. Referencing it
    later threw ``ReferenceError: h is not defined`` and silently blanked the
    research diagnostics (including the participation card).
    """
    admin = (ROOT / "frontend" / "admin-app.js").read_text(encoding="utf-8")
    marker = "// Research diagnostics"
    assert marker in admin, "research diagnostics marker moved; update this test"
    diagnostics = admin.split(marker, 1)[1]
    offenders = re.findall(r"(?<![\w.])h\.", diagnostics)
    assert not offenders, (
        "diagnostics reference the out-of-scope health payload; share what it "
        "needs via a variable declared in load()"
    )


def test_frontend_javascript_parses():
    node = shutil.which("node")
    if node is None:
        return
    for path in sorted((ROOT / "frontend").glob("*.js")):
        result = subprocess.run(
            [node, "--check", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, f"{path.name} failed node --check:\n{result.stderr}"


def test_admin_player_ranges_shows_raw_and_adjusted_coverage():
    admin = (ROOT / "frontend" / "admin-app.js").read_text(encoding="utf-8")
    health = (ROOT / "scripts" / "build_health_report.py").read_text(encoding="utf-8")
    # The card must read both numbers from the health payload and explain the
    # signed offset, otherwise the admin drifts from reports/player_backtest.json.
    assert "coverage_80" in admin and "coverage_80_adj" in admin
    assert "signed pooled 0.80 offsets" in admin
    assert 'metrics.get("coverage_80")' in health
    assert 'metrics.get("coverage_80_adj")' in health


def test_generated_reports_committed_are_valid_json():
    for path in (ROOT / "reports").glob("*.json"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AssertionError(f"{path} is not valid JSON: {exc}")
