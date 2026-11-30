#!/usr/bin/env python3
"""Generate static team pages for SEO and sharing.

Reads ``predictions/playoffs.json`` and ``predictions/upcoming_games.json`` and
writes ``frontend/teams/index.html`` (a team directory), one page per team, and
``frontend/sitemap.xml``.
"""

from __future__ import annotations

import html
import json
import os
from datetime import datetime

TEAMS = {
    "ARI": ("Cardinals", "#97233F"),
    "ATL": ("Falcons", "#A71930"),
    "BAL": ("Ravens", "#241773"),
    "BUF": ("Bills", "#00338D"),
    "CAR": ("Panthers", "#0085CA"),
    "CHI": ("Bears", "#0B162A"),
    "CIN": ("Bengals", "#FB4F14"),
    "CLE": ("Browns", "#311D00"),
    "DAL": ("Cowboys", "#041E42"),
    "DEN": ("Broncos", "#FB4F14"),
    "DET": ("Lions", "#0076B6"),
    "GB": ("Packers", "#203731"),
    "HOU": ("Texans", "#03202F"),
    "IND": ("Colts", "#002C5F"),
    "JAX": ("Jaguars", "#006778"),
    "KC": ("Chiefs", "#E31837"),
    "LA": ("Rams", "#003594"),
    "LAC": ("Chargers", "#0080C6"),
    "LV": ("Raiders", "#1F2937"),
    "MIA": ("Dolphins", "#008E97"),
    "MIN": ("Vikings", "#4F2683"),
    "NE": ("Patriots", "#002244"),
    "NO": ("Saints", "#D3BC8D"),
    "NYG": ("Giants", "#0B2265"),
    "NYJ": ("Jets", "#125740"),
    "PHI": ("Eagles", "#004C54"),
    "PIT": ("Steelers", "#FFB612"),
    "SEA": ("Seahawks", "#002244"),
    "SF": ("49ers", "#AA0000"),
    "TB": ("Buccaneers", "#D50A0A"),
    "TEN": ("Titans", "#0C2340"),
    "WAS": ("Commanders", "#5A1414"),
}


def load_json(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def decimal_suffix(prob) -> str:
    try:
        p = float(prob)
    except Exception:
        return ""
    if p <= 0 or p >= 1:
        return ""
    return f" ({1 / p:.2f})"


def pct_only(value) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except Exception:
        return "—"


def fmt_pct(value) -> str:
    try:
        p = float(value)
    except Exception:
        return "—"
    return f"{p * 100:.1f}%{decimal_suffix(p)}"


def fair_decimal(prob) -> str:
    try:
        p = float(prob)
    except Exception:
        return "—"
    if p <= 0:
        return "—"
    if p >= 1:
        return "1.00"
    return f"{1 / p:.2f}"


def luminance(hex_color: str) -> float:
    clean = hex_color.lstrip("#")
    r, g, b = (int(clean[i : i + 2], 16) / 255 for i in (0, 2, 4))
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def badge(abbr: str, small: bool = False) -> str:
    color = TEAMS.get(abbr, ("", "#334155"))[1]
    text = "#0a1020" if luminance(color) > 0.55 else "#ffffff"
    size = " sm" if small else ""
    return (
        f'<span class="team-badge{size}" style="background:{color};color:{text}">'
        f"{html.escape(abbr)}</span>"
    )


def full_name(abbr: str) -> str:
    return TEAMS.get(abbr, (abbr, ""))[0]


def kickoff(gameday, gametime) -> str:
    label = html.escape(str(gameday or "TBD"))
    try:
        label = datetime.strptime(str(gameday), "%Y-%m-%d").strftime("%a, %b %d").replace(" 0", " ")
    except Exception:
        pass
    if gametime:
        try:
            hour, minute = (int(part) for part in str(gametime).split(":")[:2])
            suffix = "PM" if hour >= 12 else "AM"
            return f"{label} · {hour % 12 or 12}:{minute:02d} {suffix} ET"
        except Exception:
            pass
    return label


def page(title: str, description: str, body: str, canonical: str, updated: str = "") -> str:
    updated_line = (
        f'<div class="foot-row"><span>Updated {html.escape(updated)}</span></div>'
        if updated
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="description" content="{html.escape(description)}" />
  <link rel="canonical" href="{html.escape(canonical)}" />
  <meta name="theme-color" content="#f3f6fb" />
  <script>
    (function () {{
      try {{
        var saved = localStorage.getItem('nfl_theme');
        document.documentElement.dataset.theme = saved === 'dark' ? 'dark' : 'light';
      }} catch (e) {{
        document.documentElement.dataset.theme = 'light';
      }}
    }})();
  </script>
  <title>{html.escape(title)}</title>
  <link rel="manifest" href="/manifest.webmanifest" />
  <link rel="icon" href="/icons/favicon.svg" type="image/svg+xml" />
  <link rel="icon" href="/icons/favicon-32.png" sizes="32x32" type="image/png" />
  <link rel="apple-touch-icon" href="/icons/apple-touch-icon.png" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-title" content="NFL ML" />
  <meta name="apple-mobile-web-app-status-bar-style" content="default" />
  <meta name="color-scheme" content="light dark" />
  <link rel="stylesheet" href="../style.css" />
</head>
<body>
  <header class="appbar">
    <div class="appbar-inner">
      <div class="brand-row">
        <div class="brand">
          <span class="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <path d="M4.5 19.5 19.5 4.5" /><path d="M7.8 4.9 19.1 16.2" /><path d="M4.9 7.8 16.2 19.1" />
            </svg>
          </span>
          <div class="brand-text">
            <h1 class="brand-title">NFL <span>ML Predictions</span></h1>
            <p class="brand-sub">Model odds · player projections · playoff chances</p>
          </div>
        </div>
        <div class="spacer"></div>
        <div class="topbar-meta">
          <a class="chip" href="/">← All games</a>
          <button id="theme-toggle" class="icon-btn" type="button" aria-label="Switch theme" title="Switch theme">
            <svg class="icon-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
              <circle cx="12" cy="12" r="4.2" />
              <path d="M12 2.5v2.2M12 19.3v2.2M4.2 4.2l1.6 1.6M18.2 18.2l1.6 1.6M2.5 12h2.2M19.3 12h2.2M4.2 19.8l1.6-1.6M18.2 5.8l1.6-1.6" />
            </svg>
            <svg class="icon-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z" />
            </svg>
          </button>
        </div>
      </div>
    </div>
  </header>
  <main>
    {body}
  </main>
  <footer>
    <div class="foot-row"><span>Model-implied probabilities · not betting advice</span></div>
    {updated_line}
    <div class="foot-row"><a href="/privacy">Privacy</a> · <span>Data: nflverse (CC-BY 4.0)</span></div>
  </footer>
  <script src="/pwa.js" defer></script>
  <script src="/analytics.js"></script>
  <script src="../theme.js"></script>
  <script src="../table-sort.js"></script>
</body>
</html>
"""


def stat(label: str, value: str, sub: str = "", cls: str = "") -> str:
    return (
        f'<div class="stat {cls}">'
        f'<div class="k">{html.escape(label)}</div>'
        f'<div class="v">{value}</div>'
        f'<div class="s">{html.escape(sub)}</div>'
        "</div>"
    )


def meter(value, cls: str = "") -> str:
    try:
        pct = max(0.0, min(1.0, float(value))) * 100
        label = f"{pct:.0f}%"
    except Exception:
        pct, label = 0.0, "—"
    suffix = decimal_suffix(value)
    dec = f'<span class="dec">{suffix}</span>' if suffix else ""
    return (
        f'<div class="meter {cls}">'
        f'<div class="track"><i style="width:{pct:.1f}%"></i></div>'
        f'<span class="val">{label}{dec}</span>'
        "</div>"
    )


SITE = "https://nfl-ml-data.pages.dev"


def updated_info(meta: dict) -> tuple[str, str]:
    stamp = meta.get("generated_at")
    try:
        dt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except Exception:
        return "", datetime.now().strftime("%Y-%m-%d")
    return dt.strftime("%b %d, %Y %H:%M UTC"), dt.date().isoformat()


def main() -> None:
    playoffs = load_json("predictions/playoffs.json", [])
    games = load_json("predictions/upcoming_games.json", [])
    meta = load_json("predictions/meta.json", {})
    if not playoffs:
        raise SystemExit(
            "No playoff predictions found; refusing to leave stale team pages deployed."
        )
    valid = {team.get("team") for team in playoffs if team.get("team") in TEAMS}
    if len(valid) != len(TEAMS):
        missing = sorted(set(TEAMS) - valid)
        raise SystemExit(
            f"playoffs.json has {len(valid)}/32 valid teams (missing {missing}); "
            "refusing to generate placeholder team pages."
        )

    out_dir = "frontend/teams"
    os.makedirs(out_dir, exist_ok=True)
    # Prune first: placeholder pages from cold-start data ("Team A.html") would
    # otherwise stay in the deploy forever because this script only overwrites
    # files it regenerates.
    for name in os.listdir(out_dir):
        if name.endswith(".html"):
            os.remove(os.path.join(out_dir, name))
    updated, lastmod = updated_info(meta)

    ordered = sorted(playoffs, key=lambda t: (t.get("super_bowl_prob") or 0), reverse=True)
    next_game: dict[str, dict] = {}
    for game in games:
        week = game.get("week") or 0
        for team in (game.get("home_team"), game.get("away_team")):
            if not team:
                continue
            current = next_game.get(team)
            key = (week, str(game.get("gameday") or ""))
            if current is None or key < (
                current.get("week") or 0,
                str(current.get("gameday") or ""),
            ):
                next_game[team] = game

    def team_card(team: dict) -> str:
        abbr = team.get("team", "")
        game = next_game.get(abbr)
        if game:
            home = game.get("home_team") == abbr
            opponent = game.get("away_team") if home else game.get("home_team")
            next_label = (
                f"Next: {'vs' if home else '@'} {html.escape(str(opponent))} · "
                f"{kickoff(game.get('gameday'), None)}"
            )
        else:
            next_label = "No remaining games"
        return (
            f'<a class="team-card" href="{html.escape(abbr)}.html">'
            f"{badge(abbr, True)}"
            f'<div><div class="nm">{html.escape(abbr)}</div>'
            f'<div class="tm">{html.escape(full_name(abbr))}</div>'
            f'<div class="next">{next_label}</div></div></a>'
        )

    groups: dict[str, list[dict]] = {"AFC": [], "NFC": [], "OTHER": []}
    for team in sorted(ordered, key=lambda item: item.get("team") or ""):
        conf = team.get("conference") or "OTHER"
        groups.setdefault(conf, []).append(team)

    sections = []
    for conf in ("AFC", "NFC", "OTHER"):
        if not groups.get(conf):
            continue
        label = conf if conf in ("AFC", "NFC") else "Other"
        cards = "".join(team_card(team) for team in groups[conf])
        sections.append(
            f'<section class="team-section"><h3>{label}</h3>'
            f'<div class="team-grid">{cards}</div></section>'
        )

    index_body = f"""
    <div class="panel-head">
      <div>
        <h2>NFL team pages</h2>
        <p>Browse all 32 teams for playoff odds, Super Bowl chances and the remaining schedule. Live league-wide rankings are on the <a href="/#playoffs">Playoffs tab</a>.</p>
      </div>
    </div>
    <div class="team-directory">{''.join(sections)}</div>
    """
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(
            page(
                "NFL Team Pages — Schedules & Playoff Odds — NFL ML Predictions",
                "Directory of all 32 NFL team pages with model playoff odds, Super Bowl chances and remaining schedules.",
                index_body,
                f"{SITE}/teams/",
                updated,
            )
        )

    for team in ordered:
        abbr = team.get("team", "")
        if not abbr:
            continue
        team_games = [g for g in games if g.get("home_team") == abbr or g.get("away_team") == abbr]
        game_rows = []
        for g in sorted(team_games, key=lambda x: (x.get("week", 0), x.get("gameday") or "")):
            home, away = g.get("home_team", ""), g.get("away_team", "")
            opponent = away if home == abbr else home
            venue = "vs" if home == abbr else "@"
            model = g.get("home_win_prob")
            win_prob = model if home == abbr else (1 - model if model is not None else None)
            game_rows.append(
                f'<tr><td class="muted-2">Wk {html.escape(str(g.get("week")))}</td>'
                f'<td><div class="player">{badge(opponent, True)}'
                f'<div><div class="nm">{venue} {html.escape(full_name(opponent))}</div>'
                f'<div class="tm">{html.escape(opponent)} · {html.escape(str(g.get("stadium") or ""))}</div></div></div></td>'
                f'<td class="hide-sm">{kickoff(g.get("gameday"), g.get("gametime"))}</td>'
                f'<td class="num">{pct_only(win_prob)}</td>'
                f'<td class="num hide-sm muted">{fair_decimal(win_prob)}</td></tr>'
            )

        body = f"""
        <div class="panel-head">
          <div>
            <div style="display:flex;align-items:center;gap:.6rem;margin-bottom:.35rem">
              {badge(abbr)}
              <h2>{html.escape(abbr)} — {html.escape(full_name(abbr))}</h2>
            </div>
            <p>{html.escape(team.get("conference") or "")} · simulated playoff, conference and Super Bowl chances plus the remaining schedule.</p>
          </div>
        </div>
        <div class="stat-row">
          {stat("Playoff chance", fmt_pct(team.get("playoff_prob")), "make the postseason", "good")}
          {stat("Conference title", fmt_pct(team.get("conference_prob")), "win the conference")}
          {stat("Super Bowl", fmt_pct(team.get("super_bowl_prob")), "win the title")}
          {stat("Fair odds", fair_decimal(team.get("super_bowl_prob")), "model-implied decimal")}
        </div>
        <div class="section-title">Remaining schedule</div>
        <div class="table-wrap"><div class="table-scroll"><table class="dtable">
          <thead><tr><th>Week</th><th>Matchup</th><th class="hide-sm">Kickoff</th>
          <th class="num">Win prob</th><th class="num hide-sm">Fair odds</th></tr></thead>
          <tbody>{''.join(game_rows) or '<tr><td colspan="5" class="muted">No remaining games</td></tr>'}</tbody>
        </table></div></div>
        """
        with open(os.path.join(out_dir, f"{abbr}.html"), "w", encoding="utf-8") as f:
            f.write(
                page(
                    f"{abbr} {full_name(abbr)} Playoff Odds & Remaining Schedule — NFL ML Predictions",
                    f"{full_name(abbr)} playoff probability, Super Bowl odds and remaining NFL schedule with model win probabilities.",
                    body,
                    f"{SITE}/teams/{abbr}",
                    updated,
                )
            )

    urls = [f"{SITE}/", f"{SITE}/teams/", f"{SITE}/privacy"] + [
        f"{SITE}/teams/{team.get('team')}" for team in ordered if team.get("team")
    ]
    sitemap = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(
            f"  <url><loc>{html.escape(url)}</loc><lastmod>{lastmod}</lastmod></url>\n"
            for url in urls
        )
        + "</urlset>\n"
    )
    with open("frontend/sitemap.xml", "w", encoding="utf-8") as f:
        f.write(sitemap)
    print(f"Wrote {len(ordered)} team pages to {out_dir}/ and frontend/sitemap.xml")


if __name__ == "__main__":
    main()
