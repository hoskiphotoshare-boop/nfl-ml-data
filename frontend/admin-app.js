/* Admin diagnostics app. */
    const CLIENT_ID =
      "570041522732-ck0ps6hfcopfkpai4s87be63k3fm9g14.apps.googleusercontent.com";

    const DATA = "/data";
    const R = `${DATA}/reports`;
    const P = `${DATA}/predictions`;

    function el(tag, className, text) {
      const n = document.createElement(tag);
      if (className) n.className = className;
      if (text !== undefined) n.textContent = text;
      return n;
    }

    async function getJSON(url) {
      const res = await fetch(`${url}?t=${Date.now()}`, { cache: "no-store" });
      if (!res.ok) throw new Error(`${url}: ${res.status}`);
      return res.json();
    }

    function card(title, lines) {
      const c = el("div", "card");
      c.appendChild(el("h3", "", title));
      lines.forEach((line) => c.appendChild(el("p", "", line)));
      return c;
    }

    function decodeJwt(token) {
      try {
        const payload = token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
        return JSON.parse(decodeURIComponent(escape(atob(payload))));
      } catch {
        return null;
      }
    }

    function showAdmin() {
      document.getElementById("login-gate").style.display = "none";
      document.getElementById("admin-content").style.display = "block";
    }

    function showLoginError(message) {
      document.getElementById("login-error").textContent = message || "";
    }

    function handleCredentialResponse(response) {
      const payload = decodeJwt(response.credential);
      if (!payload) {
        showLoginError("Could not read Google credential.");
        return;
      }
      if (!payload.email_verified) {
        showLoginError("This Google account is not verified.");
        return;
      }
      sessionStorage.setItem("nfl_admin_email", payload.email);
      sessionStorage.setItem("nfl_admin_token", response.credential);
      trafficToken = response.credential;
      showLoginError("");
      showAdmin();
      load();
    }

    let shapData = null;
    let shapModel = "match";
    let shapLocalIndex = 0;

    function shapBar(value, max, negative) {
      const bar = el("span", "shap-bar");
      const fill = el("i");
      fill.style.width = `${Math.max(2, (Math.abs(value) / (max || 1)) * 100)}%`;
      if (negative) fill.style.background = "var(--grad-dist-neg)";
      bar.appendChild(fill);
      return bar;
    }

    function shapTable(rows, local) {
      const table = el("table", "dtable");
      const thead = el("thead");
      const head = el("tr");
      ["Driver", local ? "Value" : "Mean |SHAP|", "Impact"].forEach((label) => {
        head.appendChild(el("th", "", label));
      });
      thead.appendChild(head);
      table.appendChild(thead);
      const tbody = el("tbody");
      const max = Math.max(...rows.map((r) => Math.abs(local ? r.shap : r.mean_abs_shap)), 0.0001);
      rows.forEach((row) => {
        const tr = el("tr");
        tr.appendChild(el("td", "", row.label));
        if (local) {
          tr.appendChild(el("td", "shap-num", Number(row.value).toFixed(2)));
        } else {
          tr.appendChild(el("td", "shap-num", Number(row.mean_abs_shap).toFixed(4)));
        }
        const impact = el("td");
        const signed = local ? row.shap : row.mean_shap;
        impact.appendChild(shapBar(signed, max, signed < 0));
        impact.appendChild(
          el("span", signed >= 0 ? "shap-pos" : "shap-neg", `${signed >= 0 ? "+" : ""}${Number(signed).toFixed(3)}`)
        );
        tr.appendChild(impact);
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      const wrap = el("div", "table-wrap");
      wrap.appendChild(table);
      return wrap;
    }

    function shapModelData() {
      if (!shapData) return null;
      return shapModel === "match" ? shapData.match : shapData.players?.[shapModel];
    }

    function shapLocalOptions(model) {
      if (!model) return [];
      if (shapModel === "match") {
        return (model.games || []).map((game, index) => ({
          value: String(index),
          label: `${game.matchup} · Week ${game.week} · ${(game.prediction * 100).toFixed(1)}%`,
          row: game,
        }));
      }
      return (model.players || []).map((player, index) => ({
        value: String(index),
        label: `${player.name} (${player.team}) · ${player.prediction.toFixed(1)} pts`,
        row: player,
      }));
    }

    function renderShap() {
      const model = shapModelData();
      if (!model) return;
      const summary = document.getElementById("shap-summary");
      const global = document.getElementById("shap-global");
      const local = document.getElementById("shap-local");
      const localTable = document.getElementById("shap-local-table");
      const note = document.getElementById("shap-note");
      summary.innerHTML = "";
      global.innerHTML = "";
      localTable.innerHTML = "";

      const top = model.global?.[0];
      summary.appendChild(card("Model", [model.model]));
      summary.appendChild(
        card(
          shapModel === "match" ? "Base probability" : "Base projection",
          [shapModel === "match" ? `${(model.base_probability * 100).toFixed(1)}%` : Number(model.base_value).toFixed(2)]
        )
      );
      summary.appendChild(card("Sample", [String(model.sample_size)]));
      summary.appendChild(card("Top global driver", [top ? top.label : "—"]));

      if (model.global?.length) global.appendChild(shapTable(model.global, false));

      const options = shapLocalOptions(model);
      local.innerHTML = "";
      options.forEach((option) => {
        const opt = document.createElement("option");
        opt.value = option.value;
        opt.textContent = option.label;
        local.appendChild(opt);
      });
      if (!options.length) {
        localTable.appendChild(el("p", "muted", "No current predictions to explain."));
        return;
      }
      shapLocalIndex = Math.min(shapLocalIndex, options.length - 1);
      local.value = String(shapLocalIndex);
      const selected = options[shapLocalIndex].row;
      localTable.appendChild(shapTable(selected.drivers || [], true));
      const baseNote =
        shapModel === "match"
          ? "Match SHAP is in log-odds vs the baseline game; positive pushes the home team’s win probability up. A feature value of 0 can mean missing data (e.g. Next Gen Stats), which the model currently treats as zero."
          : "Player SHAP is in projected fantasy points vs the position baseline.";
      note.textContent = model.momentum_note
        ? `${baseNote} ${model.momentum_note}`
        : baseNote;
    }

    function setupShap() {
      document.querySelectorAll("#shap-models button").forEach((button) => {
        button.addEventListener("click", () => {
          shapModel = button.dataset.model;
          shapLocalIndex = 0;
          document.querySelectorAll("#shap-models button").forEach((other) => {
            other.classList.toggle("active", other === button);
          });
          renderShap();
        });
      });
      document.getElementById("shap-local")?.addEventListener("change", (event) => {
        shapLocalIndex = Number(event.target.value) || 0;
        renderShap();
      });
      renderShap();
    }

    const TRAFFIC_API = "/api/admin/analytics";
    let trafficDays = 7;
    let trafficToken = sessionStorage.getItem("nfl_admin_token") || "";

    function trafficKpi(title, value, sub) {
      const c = el("div", "card");
      c.appendChild(el("h3", "", title));
      c.appendChild(el("p", "traffic-value", String(value)));
      c.appendChild(el("p", "", sub));
      return c;
    }

    function trafficTable(title, rows, labelHeading, valueHeading, formatLabel) {
      const block = el("div", "traffic-block");
      block.appendChild(el("h3", "", title));
      const wrap = el("div", "score-wrap");
      const table = el("table", "score-table");
      const thead = el("thead");
      const headRow = el("tr");
      [labelHeading, valueHeading].forEach((label) => headRow.appendChild(el("th", "", label)));
      thead.appendChild(headRow);
      table.appendChild(thead);
      const tbody = el("tbody");
      if (!rows.length) {
        const tr = el("tr");
        const td = el("td", "", "No data yet");
        td.colSpan = 2;
        tr.appendChild(td);
        tbody.appendChild(tr);
      } else {
        rows.forEach((row) => {
          const tr = el("tr");
          const label = formatLabel ? formatLabel(row.label) : row.label;
          tr.appendChild(el("td", "", label || "—"));
          tr.appendChild(el("td", "", String(row.count)));
          tbody.appendChild(tr);
        });
      }
      table.appendChild(tbody);
      wrap.appendChild(table);
      block.appendChild(wrap);
      return block;
    }

    function trafficDaily(byDay) {
      const block = el("div", "traffic-block");
      block.appendChild(el("h3", "", "By day"));
      const wrap = el("div", "score-wrap");
      const table = el("table", "score-table");
      const thead = el("thead");
      const headRow = el("tr");
      ["Day", "Pageviews", "Visits", "Events", "Clicks"].forEach((label) =>
        headRow.appendChild(el("th", "", label))
      );
      thead.appendChild(headRow);
      table.appendChild(thead);
      const tbody = el("tbody");
      [...byDay].reverse().forEach((day) => {
        const tr = el("tr");
        [day.day, day.pageviews, day.visits, day.events, day.clicks].forEach((value) =>
          tr.appendChild(el("td", "", String(value)))
        );
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      wrap.appendChild(table);
      block.appendChild(wrap);
      return block;
    }

    function reauthCard(message) {
      const c = el("div", "card");
      c.appendChild(el("h3", "", "Traffic sign-in required"));
      c.appendChild(el("p", "", message));
      const button = el("button", "pick-btn", "Sign in again");
      button.type = "button";
      button.addEventListener("click", () => {
        sessionStorage.removeItem("nfl_admin_email");
        sessionStorage.removeItem("nfl_admin_token");
        location.reload();
      });
      c.appendChild(button);
      return c;
    }

    function renderTraffic(data) {
      const kpis = document.getElementById("traffic-kpis");
      const body = document.getElementById("traffic-body");
      kpis.innerHTML = "";
      body.innerHTML = "";
      const totals = data.totals || {};
      kpis.appendChild(trafficKpi("Pageviews", totals.pageviews || 0, `${data.range_days} days · UTC`));
      kpis.appendChild(trafficKpi("Visits", totals.visits || 0, "daily unique hashes"));
      kpis.appendChild(trafficKpi("Events", totals.events || 0, "tabs, views, clicks"));
      kpis.appendChild(trafficKpi("Clicks", totals.clicks || 0, "games, players, teams"));

      body.appendChild(trafficDaily(data.by_day || []));
      const grid = el("div", "traffic-grid");
      grid.appendChild(trafficTable("Top pages", data.pages || [], "Path", "Views"));
      grid.appendChild(trafficTable("Favourite tabs", data.tabs || [], "Tab", "Loads", (label) => label || "unknown"));
      grid.appendChild(trafficTable("View mix", data.views || [], "View", "Loads", (label) => label || "unknown"));
      grid.appendChild(
        trafficTable("Clicks", data.clicks || [], "Click", "Count", (label) =>
          String(label).replace(":", " · ")
        )
      );
      grid.appendChild(trafficTable("Referrers", data.referrers || [], "Source", "Views"));
      grid.appendChild(trafficTable("Countries", data.countries || [], "Country", "Views"));
      grid.appendChild(trafficTable("Devices", data.devices || [], "Device", "Views"));
      grid.appendChild(trafficTable("Browsers", data.browsers || [], "Browser", "Views"));
      grid.appendChild(trafficTable("Operating systems", data.os || [], "OS", "Views"));
      body.appendChild(grid);
      if (data.truncated) {
        body.appendChild(card("Partial data", ["The batch cap was reached; totals cover the newest batches only."]));
      }
      body.appendChild(card("Collection note", [data.note || ""]));
    }

    async function loadTraffic(days) {
      trafficDays = days;
      document.querySelectorAll("#traffic-range button").forEach((button) => {
        const active = Number(button.dataset.days) === days;
        button.classList.toggle("active", active);
        button.setAttribute("aria-pressed", String(active));
      });
      const kpis = document.getElementById("traffic-kpis");
      const body = document.getElementById("traffic-body");
      if (!kpis || !body) return;
      kpis.innerHTML = "";
      body.innerHTML = "";
      if (!trafficToken) {
        body.appendChild(reauthCard("Traffic is protected by the Google admin token. Sign in again to load it."));
        return;
      }
      body.appendChild(card("Loading traffic…", [`Range: ${days} days`]));
      try {
        const res = await fetch(`${TRAFFIC_API}?days=${days}&t=${Date.now()}`, {
          headers: { Authorization: `Bearer ${trafficToken}` },
          cache: "no-store",
        });
        if (res.status === 401) {
          trafficToken = "";
          sessionStorage.removeItem("nfl_admin_token");
          body.innerHTML = "";
          body.appendChild(reauthCard("The Google token has expired. Sign in again."));
          return;
        }
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        renderTraffic(await res.json());
      } catch (error) {
        body.innerHTML = "";
        body.appendChild(card("Traffic unavailable", [String(error)]));
      }
    }

    async function load() {
      // Shared across the health and diagnostics sections so the participation
      // card can read the health payload without re-fetching it.
      let healthParticipation = null;
      // Data freshness
      try {
        const meta = await getJSON(`${P}/meta.json`);
        const metaEl = document.getElementById("meta");
        metaEl.innerHTML = "";
        metaEl.appendChild(card("Last generated", [new Date(meta.generated_at).toLocaleString()]));
        metaEl.appendChild(card("Games", [`${meta.games} on the board`]));
        metaEl.appendChild(card("Season", [String(meta.season)]));
        metaEl.appendChild(
          card("Weeks", [
            `games ${meta.week ?? "—"}`,
            `players ${meta.player_week ?? meta.week ?? "—"}`,
          ])
        );
        try {
          const picks = await getJSON(`${P}/game_picks.json`);
          const archived = picks.games || [];
          const graded = archived.filter((g) => g && g.final).length;
          metaEl.appendChild(
            card("Results", [`${graded} graded`, `${archived.length} archived`])
          );
        } catch {
          /* results archive not published yet */
        }
      } catch (e) {
        document.getElementById("meta").appendChild(card("Meta unavailable", [String(e)]));
      }

      // Model health
      try {
        const h = await getJSON(`${R}/model_health.json`);
        healthParticipation = h.participation || {};
        const elm = document.getElementById("health");
        elm.innerHTML = "";
        const bt = h.match_backtest || {};
        const cal = h.calibration || {};
        const market = h.market || {};
        const futures = h.futures || {};
        const score = h.score_models || {};
        const injuries = h.injuries || {};
        const odds = h.odds || {};
        const futuresApi = h.futures_api || {};
        const movement = h.line_movement || {};
        elm.appendChild(card("Match backtest", [
          `accuracy ${(bt.accuracy ?? 0).toFixed(4)}`,
          `log loss ${(bt.log_loss ?? 0).toFixed(4)}`,
          `AUC ${(bt.auc ?? 0).toFixed(4)}`,
        ]));
        elm.appendChild(card("Calibration", [
          `enabled ${cal.enabled ? "yes" : "no"}`,
          `log loss ${(cal.raw_log_loss ?? 0).toFixed(4)} → ${(cal.calibrated_log_loss ?? 0).toFixed(4)}`,
          `n ${cal.n ?? "—"}`,
        ]));
        elm.appendChild(card("Market outliers", [
          `${market.outliers ?? 0} of ${market.games ?? 0} games`,
          `mean |edge| ${((market.mean_abs_edge ?? 0) * 100).toFixed(1)} pp`,
          `max ${((market.max_abs_edge ?? 0) * 100).toFixed(1)} pp`,
          market.moved_top_market
            ? `${market.moved_top_market} game${
                market.moved_top_market === 1 ? "" : "s"
              } had the top edge blocked by a move${
                market.moved_top_market_fell_back
                  ? ` · ${market.moved_top_market_fell_back} fell back to a clean market`
                  : ""
              }`
            : "No game had its top edge blocked by a move",
        ]));
        const calls = h.calls || {};
        elm.appendChild(card("Call record", [
          `${calls.graded ?? 0} graded · ${calls.open ?? 0} open${
            calls.void ? ` · ${calls.void} void` : ""
          }`,
          `${calls.wins ?? 0}–${calls.losses ?? 0}${
            calls.pushes ? `–${calls.pushes}` : ""
          } · win ${
            calls.win_rate !== null && calls.win_rate !== undefined
              ? `${(calls.win_rate * 100).toFixed(1)}%`
              : "—"
          }`,
          `ROI ${
            calls.roi !== null && calls.roi !== undefined
              ? `${(calls.roi * 100).toFixed(1)}%`
              : "—"
          } · profit ${calls.profit ?? "—"}u`,
          `mean edge drift ${
            calls.mean_edge_delta !== null && calls.mean_edge_delta !== undefined
              ? `${(calls.mean_edge_delta * 100).toFixed(2)} pp`
              : "—"
          } (closing − first sight)`,
          calls.open_calls_moved_against
            ? `${calls.open_calls_moved_against} open call${
                calls.open_calls_moved_against === 1 ? "" : "s"
              } moved against — kept open, not voided`
            : "No open call has moved against it",
        ]));
        elm.appendChild(card("Futures board", [
          `mean |edge| ${((futures.mean_abs_edge ?? 0) * 100).toFixed(1)} pp`,
          `max ${((futures.max_abs_edge ?? 0) * 100).toFixed(1)} pp`,
          `${futures.teams_matched ?? 0} teams`,
        ]));
        const intervals = h.player_intervals || {};
        const intervalLine = Object.entries(intervals)
          .map(([key, value]) => {
            const raw = value.coverage_80;
            const adj = value.coverage_80_adj ?? raw;
            const pct = (number) =>
              number == null ? "—" : `${(number * 100).toFixed(1)}%`;
            return `${key} ${pct(raw)}→${pct(adj)}`;
          })
          .join(" · ");
        elm.appendChild(card("Player ranges", [
          `80% coverage ${intervalLine || "—"}`,
          `${h.players?.with_ranges ?? 0} of ${h.players?.count ?? 0} projections`,
          `${h.players?.active ?? 0} active-roster players`,
          "signed pooled 0.80 offsets · TE structural at 88%",
        ]));
        const mom = h.momentum;
        const fmtMom = (value) =>
          value == null ? "—" : Number(value).toFixed(3);
        elm.appendChild(card("Player momentum", [
          `${mom?.enabled ? "live" : "off"} · ${mom?.players_with_delta ?? 0} of ${mom?.players ?? 0} projections have a delta`,
          `pooled MAE ${fmtMom(mom?.pooled_mae_base)} → ${fmtMom(mom?.pooled_mae_momentum)}`,
          `TE 2026 ${fmtMom(mom?.te_2026_base)} → ${fmtMom(mom?.te_2026_momentum)} · K excluded`,
        ]));
        const pw = h.player_weather || {};
        const pwDeltas = Object.entries(pw.by_position || {})
          .map(([k, v]) => `${k} ${v == null ? "—" : Number(v).toFixed(3)}`)
          .join(" · ");
        elm.appendChild(card("Player weather", [
          `${pw.enabled ? "live" : "off"} · gate ${pw.gate_passed ? "passed" : "not passed"}`,
          `pooled ΔMAE ${fmtMom(pw.pooled_delta_mae)} · ${pw.applied ?? 0} of ${pw.rows ?? 0} rows adjusted`,
          pwDeltas || "no position deltas",
          "K excluded · multiplier gate from reports/player_weather_gate.json",
        ]));
        const momMon = h.momentum_monitor || {};
        elm.appendChild(card("Momentum live monitor", [
          `${momMon.status ?? "waiting"} · ${momMon.graded ?? 0} graded of ${momMon.tracked ?? 0} tracked player-weeks`,
          `pooled MAE ${fmtMom(momMon.pooled?.mae_base)} → ${fmtMom(momMon.pooled?.mae_momentum)}`,
          momMon.graded
            ? `${(momMon.flags || []).length} drift flag(s)${
                (momMon.flags || []).length
                  ? ` · ${(momMon.flags || []).map((f) => f.position).join(", ")}`
                  : ""
              }`
            : "first grading after the tracked week's games and stats land",
          momMon.not_evaluated && Object.keys(momMon.not_evaluated).length
            ? `not evaluated: ${Object.entries(momMon.not_evaluated)
                .map(([pos, v]) => `${pos} (n=${v.n}, momentum not applied)`)
                .join(", ")}`
            : `evaluated ${momMon.evaluated ?? 0} of ${momMon.graded ?? 0} graded`,
        ]));
        elm.appendChild(card("Weather", [
          `${h.weather?.games_with_forecast ?? 0} of ${h.weather?.games ?? 0} games`,
          h.weather?.games_missing
            ? `${h.weather.games_missing} missing forecast(s) — flagged`
            : "No missing forecasts",
          `${h.weather?.games_severe ?? 0} severe · ${h.weather?.games_wet_only ?? 0} wet watch`,
          "Open-Meteo at kickoff · forecast-trained total; live forecast for the card",
        ]));
        const wtg = h.weather_total_gate || {};
        elm.appendChild(card("Weather total gate", [
          `${wtg.gate_passed ? "passed" : "not passed"} · pooled gain ${fmtMom(wtg.pooled_gain)}`,
          Object.entries(wtg.season_deltas || {})
            .map(([season, delta]) => `${season} ${delta == null ? "—" : Number(delta).toFixed(3)}`)
            .join(" · ") || "no season deltas",
          "Train on historical forecast, serve on forecast",
        ]));
        elm.appendChild(card("Score models", [
          `margin σ ${score.margin ?? "—"}`,
          `total σ ${score.total ?? "—"}`,
        ]));
        elm.appendChild(card("Injury data", [
          `seasons ${(injuries.seasons || []).join(", ") || "—"}`,
          `latest week ${injuries.latest_week ?? "—"} (${injuries.latest_season ?? "—"})`,
          `${injuries.rows ?? 0} rows`,
        ]));
        elm.appendChild(card("Odds API", [
          `${odds.requests_remaining ?? "—"} credits left`,
          `${odds.requests_used ?? "—"} requests used · ${odds.events ?? "—"} games priced`,
          `${odds.credits ?? "—"} credits/fetch · ${
            odds.fetched_at ? new Date(odds.fetched_at).toLocaleString() : "—"
          }`,
          odds.month
            ? `${odds.month} · budget ${odds.monthly_budget ?? "—"} · resets ${
                odds.next_reset ? new Date(odds.next_reset).toLocaleDateString() : "—"
              }`
            : "monthly budget not recorded",
          odds.phase ? `snapshot phase ${odds.phase}` : "snapshot phase not recorded",
        ]));
        elm.appendChild(card("Futures API", [
          `${futuresApi.requests_remaining ?? "—"} credits left`,
          `${futuresApi.requests_used ?? "—"} requests used · ${futuresApi.teams ?? "—"} teams`,
          `${futuresApi.credits ?? "—"} credit/fetch · ${
            futuresApi.fetched_at ? new Date(futuresApi.fetched_at).toLocaleString() : "—"
          }`,
        ]));
        elm.appendChild(card("Playoff simulation", [
          `playoff Brier ${h.playoff_backtest?.playoff?.brier ?? "—"}`,
          `conf Brier ${h.playoff_backtest?.conf?.brier ?? "—"}`,
          `SB Brier ${h.playoff_backtest?.sb?.brier ?? "—"}`,
          `${h.playoff_backtest?.playoff?.observations ?? 0} observations`,
        ]));
        elm.appendChild(card("Line movement", [
          `${movement.snapshots ?? 0} snapshots`,
          `${movement.games ?? 0} games · ${movement.summary?.closing_snapshots ?? 0} true closing`,
          `mean |spread| ${movement.summary?.mean_abs_spread_move ?? "—"}`,
        ]));
        const ledger = h.movement_ledger || {};
        elm.appendChild(card("Movement ledger", [
          `${ledger.games ?? 0} games · ${ledger.graded ?? 0} graded`,
          `${ledger.applied ?? 0} adjusted · ${ledger.with_movement ?? 0} with movement`,
          `promotion floor ${h.movement_evaluation?.min_graded ?? 100} graded`,
        ]));
        const movementEval = h.movement_evaluation || {};
        const gate = movementEval.gate || {};
        const gateLabel =
          gate.verdict === "promote" ? "promote"
          : gate.verdict === "hold" ? "hold"
          : gate.verdict ? "waiting" : "—";
        const gateDelta = (block) =>
          block?.delta == null
            ? "—"
            : `${block.delta >= 0 ? "+" : ""}${block.delta.toFixed(3)}`;
        const gateCi = (block) =>
          block?.ci80
            ? `[${block.ci80[0].toFixed(3)}, ${block.ci80[1].toFixed(3)}]`
            : "—";
        elm.appendChild(card("Movement evaluation", [
          `${movementEval.status ?? "waiting"} · ${gate.graded ?? movementEval.graded ?? 0}/${gate.min_graded ?? 100} graded · gate ${gateLabel}`,
          `ML log loss ${movementEval.ml?.log_loss_pure ?? "—"} → ${movementEval.ml?.log_loss_final ?? "—"}`,
          `Δ log loss ${gateDelta(gate.primary?.log_loss)} CI80 ${gateCi(gate.primary?.log_loss)} · Brier ${gateDelta(gate.primary?.brier)}`,
          `total MAE ${movementEval.total?.mae_pure ?? "—"} → ${movementEval.total?.mae_final ?? "—"} · veto ${gate.total_mae_tolerance ?? 0.25}`,
          `CLV ${movementEval.clv?.mean_prob ?? "—"} · ${movementEval.clv?.n ?? 0} graded`,
        ]));
        const integrity = h.integrity || {};
        const dirty =
          (integrity.market_started || []).length +
          (integrity.open_calls_past_kickoff_6h || []).length +
          (integrity.final_picks_ungraded || []).length +
          (integrity.final_picks_missing_source || []).length;
        elm.appendChild(card(dirty ? "Data integrity ⚠" : "Data integrity", [
          `market games already started at fetch: ${(integrity.market_started || []).length}`,
          `open calls 6h past kickoff: ${(integrity.open_calls_past_kickoff_6h || []).length}`,
          `final picks ungraded: ${(integrity.final_picks_ungraded || []).length}`,
          `final picks missing source: ${(integrity.final_picks_missing_source || []).length}`,
          `blend conflicts: ${integrity.blend_conflicts ?? 0}`,
        ]));
      } catch (e) {
        document.getElementById("health").appendChild(card("Health report unavailable", [String(e)]));
      }

      // Model scorecard
      try {
        const s = await getJSON(`${R}/model_scorecard.json`);
        const host = document.getElementById("scorecard");
        host.innerHTML = "";
        const note = document.createElement("p");
        note.className = "subtitle";
        note.textContent = `${s.headline || ""} Generated ${
          s.generated_at ? new Date(s.generated_at).toLocaleString() : "—"
        }.`;
        host.appendChild(note);

        const wrap = document.createElement("div");
        wrap.className = "score-wrap";
        const table = document.createElement("table");
        table.className = "score-table";
        const thead = document.createElement("thead");
        const headRow = document.createElement("tr");
        ["Model", "Grade", "This model", "Baseline", "Assessment"].forEach((label) => {
          const th = document.createElement("th");
          th.textContent = label;
          headRow.appendChild(th);
        });
        thead.appendChild(headRow);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        (s.rows || []).forEach((row) => {
          const tr = document.createElement("tr");
          const model = document.createElement("td");
          model.textContent = row.model || "";
          tr.appendChild(model);

          const gradeTd = document.createElement("td");
          const letter = String(row.grade || "").charAt(0);
          const badge = document.createElement("span");
          badge.className = `grade ${
            letter === "D" ? "grade-d" : letter === "C" ? "grade-c" : "grade-ab"
          }`;
          badge.textContent = row.grade || "—";
          gradeTd.appendChild(badge);
          tr.appendChild(gradeTd);

          const primary = document.createElement("td");
          primary.textContent = row.primary || "";
          tr.appendChild(primary);

          const baseline = document.createElement("td");
          baseline.textContent = row.baseline || "";
          tr.appendChild(baseline);

          const verdict = document.createElement("td");
          verdict.textContent = row.note || "";
          tr.appendChild(verdict);
          tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        wrap.appendChild(table);
        host.appendChild(wrap);

        if (s.caveats && s.caveats.length) {
          const box = document.createElement("div");
          box.className = "score-caveats";
          const title = document.createElement("strong");
          title.textContent = "What this cannot tell us";
          box.appendChild(title);
          const list = document.createElement("ul");
          s.caveats.forEach((item) => {
            const li = document.createElement("li");
            li.textContent = item;
            list.appendChild(li);
          });
          box.appendChild(list);
          host.appendChild(box);
        }
      } catch (e) {
        document.getElementById("scorecard").appendChild(card("Scorecard unavailable", [String(e)]));
      }

      // Research diagnostics
      try {
        const [practice, total, feature] = await Promise.all([
          getJSON(`${R}/practice_ablation.json`).catch(() => null),
          getJSON(`${R}/total_errors.json`).catch(() => null),
          getJSON(`${R}/feature_audit.json`).catch(() => null),
        ]);
        const elm = document.getElementById("diagnostics");
        elm.innerHTML = "";
        if (practice) {
          const coverage = practice.coverage || {};
          const ci = practice.delta?.log_loss_ci95 || [];
          elm.appendChild(card("Practice participation", [
            `log loss ${practice.baseline?.log_loss ?? "—"} → ${practice.with_practice?.log_loss ?? "—"}`,
            `Δ ${practice.delta?.log_loss ?? "—"} · 95% CI ${ci.length ? `[${ci[0]}, ${ci[1]}]` : "—"}`,
            `coverage ${coverage.home_missing_rate != null ? `${((1 - coverage.home_missing_rate) * 100).toFixed(1)}%` : "—"} of 2022+ team-games`,
            practice.accepted ? "gate passed · research only" : "gate not met · not promoted",
          ]));
        }
        const participation = healthParticipation || {};
        elm.appendChild(card("Route participation", [
          `${participation.available ? "available" : "unavailable"} for ${participation.season ?? "—"}`,
          Object.entries(participation.columns || {})
            .map(([key, value]) => `${key} ${value.coverage != null ? `${(value.coverage * 100).toFixed(1)}%` : "—"}`)
            .join(" · ") || "no coverage recorded",
          participation.note || "nflverse pbp_participation",
        ]));
        if (total) {
          const all = total.all || {};
          elm.appendChild(card("Total errors (walk-forward)", [
            `MAE ${all.mae ?? "—"} · RMSE ${all.rmse ?? "—"}`,
            `p90 ${all.abs_p90 ?? "—"} · p95 ${all.abs_p95 ?? "—"}`,
            `${((all.share_over_20 ?? 0) * 100).toFixed(1)}% of games >20 pts`,
          ]));
        }
        if (feature) {
          const top = Object.entries(feature.features || {})[0];
          elm.appendChild(card("Feature use (2026 permutation)", [
            `top ${top ? top[0] : "—"}`,
            top ? `ΔLL ${top[1].mean_delta_log_loss} · coef ${top[1].coef}` : "—",
            `baseline LL ${feature.baseline_2026?.log_loss ?? "—"}`,
          ]));
        }
      } catch (e) {
        document.getElementById("diagnostics").appendChild(card("Diagnostics unavailable", [String(e)]));
      }

      // Match backtest
      try {
        const r = await getJSON(`${R}/backtest.json`);
        const p = r.pooled || {};
        const elm = document.getElementById("match-backtest");
        elm.innerHTML = "";
        elm.appendChild(card("Pooled accuracy", [(p.accuracy ?? 0).toFixed(4)]));
        elm.appendChild(card("Pooled log loss", [(p.log_loss ?? 0).toFixed(4)]));
        elm.appendChild(card("Pooled Brier", [(p.brier ?? 0).toFixed(4)]));
        elm.appendChild(card("Pooled AUC", [(p.auc ?? 0).toFixed(4)]));
      } catch (e) {
        document.getElementById("match-backtest").appendChild(card("Backtest unavailable", [String(e)]));
      }

      // Player backtest
      try {
        const r = await getJSON(`${R}/player_backtest.json`);
        const elm = document.getElementById("player-backtest");
        elm.innerHTML = "";
        Object.entries(r).forEach(([pos, m]) => {
          const lines = [`MAE ${m.mae}`, `RMSE ${m.rmse}`, `n ${m.rows}`];
          if (m.coverage_80 != null && m.coverage_80_adj != null) {
            lines.push(
              `80% ${(m.coverage_80 * 100).toFixed(0)}→${(m.coverage_80_adj * 100).toFixed(0)}%`
            );
          }
          elm.appendChild(card(pos, lines));
        });
      } catch (e) {
        document.getElementById("player-backtest").appendChild(card("Player backtest unavailable", [String(e)]));
      }

      // Feature ablation
      try {
        const r = await getJSON(`${R}/feature_ablation.json`);
        const elm = document.getElementById("ablation");
        elm.innerHTML = "";
        Object.entries(r).forEach(([name, data]) => {
          const p = data.pooled || {};
          elm.appendChild(
            card(name, [
              `acc ${(p.accuracy ?? 0).toFixed(4)}`,
              `logloss ${(p.log_loss ?? 0).toFixed(4)}`,
              `brier ${(p.brier ?? 0).toFixed(4)}`,
              `auc ${(p.auc ?? 0).toFixed(4)}`,
            ])
          );
        });
      } catch (e) {
        document.getElementById("ablation").appendChild(card("Ablation unavailable", [String(e)]));
      }

      // Market comparison
      try {
        const r = await getJSON(`${R}/market_comparison.json`);
        const s = r.summary || {};
        const elm = document.getElementById("market");
        elm.innerHTML = "";
        elm.appendChild(card("Games compared", [String(s.games_compared ?? 0)]));
        elm.appendChild(card("Mean edge", [`${((s.mean_edge ?? 0) * 100).toFixed(2)}%`]));
        elm.appendChild(card("Mean abs edge", [`${((s.mean_abs_edge ?? 0) * 100).toFixed(2)}%`]));
        elm.appendChild(card("Max abs edge", [`${((s.max_abs_edge ?? 0) * 100).toFixed(2)}%`]));
      } catch (e) {
        document.getElementById("market").appendChild(card("Market report unavailable", [String(e)]));
      }

      // Futures comparison
      try {
        const r = await getJSON(`${R}/futures_comparison.json`);
        const s = r.summary || {};
        const elm = document.getElementById("futures");
        elm.innerHTML = "";
        elm.appendChild(card("Teams priced", [String(s.teams_matched ?? 0)]));
        elm.appendChild(card("Market favourite", [`${s.market_favourite ?? "—"} · ${((s.market_favourite_prob ?? 0) * 100).toFixed(1)}%`]));
        elm.appendChild(card("Best edge", [`${s.best_edge_team ?? "—"} · ${((s.best_edge ?? 0) * 100).toFixed(1)} pp`]));
        elm.appendChild(card("Overround", [`${((s.overround ?? 0) * 100).toFixed(1)}%`]));
        elm.appendChild(card("Updated", [r.updated_at ? new Date(r.updated_at).toLocaleString() : "—"]));
      } catch (e) {
        document.getElementById("futures").appendChild(card("Futures report unavailable", [String(e)]));
      }

      // SHAP explanations
      try {
        shapData = await getJSON(`${R}/model_explanations.json`);
        setupShap();
      } catch (e) {
        document.getElementById("shap-global").appendChild(card("SHAP report unavailable", [String(e)]));
      }

      loadTraffic(trafficDays);
    }

    function initAuth() {
      trafficToken = sessionStorage.getItem("nfl_admin_token") || "";
      if (sessionStorage.getItem("nfl_admin_token")) {
        showAdmin();
        load();
        return;
      }

      if (!window.google || !google.accounts || !google.accounts.id) {
        showLoginError("Google sign-in is unavailable. Try reloading the page.");
        return;
      }

      google.accounts.id.initialize({
        client_id: CLIENT_ID,
        callback: handleCredentialResponse,
      });

      google.accounts.id.renderButton(document.getElementById("google-signin"), {
        theme: "filled_blue",
        size: "large",
        text: "signin_with",
        shape: "rectangular",
        width: 300,
      });
    }

    document.getElementById("signout-btn").addEventListener("click", () => {
      sessionStorage.removeItem("nfl_admin_email");
      sessionStorage.removeItem("nfl_admin_token");
      location.reload();
    });

    document.querySelectorAll("#traffic-range button").forEach((button) => {
      button.addEventListener("click", () => {
        loadTraffic(Number(button.dataset.days) || 7);
      });
    });

    window.addEventListener("load", initAuth);
  