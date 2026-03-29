/**
 * NBA dashboard: game-total O/U vs book, same betting math as football (devig, Kelly, min edge).
 */
const API = "/api/nba/predictions";

/** Hide games past tip + hideHours (matches nba/predict.py); drops stale JSON rows after games end. */
function gameStillRelevant(g, hideHours) {
  const h = Number(hideHours);
  const hideH = Number.isFinite(h) && h > 0 ? h : 5;
  const st = g.game_status;
  const txt = (g.game_status_text || "").toLowerCase();
  if (st === 3 || txt === "final") return false;
  const iso = g.game_time_utc;
  if (!iso) return true;
  const tipMs = new Date(iso).getTime();
  if (Number.isNaN(tipMs)) return true;
  if (Date.now() > tipMs + hideH * 3600 * 1000) return false;
  return true;
}

/** @type {{ totalSigma: number, bettingConfig: Record<string, number> }} */
let viewState = {
  totalSigma: 14,
  bettingConfig: {
    min_edge: 0.03,
    fractional_kelly: 0.25,
    single_bet_cap: 0.05,
    daily_portfolio_cap: 0.18,
  },
};

const moneyFmt = new Intl.NumberFormat("en-NG", {
  style: "currency",
  currency: "NGN",
  maximumFractionDigits: 0,
});

function erf(x) {
  const sign = x < 0 ? -1 : 1;
  x = Math.abs(x);
  const p = 0.3275911;
  const t = 1 / (1 + p * x);
  const y =
    1 -
    ((((0.254829592 * t - 0.284496736) * t + 1.421413741) * t - 1.453152027) * t + 1.061405429) *
      t *
      Math.exp(-x * x);
  return sign * y;
}

function normalCdf(z) {
  return 0.5 * (1 + erf(z / Math.SQRT2));
}

/** P(combined score > line) for total ~ N(mu, sigma^2). */
function pOverGameTotal(mu, sigma, line) {
  if (!Number.isFinite(mu) || !Number.isFinite(line) || !Number.isFinite(sigma) || sigma <= 0) return null;
  const z = (line - mu) / sigma;
  return 1 - normalCdf(z);
}

function formatWhen(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return new Intl.DateTimeFormat(undefined, {
    weekday: "short",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    timeZoneName: "short",
  }).format(d);
}

function pct(x) {
  if (x == null || Number.isNaN(x)) return "—";
  return `${(x * 100).toFixed(1)}%`;
}

function parseDecimal(v) {
  const n = typeof v === "string" ? parseFloat(v.replace(",", "."), 10) : Number(v);
  if (!Number.isFinite(n) || n <= 1.0) return null;
  return n;
}

function devigProportional(decOver, decUnder) {
  const a = 1 / decOver;
  const b = 1 / decUnder;
  const s = a + b;
  if (s <= 0) return null;
  return { pOver: a / s, pUnder: b / s };
}

function fractionalKelly(pModel, decimalOdds, bankroll, fKelly, singleCapFrac) {
  const b = decimalOdds - 1;
  if (b <= 0 || bankroll <= 0) return 0;
  const p = Math.min(1, Math.max(0, pModel));
  const kelly = (p * b - (1 - p)) / b;
  if (kelly <= 0) return 0;
  const stake = fKelly * kelly * bankroll;
  return Math.min(stake, singleCapFrac * bankroll);
}

function suggestLine(mu) {
  if (!Number.isFinite(mu)) return "224.5";
  const x = Math.round(mu * 2) / 2;
  return Number.isInteger(x) ? `${x}.0` : String(x);
}

function recommendationHtmlGameTotal(line, pModelOver, decOver, decUnder, bankroll, cfg, mu, sigma) {
  const minEdge = cfg.min_edge ?? 0.03;
  const fKelly = cfg.fractional_kelly ?? 0.25;
  const cap = cfg.single_bet_cap ?? 0.05;
  const pModelUnder = 1 - pModelOver;

  const oO = parseDecimal(decOver);
  const oU = parseDecimal(decUnder);

  if (oO == null || oU == null) {
    return {
      className: "recommendation rec-wait",
      html: `
        <span class="rec-title">Awaiting odds</span>
        Enter <strong>decimal</strong> Over and Under for <strong>game total ${line}</strong> (same line as the book).
      `,
    };
  }

  const fair = devigProportional(oO, oU);
  if (!fair) {
    return {
      className: "recommendation rec-pass",
      html: `<span class="rec-title">Check odds</span> Prices must be &gt; 1.0.`,
    };
  }

  const edgeOver = pModelOver - fair.pOver;
  const edgeUnder = pModelUnder - fair.pUnder;
  const bestSide = edgeOver >= edgeUnder ? "over" : "under";
  const bestEdge = Math.max(edgeOver, edgeUnder);
  const pBest = bestSide === "over" ? pModelOver : pModelUnder;
  const decBest = bestSide === "over" ? oO : oU;
  const fairBest = bestSide === "over" ? fair.pOver : fair.pUnder;

  if (bestEdge < minEdge) {
    return {
      className: "recommendation rec-pass",
      html: `
        <span class="rec-title">No bet — edge too small</span>
        Best: <strong>${bestSide === "over" ? `Over ${line}` : `Under ${line}`}</strong> (edge <strong>${pct(bestEdge)}</strong>).
        Min edge <strong>${pct(minEdge)}</strong>.
        <div class="rec-detail">μ≈${mu?.toFixed?.(1) ?? "—"} pts · σ=${sigma?.toFixed?.(1) ?? "—"} · Over: model ${pct(pModelOver)} vs mkt ${pct(fair.pOver)} · Under: model ${pct(pModelUnder)} vs mkt ${pct(fair.pUnder)}</div>
      `,
    };
  }

  let stakeLine = "";
  if (bankroll > 0) {
    const stake = fractionalKelly(pBest, decBest, bankroll, fKelly, cap);
    const pctBr = ((stake / bankroll) * 100).toFixed(2);
    if (stake > 0) {
      stakeLine = `<div class="rec-detail">Suggested stake: <strong>${moneyFmt.format(stake)}</strong> (${pctBr}% bankroll, ${fKelly * 100}% Kelly, cap ${cap * 100}%/bet).</div>`;
    } else {
      stakeLine = `<div class="rec-detail">Kelly stake ≤ 0 at these odds.</div>`;
    }
  } else {
    stakeLine = `<div class="rec-detail">Set <strong>bankroll</strong> above for stake size.</div>`;
  }

  const verb = bestSide === "over" ? "OVER" : "UNDER";
  const recClass = bestSide === "over" ? "recommendation rec-bet-over" : "recommendation rec-bet-under";

  return {
    className: recClass,
    html: `
      <span class="rec-title">Bet ${verb} ${line} (game total)</span>
      Model <strong>${pct(pBest)}</strong> vs devigged <strong>${pct(fairBest)}</strong> → edge <strong>${pct(bestEdge)}</strong>.
      Use decimal <strong>${decBest.toFixed(2)}</strong>.
      ${stakeLine}
      <div class="rec-detail">Portfolio cap ${(cfg.daily_portfolio_cap ?? 0.18) * 100}%/day in settings — scale if stacking.</div>
    `,
  };
}

function updateCardRecommendation(card) {
  const el = card.querySelector(".recommendation");
  if (!el) return;
  const mu = parseFloat(card.dataset.muTotal || "", 10);
  const sigma = viewState.totalSigma;
  const lineRaw = card.querySelector(".line-total")?.value?.trim() ?? "";
  const lineNum = parseFloat(lineRaw.replace(",", "."), 10);

  if (!Number.isFinite(mu)) {
    el.className = "recommendation rec-wait";
    el.innerHTML = `<span class="rec-title">No model total</span>`;
    return;
  }

  if (!Number.isFinite(lineNum) || lineNum <= 100) {
    el.className = "recommendation rec-wait";
    el.innerHTML = `
      <span class="rec-title">Enter book total line</span>
      Type the full-game O/U line (e.g. <strong>224.5</strong>). Model μ≈<strong>${mu.toFixed(1)}</strong> pts, σ=<strong>${sigma}</strong> → P(over) once line is set.
    `;
    return;
  }

  const pOver = pOverGameTotal(mu, sigma, lineNum);
  if (pOver == null) {
    el.className = "recommendation rec-wait";
    el.innerHTML = `<span class="rec-title">Bad σ</span>`;
    return;
  }

  const decOver = card.querySelector(".odds-over")?.value ?? "";
  const decUnder = card.querySelector(".odds-under")?.value ?? "";
  const bankroll = parseFloat(document.getElementById("bankroll")?.value || "", 10) || 0;
  const { className, html } = recommendationHtmlGameTotal(
    lineNum,
    pOver,
    decOver,
    decUnder,
    bankroll,
    viewState.bettingConfig,
    mu,
    sigma,
  );
  el.className = className;
  el.innerHTML = html;

  const bar = card.querySelector(".prob-bar-fill");
  if (bar) bar.style.width = `${Math.min(100, pOver * 100)}%`;
  const cap = card.querySelector(".prob-caption-dynamic");
  if (cap) {
    cap.textContent = `P(over ${lineNum}) ≈ ${(pOver * 100).toFixed(1)}% · P(under) ≈ ${((1 - pOver) * 100).toFixed(1)}% (normal, σ=${sigma})`;
  }
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

function playerList(items) {
  if (!items || !items.length) return "<ul><li>—</li></ul>";
  return `<ul>${items.map((p) => `<li>${escapeHtml(p.name)} — <strong>${p.predicted_pts}</strong> pts</li>`).join("")}</ul>`;
}

function renderGameCard(g) {
  const title = `${escapeHtml(g.away_name || g.away_tricode)} @ ${escapeHtml(g.home_name || g.home_tricode)}`;
  const when = formatWhen(g.game_time_utc);
  const mu = g.predicted_total_pts;
  const ph = g.predicted_home_pts;
  const pa = g.predicted_away_pts;
  const sug = suggestLine(mu);
  const search = `${g.home_name || ""} ${g.away_name || ""} ${g.home_tricode || ""} ${g.away_tricode || ""}`;

  const rec = {
    className: "recommendation rec-wait",
    html: `<span class="rec-title">Enter book total line</span> Placeholder — fill line and odds above.`,
  };

  return `
    <article class="card" data-search="${escapeHtml(search)}" data-game-id="${escapeHtml(g.game_id || "")}" data-mu-total="${Number.isFinite(mu) ? mu : ""}">
      <h3 class="card-teams">${title}</h3>
      <p class="card-kickoff">${escapeHtml(when)} · ${escapeHtml(g.game_date || "")}</p>
      <div class="card-stats">
        <div class="stat">
          <span class="stat-label">μ total (model)</span>
          <span class="stat-value">${Number.isFinite(mu) ? mu.toFixed(1) : "—"}</span>
        </div>
        <div class="stat">
          <span class="stat-label">μ home / away</span>
          <span class="stat-value line-ref" style="font-size:0.95rem">${Number.isFinite(ph) ? ph : "—"} / ${Number.isFinite(pa) ? pa : "—"}</span>
        </div>
      </div>
      <div class="prob-bar" aria-hidden="true"><div class="prob-bar-fill" style="width:0%"></div></div>
      <p class="prob-caption prob-caption-dynamic">Enter total line for P(over) (normal, σ=${viewState.totalSigma})</p>
      <div class="odds-row">
        <label class="odds-field line-total-input">
          <span>Book game total line</span>
          <input type="number" class="line-total" step="0.5" min="160" max="300" placeholder="e.g. ${sug}" inputmode="decimal" />
        </label>
        <label class="odds-field">
          <span>Over (dec.)</span>
          <input type="number" class="odds-over" min="1.01" step="0.01" placeholder="1.90" inputmode="decimal" />
        </label>
        <label class="odds-field">
          <span>Under (dec.)</span>
          <input type="number" class="odds-under" min="1.01" step="0.01" placeholder="1.90" inputmode="decimal" />
        </label>
      </div>
      <div class="${rec.className} recommendation">${rec.html}</div>
      <div class="nba-subcard">
        <h4>${escapeHtml(g.away_tricode || "Away")} — projected points (top)</h4>
        ${playerList(g.away_players)}
        <h4>${escapeHtml(g.home_tricode || "Home")} — projected points (top)</h4>
        ${playerList(g.home_players)}
      </div>
    </article>
  `;
}

function groupByDate(games) {
  const map = new Map();
  for (const g of games) {
    const d = g.game_date || "TBD";
    if (!map.has(d)) map.set(d, []);
    map.get(d).push(g);
  }
  return Array.from(map.entries()).sort(([a], [b]) => a.localeCompare(b));
}

function setBettingLegend(cfg) {
  const el = document.getElementById("betting-legend");
  if (!el) return;
  const me = (cfg.min_edge ?? 0.03) * 100;
  const fk = (cfg.fractional_kelly ?? 0.25) * 100;
  const sc = (cfg.single_bet_cap ?? 0.05) * 100;
  const dc = (cfg.daily_portfolio_cap ?? 0.18) * 100;
  el.textContent = `settings.yaml: min edge ${me.toFixed(1)}% · ${fk.toFixed(0)}% Kelly · max ${sc.toFixed(0)}%/bet · daily cap ${dc.toFixed(0)}% · σ from nba/config.yaml`;
}

function wireBettingHandlers() {
  const games = document.getElementById("games");
  const bankroll = document.getElementById("bankroll");
  if (games && !games.dataset.bettingWired) {
    games.dataset.bettingWired = "1";
    games.addEventListener("input", (e) => {
      const t = e.target;
      if (
        t instanceof HTMLInputElement &&
        (t.classList.contains("odds-over") ||
          t.classList.contains("odds-under") ||
          t.classList.contains("line-total"))
      ) {
        const card = t.closest(".card");
        if (card) updateCardRecommendation(card);
      }
    });
  }
  if (bankroll && !bankroll.dataset.bettingWired) {
    bankroll.dataset.bettingWired = "1";
    bankroll.addEventListener("input", () => {
      document.querySelectorAll("#games .card").forEach((c) => updateCardRecommendation(c));
    });
  }
}

function wireFilter() {
  const input = document.getElementById("filter");
  if (!input || input.dataset.wired) return;
  input.dataset.wired = "1";
  input.addEventListener("input", () => {
    const q = input.value.trim().toLowerCase();
    document.querySelectorAll("#games .card").forEach((card) => {
      const hay = (card.dataset.search || "").toLowerCase();
      card.style.display = !q || hay.includes(q) ? "" : "none";
    });
    document.querySelectorAll("#games .date-block").forEach((block) => {
      const visible = [...block.querySelectorAll(".card")].some((c) => c.style.display !== "none");
      block.style.display = visible ? "" : "none";
    });
  });
}

function render(data) {
  const metaEl = document.getElementById("meta");
  const gamesEl = document.getElementById("games");
  const empty = document.getElementById("empty");
  const countEl = document.getElementById("count");

  const m = data.meta || {};
  const cfg = data.betting_config || viewState.bettingConfig;
  const sigma = Number(m.game_total_sigma);
  viewState = {
    totalSigma: Number.isFinite(sigma) && sigma > 0 ? sigma : 14,
    bettingConfig: { ...viewState.bettingConfig, ...cfg },
  };

  setBettingLegend(viewState.bettingConfig);

  const gen = m.generated_at;
  if (gen) {
    const t = new Date(gen);
    metaEl.innerHTML = `Updated <time datetime="${escapeHtml(gen)}">${Number.isNaN(t.getTime()) ? gen : t.toLocaleString()}</time> · season <strong>${escapeHtml(String(m.season || "—"))}</strong> · team MAE ~${m.team_model_val_mae?.toFixed?.(2) ?? "?"} · σ=<strong>${viewState.totalSigma}</strong> (game total)`;
  } else {
    metaEl.innerHTML = `<span class="meta-loading">${data.hint || "No data."}</span>`;
  }

  const rawGames = data.games || [];
  const hideH = m.schedule_hide_hours_after_tip;
  const games = rawGames.filter((g) => gameStillRelevant(g, hideH));
  if (!games.length) {
    gamesEl.innerHTML = "";
    empty.hidden = false;
    empty.innerHTML =
      rawGames.length > 0
        ? "Finished games are hidden (past tip + cutoff). Re-run <code>python -m nba.predict</code> or refresh after the API updates."
        : "No games in the schedule window. Run <code>python -m nba.predict</code>.";
    countEl.textContent = rawGames.length > 0 ? `${rawGames.length} in file, 0 upcoming` : "";
    gamesEl.dataset.bettingWired = "";
    return;
  }

  empty.hidden = true;
  gamesEl.dataset.bettingWired = "";
  const byDate = groupByDate(games);
  gamesEl.innerHTML = byDate
    .map(
      ([date, rows]) => `
    <section class="league-block date-block" data-date="${escapeHtml(date)}">
      <h2>${escapeHtml(date)}</h2>
      <div class="cards">${rows.map((g) => renderGameCard(g)).join("")}</div>
    </section>
  `,
    )
    .join("");

  countEl.textContent = `${games.length} games`;
  wireFilter();
  wireBettingHandlers();
  document.querySelectorAll("#games .card").forEach((c) => updateCardRecommendation(c));
}

async function load() {
  try {
    const res = await fetch(API);
    if (!res.ok) throw new Error(String(res.status));
    render(await res.json());
  } catch (e) {
    document.getElementById("meta").innerHTML = `<span class="meta-loading">API error (${escapeHtml(String(e))})</span>`;
    document.getElementById("empty").hidden = false;
  }
}

load();
