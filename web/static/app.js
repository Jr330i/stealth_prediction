const API = "/api/upcoming";

/** @type {{ line: number, bettingConfig: Record<string, number> }} */
let viewState = {
  line: 9.5,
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

function pOverKey(line) {
  const k = `p_over_${Number(line)}`;
  return (m) => (m[k] != null ? m[k] : m.p_over);
}

function formatKickoff(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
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

/**
 * Proportional devig: fair probs from two-way market.
 * @returns {{ pOver: number, pUnder: number } | null}
 */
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

function recommendationHtml(line, pModelOver, decOver, decUnder, bankroll, cfg) {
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
        Enter <strong>decimal</strong> Over and Under prices for corners <strong>${line}</strong> from SportyBet (same line as the model).
      `,
    };
  }

  const fair = devigProportional(oO, oU);
  if (!fair) {
    return {
      className: "recommendation rec-pass",
      html: `<span class="rec-title">Check odds</span> Could not devig — prices must be &gt; 1.0.`,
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
        Best side: <strong>${bestSide === "over" ? `Over ${line}` : `Under ${line}`}</strong> (edge <strong>${pct(bestEdge)}</strong> vs devigged market).
        Your min edge is <strong>${pct(minEdge)}</strong>.
        <div class="rec-detail">Over: model ${pct(pModelOver)} vs mkt ${pct(fair.pOver)} (${pct(edgeOver)} edge) · Under: model ${pct(pModelUnder)} vs mkt ${pct(fair.pUnder)} (${pct(edgeUnder)} edge)</div>
      `,
    };
  }

  let stakeLine = "";
  if (bankroll > 0) {
    const stake = fractionalKelly(pBest, decBest, bankroll, fKelly, cap);
    const pctBr = ((stake / bankroll) * 100).toFixed(2);
    if (stake > 0) {
      stakeLine = `<div class="rec-detail">Suggested stake: <strong>${moneyFmt.format(stake)}</strong> (${pctBr}% of bankroll, ${fKelly * 100}% Kelly capped at ${cap * 100}%/bet).</div>`;
    } else {
      stakeLine = `<div class="rec-detail">Kelly suggests no stake at these odds (edge positive but stake formula ≤ 0).</div>`;
    }
  } else {
    stakeLine = `<div class="rec-detail">Add a <strong>bankroll</strong> above to see a suggested stake.</div>`;
  }

  const verb = bestSide === "over" ? "OVER" : "UNDER";
  const recClass = bestSide === "over" ? "recommendation rec-bet-over" : "recommendation rec-bet-under";

  return {
    className: recClass,
    html: `
      <span class="rec-title">Bet ${verb} ${line}</span>
      Model <strong>${pct(pBest)}</strong> vs devigged market <strong>${pct(fairBest)}</strong> → edge <strong>${pct(bestEdge)}</strong>.
      Use decimal <strong>${decBest.toFixed(2)}</strong> on the ${verb} ticket.
      ${stakeLine}
      <div class="rec-detail">Other side: ${bestSide === "over" ? `Under edge ${pct(edgeUnder)}` : `Over edge ${pct(edgeOver)}`}. Same-day picks may need scaling (portfolio cap ${(cfg.daily_portfolio_cap ?? 0.18) * 100}% in settings).</div>
    `,
  };
}

function updateCardRecommendation(card) {
  const el = card.querySelector(".recommendation");
  if (!el) return;
  const line = viewState.line;
  const pOver = parseFloat(card.dataset.pModelOver || "", 10);
  if (!Number.isFinite(pOver)) {
    el.className = "recommendation rec-wait";
    el.innerHTML = `<span class="rec-title">No model probability</span> This row has no P(over); skip for betting math.`;
    return;
  }
  const decOver = card.querySelector(".odds-over")?.value ?? "";
  const decUnder = card.querySelector(".odds-under")?.value ?? "";
  const bankroll = parseFloat(document.getElementById("bankroll")?.value || "", 10) || 0;
  const { className, html } = recommendationHtml(line, pOver, decOver, decUnder, bankroll, viewState.bettingConfig);
  el.className = className;
  el.innerHTML = html;
}

function groupByLeague(matches) {
  const map = new Map();
  for (const m of matches) {
    const lid = m.league_id || "other";
    const name = m.league_name || lid;
    if (!map.has(lid)) map.set(lid, { name, rows: [] });
    map.get(lid).rows.push(m);
  }
  return Array.from(map.entries())
    .sort((a, b) => a[1].name.localeCompare(b[1].name))
    .map(([, v]) => v);
}

function renderCard(m, line, getPOver) {
  const p = getPOver(m);
  const pctV = p != null ? Math.round(p * 1000) / 10 : null;
  const barW = p != null ? `${Math.min(100, p * 100)}%` : "0%";
  const home = m.home_team || "Home";
  const away = m.away_team || "Away";
  const exp = m.expected_total_calibrated != null ? m.expected_total_calibrated.toFixed(2) : "—";
  const eid = escapeHtml(String(m.sofascore_event_id ?? ""));
  const pOk = p != null && Number.isFinite(p);
  const pStr = pOk ? String(p) : "";

  const rec = pOk
    ? recommendationHtml(line, p, "", "", 0, viewState.bettingConfig)
    : {
        className: "recommendation rec-wait",
        html: `<span class="rec-title">No P(over)</span> Missing model probability for this fixture.`,
      };

  return `
    <article class="card" data-search="${escapeHtml(home)} ${escapeHtml(away)} ${escapeHtml(m.league_name || "")}" data-eid="${eid}" data-p-model-over="${pStr}">
      <h3 class="card-teams">${escapeHtml(home)} <span class="vs">vs</span> ${escapeHtml(away)}</h3>
      <p class="card-kickoff">${formatKickoff(m.kickoff_utc)}</p>
      <div class="card-stats">
        <div class="stat">
          <span class="stat-label">Expected total</span>
          <span class="stat-value">${exp}</span>
        </div>
        <div class="stat">
          <span class="stat-label">O/U line</span>
          <span class="stat-value line-ref">${line}</span>
        </div>
      </div>
      <div class="prob-bar" aria-hidden="true"><div class="prob-bar-fill" style="width: ${barW}"></div></div>
      <p class="prob-caption">P(over ${line})${pctV != null ? `: ${pctV}%` : ""} · P(under) ≈ ${pOk ? (100 - pctV).toFixed(1) : "—"}%</p>
      <div class="odds-row">
        <label class="odds-field">
          <span>Over (${line}) dec.</span>
          <input type="number" class="odds-over" min="1.01" step="0.01" placeholder="e.g. 1.85" inputmode="decimal" />
        </label>
        <label class="odds-field">
          <span>Under (${line}) dec.</span>
          <input type="number" class="odds-under" min="1.01" step="0.01" placeholder="e.g. 1.95" inputmode="decimal" />
        </label>
      </div>
      <div class="${rec.className}">${rec.html}</div>
    </article>
  `;
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

function setBettingLegend(cfg) {
  const el = document.getElementById("betting-legend");
  if (!el) return;
  const me = (cfg.min_edge ?? 0.03) * 100;
  const fk = (cfg.fractional_kelly ?? 0.25) * 100;
  const sc = (cfg.single_bet_cap ?? 0.05) * 100;
  const dc = (cfg.daily_portfolio_cap ?? 0.18) * 100;
  el.textContent = `From settings: min edge ${me.toFixed(1)}% · ${fk.toFixed(0)}% Kelly · max ${sc.toFixed(0)}% bankroll per bet · daily cap ${dc.toFixed(0)}% (portfolio scaling is manual here).`;
}

function wireBettingHandlers() {
  const leagues = document.getElementById("leagues");
  const bankroll = document.getElementById("bankroll");
  if (leagues && !leagues.dataset.bettingWired) {
    leagues.dataset.bettingWired = "1";
    leagues.addEventListener("input", (e) => {
      const t = e.target;
      if (t instanceof HTMLInputElement && (t.classList.contains("odds-over") || t.classList.contains("odds-under"))) {
        const card = t.closest(".card");
        if (card) updateCardRecommendation(card);
      }
    });
  }
  if (bankroll && !bankroll.dataset.bettingWired) {
    bankroll.dataset.bettingWired = "1";
    bankroll.addEventListener("input", () => {
      document.querySelectorAll("#leagues .card").forEach((c) => updateCardRecommendation(c));
    });
  }
}

function render(data) {
  const meta = document.getElementById("meta");
  const leaguesEl = document.getElementById("leagues");
  const empty = document.getElementById("empty");
  const countEl = document.getElementById("count");

  const line = data.corners_ou_line ?? 9.5;
  const cfg = data.betting_config || viewState.bettingConfig;
  viewState = { line, bettingConfig: { ...viewState.bettingConfig, ...cfg } };

  const getPOver = pOverKey(line);
  const gen = data.generated_at;

  setBettingLegend(viewState.bettingConfig);

  if (gen) {
    const t = new Date(gen);
    meta.innerHTML = `Updated <time datetime="${escapeHtml(gen)}">${Number.isNaN(t.getTime()) ? gen : t.toLocaleString()}</time> · Model line <strong>${line}</strong> corners`;
  } else {
    meta.innerHTML = `<span class="meta-loading">${data.hint || "No data file yet."}</span>`;
  }

  const matches = data.matches || [];
  if (matches.length === 0) {
    leaguesEl.innerHTML = "";
    empty.hidden = false;
    countEl.textContent = "";
    leaguesEl.dataset.bettingWired = "";
    return;
  }

  empty.hidden = true;
  leaguesEl.dataset.bettingWired = "";
  const groups = groupByLeague(matches);
  leaguesEl.innerHTML = groups
    .map(
      (g) => `
    <section class="league-block" data-league="${escapeHtml(g.name)}">
      <h2>${escapeHtml(g.name)}</h2>
      <div class="cards">${g.rows.map((m) => renderCard(m, line, getPOver)).join("")}</div>
    </section>
  `,
    )
    .join("");

  countEl.textContent = `${matches.length} fixtures`;
  wireFilter();
  wireBettingHandlers();
  document.querySelectorAll("#leagues .card").forEach((c) => updateCardRecommendation(c));
}

function wireFilter() {
  const input = document.getElementById("filter");
  if (!input || input.dataset.wired) return;
  input.dataset.wired = "1";
  input.addEventListener("input", () => {
    const q = input.value.trim().toLowerCase();
    document.querySelectorAll(".card").forEach((card) => {
      const hay = (card.dataset.search || "").toLowerCase();
      card.style.display = !q || hay.includes(q) ? "" : "none";
    });
    document.querySelectorAll(".league-block").forEach((block) => {
      const visible = [...block.querySelectorAll(".card")].some((c) => c.style.display !== "none");
      block.style.display = visible ? "" : "none";
    });
  });
}

async function load() {
  try {
    const res = await fetch(API);
    if (!res.ok) throw new Error(String(res.status));
    render(await res.json());
  } catch (e) {
    document.getElementById("meta").innerHTML = `<span class="meta-loading">Could not load API (${escapeHtml(String(e))})</span>`;
    document.getElementById("empty").hidden = false;
  }
}

load();
