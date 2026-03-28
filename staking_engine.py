"""Fractional Kelly stakes with bankroll caps and portfolio scaling (RSD §6)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from scraper.paths import project_root


def _defaults(root: Path) -> dict[str, Any]:
    with (root / "config" / "settings.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("modeling") or {}


def decimal_odds_from_implied(p_fair: float, margin: float = 0.0) -> float:
    """Rough invert fair prob to decimal odds; ``margin`` shrinks implied prob (book cut)."""
    p = min(max(p_fair * (1 - margin), 1e-6), 1 - 1e-6)
    return 1.0 / p


def fractional_kelly_stake(
    p_model: float,
    decimal_odds: float,
    bankroll: float,
    *,
    kelly_fraction: float | None = None,
    single_bet_cap: float | None = None,
    root: Path | None = None,
) -> float:
    """
    Edge vs market: stake = f * Kelly * bankroll, capped at ``single_bet_cap`` * bankroll.
    Kelly: (p(b-1) - (1-p)) / (b-1) with b = decimal odds.
    """
    root = root or project_root()
    m = _defaults(root)
    f = float(kelly_fraction if kelly_fraction is not None else m.get("fractional_kelly", 0.25))
    cap = float(single_bet_cap if single_bet_cap is not None else m.get("single_bet_cap", 0.05))
    b = decimal_odds - 1.0
    if b <= 0 or bankroll <= 0:
        return 0.0
    p = min(max(p_model, 0.0), 1.0)
    kelly = (p * b - (1 - p)) / b
    if kelly <= 0:
        return 0.0
    stake = f * kelly * bankroll
    return float(min(stake, cap * bankroll))


def min_edge_ok(p_model: float, p_implied: float, *, min_edge: float | None = None, root: Path | None = None) -> bool:
    """True if model edge vs implied probability meets minimum (directional: model - implied)."""
    root = root or project_root()
    me = float(min_edge if min_edge is not None else _defaults(root).get("min_edge", 0.03))
    return (p_model - p_implied) >= me


def _p_over_key(row: dict[str, Any]) -> str | None:
    for k in row:
        if isinstance(k, str) and k.startswith("p_over_"):
            return k
    return None


def _event_calendar_day(row: dict[str, Any]) -> str:
    for key in ("match_date_parsed", "match_date", "match_date_text"):
        v = row.get(key)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        s = str(v).strip()
        if not s:
            continue
        m = re.match(r"(\d{4})-(\d{2})-(\d{2})", s)
        if m:
            return m.group(0)
        m2 = re.search(r"(\d{1,2})[./](\d{1,2})[./](\d{2,4})", s)
        if m2:
            d, mo, y = m2.groups()
            yi = 2000 + int(y) if len(y) == 2 else int(y)
            return f"{yi:04d}-{int(mo):02d}-{int(d):02d}"
    return "unknown"


def portfolio_stakes(
    predictions: list[dict[str, Any]],
    bankroll: float,
    *,
    root: Path | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """
    Kelly stake per selection with same-league + calendar-day correlation scaling,
    single-bet cap, then scale down if sum exceeds daily portfolio cap.
    Rows without ``p_implied_over`` / ``decimal_odds_over`` are skipped.
    """
    root = root or project_root()
    m = _defaults(root)
    penalty = float(m.get("correlation_same_day_penalty", 0.35))
    daily_cap = float(m.get("daily_portfolio_cap", 0.18)) * bankroll
    single_cap = float(m.get("single_bet_cap", 0.05)) * bankroll

    candidates: list[dict[str, Any]] = []
    for row in predictions:
        if "p_implied_over" not in row or "decimal_odds_over" not in row:
            continue
        pk = _p_over_key(row)
        if not pk:
            continue
        p_model = float(row[pk])
        p_imp = float(row["p_implied_over"])
        dec = float(row["decimal_odds_over"])
        if not min_edge_ok(p_model, p_imp, root=root):
            continue
        league_id = str(row.get("league_id") or "")
        day = _event_calendar_day(row)
        edge = p_model - p_imp
        candidates.append(
            {
                **row,
                "_p_over_key": pk,
                "_p_model": p_model,
                "_p_implied": p_imp,
                "_decimal_odds": dec,
                "_league": league_id,
                "_day": day,
                "_edge": edge,
            }
        )

    candidates.sort(key=lambda r: r["_edge"], reverse=True)
    group_counts: dict[tuple[str, str], int] = {}
    stakes: list[dict[str, Any]] = []
    for c in candidates:
        g = (c["_league"], c["_day"])
        k = group_counts.get(g, 0)
        scale = (1.0 - penalty) ** k if penalty < 1.0 else 0.0
        group_counts[g] = k + 1
        raw = fractional_kelly_stake(c["_p_model"], c["_decimal_odds"], bankroll, root=root)
        stake = min(raw * scale, single_cap)
        out = {key: val for key, val in c.items() if not key.startswith("_")}
        out["stake_suggested"] = round(stake, 2)
        out["stake_kelly_unscaled"] = round(raw, 2)
        out["correlation_scale"] = round(scale, 4)
        stakes.append(out)

    total = sum(s["stake_suggested"] for s in stakes)
    if total > daily_cap and total > 0:
        factor = daily_cap / total
        for s in stakes:
            s["stake_suggested"] = round(s["stake_suggested"] * factor, 2)
        for s in stakes:
            s["portfolio_scale_applied"] = round(factor, 6)
    else:
        for s in stakes:
            s["portfolio_scale_applied"] = 1.0

    df = pd.DataFrame(stakes) if stakes else pd.DataFrame()
    return stakes, df
