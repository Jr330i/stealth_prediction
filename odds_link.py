"""
Fuzzy-link odds rows to SofaScore event ids using league, date window, and team names (RapidFuzz).

Odds CSV can omit ``sofascore_event_id`` if it includes ``league_id``, ``home_team``, ``away_team``,
and a date column — supply a reference frame (features or predictions) with the same fields + ids.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from rapidfuzz import fuzz

from scraper.paths import project_root


def get_odds_link_settings(root: Path | None = None) -> dict[str, float | int]:
    root = root or project_root()
    path = root / "config" / "settings.yaml"
    try:
        with path.open(encoding="utf-8") as f:
            cfg: dict[str, Any] = yaml.safe_load(f)
        ol = cfg.get("odds_link") or {}
        return {
            "score_cutoff": float(ol.get("score_cutoff", 82)),
            "day_window": int(ol.get("day_window", 1)),
        }
    except OSError:
        return {"score_cutoff": 82.0, "day_window": 1}

# --- Raw odds loader (flexible headers) ---


def _col_map(df: pd.DataFrame) -> dict[str, str]:
    return {c.lower().strip(): c for c in df.columns}


def load_odds_raw(path: Path | str) -> pd.DataFrame:
    """
    Load odds CSV. Required: price columns. Identity: either ``sofascore_event_id`` **or**
    (``league_id`` + ``home_team`` + ``away_team`` + a date column).
    """
    path = Path(path)
    df = pd.read_csv(path)
    cm = _col_map(df)

    p_col = cm.get("p_implied_over") or cm.get("implied_over")
    dec_col = cm.get("decimal_odds_over") or cm.get("decimal_odds") or cm.get("odds_over")
    if not p_col or not dec_col:
        raise ValueError("Odds CSV needs p_implied_over and decimal_odds_over (or aliases).")

    id_col = cm.get("sofascore_event_id") or cm.get("event_id") or cm.get("id")
    league_col = cm.get("league_id") or cm.get("league")
    home_col = cm.get("home_team") or cm.get("home")
    away_col = cm.get("away_team") or cm.get("away")
    date_col = (
        cm.get("match_date")
        or cm.get("match_date_parsed")
        or cm.get("kickoff")
        or cm.get("start_time")
        or cm.get("date")
    )

    out = pd.DataFrame()
    out["p_implied_over"] = pd.to_numeric(df[p_col], errors="coerce")
    out["decimal_odds_over"] = pd.to_numeric(df[dec_col], errors="coerce")

    if id_col:
        s = df[id_col].astype(str).replace({"nan": "", "None": "", "<na>": ""})
        out["sofascore_event_id"] = s
        out.loc[out["sofascore_event_id"].str.strip() == "", "sofascore_event_id"] = pd.NA
    else:
        out["sofascore_event_id"] = pd.NA

    if league_col:
        out["league_id"] = df[league_col].astype(str)
    else:
        out["league_id"] = pd.NA

    if home_col:
        out["home_team"] = df[home_col].astype(str).str.strip()
    else:
        out["home_team"] = pd.NA

    if away_col:
        out["away_team"] = df[away_col].astype(str).str.strip()
    else:
        out["away_team"] = pd.NA

    if date_col:
        # ISO YYYY-MM-DD must not use dayfirst=True (10/08 confusion on 2024-08-10)
        out["_odds_dt"] = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    else:
        out["_odds_dt"] = pd.NaT

    fuzzy_mask = out["sofascore_event_id"].isna() | (out["sofascore_event_id"].astype(str).str.strip() == "")
    if fuzzy_mask.any():
        sub = out.loc[fuzzy_mask]
        if sub["league_id"].isna().all() or sub["home_team"].isna().all() or sub["away_team"].isna().all():
            raise ValueError(
                "Odds CSV needs sofascore_event_id, or league_id + home_team + away_team (+ date) for auto-linking."
            )

    return out


def _pick_side_names(r: pd.DataFrame, side: str) -> pd.Series:
    for c in (f"{side}_team_canonical", f"{side}_team_u", f"{side}_team"):
        if c in r.columns:
            return r[c].astype(str).str.strip()
    return pd.Series([""] * len(r), index=r.index)


def _normalize_reference(ref: pd.DataFrame) -> pd.DataFrame:
    r = ref.copy()
    if "sofascore_event_id" not in r.columns:
        raise ValueError("Reference frame must include sofascore_event_id")
    if "league_id" not in r.columns:
        raise ValueError("Reference frame must include league_id")
    r = r.dropna(subset=["sofascore_event_id"])
    r["sofascore_event_id"] = r["sofascore_event_id"].astype(str).str.strip()
    r["_ref_home"] = _pick_side_names(r, "home")
    r["_ref_away"] = _pick_side_names(r, "away")
    dt = None
    for c in ("match_date_parsed", "match_date", "match_date_text"):
        if c in r.columns:
            dt = pd.to_datetime(r[c], errors="coerce", format="mixed")
            break
    r["_ref_dt"] = dt if dt is not None else pd.Series(pd.NaT, index=r.index)
    r["league_id"] = r["league_id"].astype(str)
    return r


def _pair_score(oh: str, oa: str, rh: str, ra: str) -> float:
    oh, oa, rh, ra = oh or "", oa or "", rh or "", ra or ""
    if not oh or not oa or not rh or not ra:
        return 0.0
    direct = (fuzz.token_sort_ratio(oh, rh) + fuzz.token_sort_ratio(oa, ra)) / 2
    swapped = (fuzz.token_sort_ratio(oh, ra) + fuzz.token_sort_ratio(oa, rh)) / 2
    return float(max(direct, swapped))


def link_odds_to_reference(
    odds: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    score_cutoff: float = 82.0,
    day_window: int = 1,
) -> pd.DataFrame:
    """
    Fill ``sofascore_event_id`` on odds rows where missing, using fuzzy match to ``reference``.
    """
    ref = _normalize_reference(reference)
    out = odds.copy()
    linked_ids: list[str | None] = []
    scores: list[float] = []

    for _, o in out.iterrows():
        eid = o.get("sofascore_event_id")
        if pd.notna(eid) and str(eid).strip() not in ("", "nan", "None"):
            linked_ids.append(str(eid).strip())
            scores.append(100.0)
            continue

        lid = o.get("league_id")
        league = "" if lid is None or (isinstance(lid, float) and pd.isna(lid)) or pd.isna(lid) else str(lid).strip()
        ht = o.get("home_team")
        oh = "" if ht is None or pd.isna(ht) else str(ht).strip()
        at = o.get("away_team")
        oa = "" if at is None or pd.isna(at) else str(at).strip()
        odt = o.get("_odds_dt")

        cand = ref[ref["league_id"] == league]
        if cand.empty:
            linked_ids.append(None)
            scores.append(0.0)
            continue

        if pd.notna(odt):
            delta = (cand["_ref_dt"] - odt).abs()
            days = delta.dt.days.fillna(999)
            cand = cand.loc[days <= day_window]
        if cand.empty:
            linked_ids.append(None)
            scores.append(0.0)
            continue

        best_eid = None
        best_sc = 0.0
        for _, c in cand.iterrows():
            sc = _pair_score(oh, oa, c["_ref_home"], c["_ref_away"])
            if sc > best_sc:
                best_sc = sc
                best_eid = c["sofascore_event_id"]

        if best_sc >= score_cutoff and best_eid is not None:
            linked_ids.append(str(best_eid))
            scores.append(best_sc)
        else:
            linked_ids.append(None)
            scores.append(best_sc)

    out["sofascore_event_id"] = linked_ids
    out["_link_score"] = scores
    return out


def to_standard_odds_df(linked: pd.DataFrame) -> pd.DataFrame:
    """Drop unlinked rows; return 3-column merge key + prices."""
    ok = linked.dropna(subset=["sofascore_event_id"])
    ok = ok[ok["sofascore_event_id"].astype(str).str.strip() != ""]
    return ok[["sofascore_event_id", "p_implied_over", "decimal_odds_over"]].copy()


def load_odds_with_optional_link(
    path: Path | str,
    reference: pd.DataFrame | None,
    *,
    score_cutoff: float = 82.0,
    day_window: int = 1,
) -> pd.DataFrame:
    """
    Load odds from CSV. If ``reference`` is set, auto-link rows missing event ids.
    """
    raw = load_odds_raw(path)
    needs_link = raw["sofascore_event_id"].isna() | (
        raw["sofascore_event_id"].astype(str).str.strip().isin(("", "nan", "None"))
    )
    if not needs_link.any():
        out = raw[["sofascore_event_id", "p_implied_over", "decimal_odds_over"]].copy()
        out["sofascore_event_id"] = out["sofascore_event_id"].astype(str)
        return out

    if reference is None or reference.empty:
        raise ValueError(
            "Some odds rows have no sofascore_event_id; pass reference= (features or predictions DataFrame) "
            "for fuzzy linking, or add ids to the CSV."
        )

    linked = link_odds_to_reference(raw, reference, score_cutoff=score_cutoff, day_window=day_window)
    std = to_standard_odds_df(linked)
    n_raw = len(raw)
    n_ok = len(std)
    if n_ok < n_raw:
        import warnings

        warnings.warn(
            f"Odds linking: {n_raw - n_ok} of {n_raw} rows had no confident match (cutoff={score_cutoff}).",
            stacklevel=2,
        )
    return std
