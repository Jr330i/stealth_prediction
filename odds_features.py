"""
Load bookmaker corner O/U prices and attach as model features (``mkt_*`` columns).

Odds can include ``sofascore_event_id`` or (``league_id``, ``home_team``, ``away_team``, date);
missing ids are fuzzy-matched to the feature/prediction reference frame (see ``odds_link``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from odds_link import get_odds_link_settings, load_odds_with_optional_link
from scraper.paths import project_root


def load_odds_csv(
    path: Path | str,
    reference: pd.DataFrame | None = None,
    *,
    root: Path | None = None,
    **link_kw: Any,
) -> pd.DataFrame:
    """
    Standard 3-column odds table. With ``reference`` (features or predictions), auto-links rows
    that omit ``sofascore_event_id``. Without reference, every row must already have an id.
    """
    root = root or project_root()
    kw = {**get_odds_link_settings(root), **link_kw}
    return load_odds_with_optional_link(path, reference, **kw)


def attach_market_odds_features(
    feat: pd.DataFrame,
    odds_csv: Path | str | None,
    *,
    root: Path | None = None,
    **link_kw: Any,
) -> pd.DataFrame:
    """
    Left-merge odds into a feature frame; add ``mkt_*`` numeric columns.
    Uses ``feat`` as the fuzzy-link reference when the odds file has no event ids.
    """
    if odds_csv is None:
        return feat
    root = root or project_root()
    p = Path(odds_csv)
    p = p if p.is_absolute() else root / p
    kw = {**get_odds_link_settings(root), **link_kw}
    odds = load_odds_with_optional_link(p, feat, **kw)
    out = feat.copy()
    out = out.drop(columns=[c for c in out.columns if str(c).startswith("mkt_")], errors="ignore")
    out["sofascore_event_id"] = out["sofascore_event_id"].astype(str)
    o = odds.rename(
        columns={
            "p_implied_over": "mkt_p_implied_over",
            "decimal_odds_over": "mkt_decimal_odds_over",
        }
    )
    out = out.merge(o, on="sofascore_event_id", how="left")
    out["mkt_log_decimal_odds_over"] = np.log(
        pd.to_numeric(out["mkt_decimal_odds_over"], errors="coerce").clip(lower=1.01)
    )
    for c in ("mkt_p_implied_over", "mkt_decimal_odds_over", "mkt_log_decimal_odds_over"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
        med = float(out[c].median()) if out[c].notna().any() else 0.0
        out[c] = out[c].fillna(med)
    return out


def apply_odds_defaults_for_predict(feat: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Fill missing ``mkt_*`` columns using medians saved at train time."""
    out = feat.copy()
    fill: dict = bundle.get("odds_feature_fill") or {}
    mkt_needed = [c for c in bundle.get("num_feature_columns", []) if c.startswith("mkt_")]
    for c in mkt_needed:
        if c not in out.columns:
            out[c] = fill.get(c, 0.0)
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(fill.get(c, 0.0))
    return out
