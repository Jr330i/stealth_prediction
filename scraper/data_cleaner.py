"""Validation, deduplication, RapidFuzz team normalization, CSV export."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from rapidfuzz import fuzz, process

from db import matches_repo
from scraper.config_io import load_settings
from scraper.paths import project_root
from scraper.sofascore_api import event_team_names


def fill_missing_teams_via_sofascore_api(
    rows: Iterable[MutableMapping[str, Any]],
    *,
    user_agent: str,
) -> None:
    for r in rows:
        need_h = not _cell_str(r, "home_team")
        need_a = not _cell_str(r, "away_team")
        if not need_h and not need_a:
            continue
        eid = r.get("sofascore_event_id")
        if not eid:
            continue
        h, a = event_team_names(str(eid), user_agent=user_agent)
        if need_h and h:
            r["home_team"] = h
        if need_a and a:
            r["away_team"] = a


def _cell_str(row: Mapping[str, Any], key: str) -> str:
    v = row.get(key)
    if v is None or (pd.api.types.is_scalar(v) and pd.isna(v)):
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s


def validate_match_row(row: Mapping[str, Any], *, strict: bool = False) -> list[str]:
    errs: list[str] = []
    if not row.get("sofascore_event_id"):
        errs.append("missing sofascore_event_id")
    if not row.get("league_id"):
        errs.append("missing league_id")
    if not _cell_str(row, "home_team"):
        errs.append("missing home_team")
    if not _cell_str(row, "away_team"):
        errs.append("missing away_team")
    if strict:
        for k in ("corners_home", "corners_away"):
            v = row.get(k)
            if v is None or not isinstance(v, int):
                errs.append(f"strict: {k} must be int")
    return errs


def dedupe_by_event_id(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Later rows win (typical re-scrape overwrite)."""
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for r in rows:
        eid = r.get("sofascore_event_id")
        if not eid:
            continue
        k = str(eid)
        if k not in by_id:
            order.append(k)
        by_id[k] = dict(r)
    return [by_id[k] for k in order]


def _vocab_from_batch(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    v: set[str] = set()
    for r in rows:
        for key in ("home_team", "away_team"):
            raw = r.get(key)
            if raw is None or (pd.api.types.is_scalar(raw) and pd.isna(raw)):
                continue
            name = str(raw).strip()
            if name and name.lower() != "nan":
                v.add(name)
    return v


def resolve_team_name(
    raw: str | None,
    *,
    alias_lower: dict[str, str],
    vocab: Sequence[str],
    score_cutoff: float,
) -> tuple[str, float]:
    if not raw or not str(raw).strip():
        return "", 0.0
    name = str(raw).strip()
    low = name.lower()
    if low in alias_lower:
        return alias_lower[low], 100.0
    canon_by_lower = {c.lower(): c for c in vocab}
    if low in canon_by_lower:
        return canon_by_lower[low], 100.0
    if not vocab:
        return name, 0.0
    hit = process.extractOne(name, vocab, scorer=fuzz.WRatio, score_cutoff=score_cutoff)
    if hit:
        return hit[0], float(hit[1])
    return name, 0.0


def normalize_teams(
    rows: list[MutableMapping[str, Any]],
    *,
    alias_map: dict[str, str] | None = None,
    extra_vocab: set[str] | None = None,
    score_cutoff: float = 88.0,
) -> None:
    """Mutates rows with home_team_canonical, away_team_canonical, *_fuzzy_score."""
    alias_lower = {k.lower(): v for k, v in (alias_map or {}).items()}
    batch_vocab = _vocab_from_batch(rows)
    if extra_vocab:
        batch_vocab |= extra_vocab
    vocab_list = sorted(batch_vocab)

    for r in rows:
        home, hs = resolve_team_name(
            r.get("home_team"),
            alias_lower=alias_lower,
            vocab=vocab_list,
            score_cutoff=score_cutoff,
        )
        away, a_s = resolve_team_name(
            r.get("away_team"),
            alias_lower=alias_lower,
            vocab=vocab_list,
            score_cutoff=score_cutoff,
        )
        r["home_team_canonical"] = home
        r["away_team_canonical"] = away
        r["home_team_fuzzy_score"] = hs
        r["away_team_fuzzy_score"] = a_s


def clean_scraped_batch(
    rows: list[dict[str, Any]],
    *,
    root: Path | None = None,
    db_path: Path | None = None,
    score_cutoff: float | None = None,
    strict_validation: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Dedupe, normalize teams (RapidFuzz + DB aliases), split valid / invalid by validate_match_row.
    """
    root = root or project_root()
    settings = load_settings(root)
    cleaner = settings.get("data_cleaner") or {}
    cutoff = float(score_cutoff if score_cutoff is not None else cleaner.get("fuzzy_score_cutoff", 88))

    deduped = dedupe_by_event_id(rows)
    ua = str((settings.get("season_discovery") or {}).get("user_agent") or "Mozilla/5.0")
    fill_missing_teams_via_sofascore_api(deduped, user_agent=ua)
    by_league: dict[str, list[dict[str, Any]]] = {}
    for row in deduped:
        lid = str(row.get("league_id") or "") or "_none"
        by_league.setdefault(lid, []).append(row)

    conn = matches_repo.connect(db_path)
    try:
        for lid, group in by_league.items():
            league_key = lid if lid != "_none" else ""
            aliases = matches_repo.load_alias_map(conn, league_key or None)
            db_vocab = set(matches_repo.vocabulary_for_league(conn, league_key)) if league_key else set()
            batch_vocab = _vocab_from_batch(group)
            extra = db_vocab | batch_vocab
            normalize_teams(
                group,
                alias_map=aliases,
                extra_vocab=extra,
                score_cutoff=cutoff,
            )
    finally:
        conn.close()

    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for row in deduped:
        errs = validate_match_row(row, strict=strict_validation)
        row["validation_errors"] = "; ".join(errs) if errs else ""
        if errs:
            invalid.append(row)
        else:
            valid.append(row)

    return valid, invalid


PROCESSED_COLUMNS: list[str] = [
    "sofascore_event_id",
    "league_id",
    "season_label",
    "match_date",
    "match_date_text",
    "home_team",
    "away_team",
    "home_team_canonical",
    "away_team_canonical",
    "home_team_fuzzy_score",
    "away_team_fuzzy_score",
    "corners_home",
    "corners_away",
    "ht_corners_home",
    "ht_corners_away",
    "first_half_corners_home",
    "first_half_corners_away",
    "second_half_corners_home",
    "second_half_corners_away",
    "shots_on_target_home",
    "shots_on_target_away",
    "dangerous_attacks_home",
    "dangerous_attacks_away",
    "referee",
    "match_url",
    "raw_json_relpath",
    "validation_errors",
]


def rows_to_dataframe(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=PROCESSED_COLUMNS)
    df = pd.DataFrame([dict(r) for r in rows])
    for c in PROCESSED_COLUMNS:
        if c not in df.columns:
            df[c] = None
    return df[PROCESSED_COLUMNS]


def write_processed_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Write valid/invalid CSV; merge with existing file on ``sofascore_event_id`` (new wins)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = rows_to_dataframe(rows)
    if new_df.empty:
        if path.exists():
            return path.resolve()
        new_df.to_csv(path, index=False)
        return path.resolve()
    if path.exists() and path.stat().st_size > 0:
        try:
            old = pd.read_csv(path)
            merged = pd.concat([old, new_df], ignore_index=True)
            if "sofascore_event_id" in merged.columns:
                merged["sofascore_event_id"] = merged["sofascore_event_id"].astype(str)
                merged = merged.drop_duplicates(subset=["sofascore_event_id"], keep="last")
            out = merged
        except (pd.errors.EmptyDataError, OSError):
            out = new_df
    else:
        out = new_df
    for c in PROCESSED_COLUMNS:
        if c not in out.columns:
            out[c] = None
    out = out.reindex(columns=PROCESSED_COLUMNS)
    out.to_csv(path, index=False)
    return path.resolve()


def persist_cleaned_to_db(
    rows: Iterable[Mapping[str, Any]],
    *,
    db_path: Path | None = None,
) -> None:
    conn = matches_repo.connect(db_path)
    try:
        matches_repo.upsert_many(conn, rows)
    finally:
        conn.close()
