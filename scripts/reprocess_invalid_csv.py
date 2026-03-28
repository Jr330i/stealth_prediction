#!/usr/bin/env python3
"""Re-run cleaner on rows from an invalid CSV (e.g. after API team-name fill was added)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scraper.data_cleaner import clean_scraped_batch, rows_to_dataframe, write_processed_csv
from scraper.paths import project_root


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("invalid_csv", type=Path, help="Existing *_invalid.csv from a scrape")
    p.add_argument(
        "--valid-out",
        type=Path,
        default=None,
        help="Write merged valid rows (default: sibling *_valid.csv)",
    )
    p.add_argument(
        "--invalid-out",
        type=Path,
        default=None,
        help="Write remaining invalid rows (default: overwrite input path)",
    )
    p.add_argument("--no-db", action="store_true", help="Skip SQLite upsert for valid rows")
    args = p.parse_args()
    root = project_root()
    inv_path = root / args.invalid_csv if not args.invalid_csv.is_absolute() else args.invalid_csv
    df = pd.read_csv(inv_path)
    rows = df.to_dict("records")
    valid, invalid = clean_scraped_batch(rows, root=root)

    stem = inv_path.name.replace("_invalid.csv", "").replace(".csv", "")
    v_default = inv_path.parent / f"{stem}_valid.csv"
    valid_out = args.valid_out or v_default
    if not valid_out.is_absolute():
        valid_out = root / valid_out
    inv_out = args.invalid_out or inv_path
    if not inv_out.is_absolute():
        inv_out = root / inv_out

    write_processed_csv(valid, valid_out)
    if invalid:
        write_processed_csv(invalid, inv_out)
    else:
        rows_to_dataframe([]).to_csv(inv_out, index=False)

    if valid and not args.no_db:
        from scraper.data_cleaner import persist_cleaned_to_db
        from scraper.config_io import load_settings

        db_path = root / (load_settings(root).get("paths") or {}).get("database", "data/processed/matches.sqlite")
        persist_cleaned_to_db(valid, db_path=db_path)

    print(f"valid: {len(valid)} -> {valid_out}")
    print(f"invalid: {len(invalid)} -> {inv_out}")


if __name__ == "__main__":
    main()
