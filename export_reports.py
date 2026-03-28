"""
Export predictions + optional odds merge to Excel and JSON (RSD §11).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from odds_features import load_odds_csv
from scraper.paths import project_root
from staking_engine import portfolio_stakes


def _reports_dir(root: Path, settings: dict[str, Any]) -> Path:
    rel = (settings.get("paths") or {}).get("reports_dir", "reports")
    return root / rel


def load_predictions(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def merge_predictions_odds(preds: list[dict[str, Any]], odds: pd.DataFrame | None) -> list[dict[str, Any]]:
    if odds is None or odds.empty:
        return [dict(p) for p in preds]
    omap = odds.set_index("sofascore_event_id")
    merged = []
    for p in preds:
        row = dict(p)
        eid = str(row.get("sofascore_event_id") or "")
        if eid in omap.index:
            row["p_implied_over"] = float(omap.loc[eid, "p_implied_over"])
            row["decimal_odds_over"] = float(omap.loc[eid, "decimal_odds_over"])
        merged.append(row)
    return merged


def predictions_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def export_excel(
    predictions_df: pd.DataFrame,
    stakes_df: pd.DataFrame | None,
    path: Path,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        predictions_df.to_excel(xw, sheet_name="predictions", index=False)
        if stakes_df is not None and not stakes_df.empty:
            stakes_df.to_excel(xw, sheet_name="stakes", index=False)
    return path.resolve()


def export_json_bundle(
    meta: dict[str, Any],
    predictions: list[dict[str, Any]],
    stakes: list[dict[str, Any]] | None,
    path: Path,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "meta": meta,
        "predictions": predictions,
        "stakes": stakes or [],
    }
    path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    return path.resolve()


def run_export(
    *,
    predictions_json: Path,
    odds_csv: Path | None,
    bankroll: float,
    root: Path | None = None,
    excel_name: str = "corner_report.xlsx",
    bundle_name: str = "report_bundle.json",
) -> dict[str, str]:
    root = root or project_root()
    with (root / "config" / "settings.yaml").open(encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    rep = _reports_dir(root, settings)

    pred_path = predictions_json if predictions_json.is_absolute() else root / predictions_json
    preds = load_predictions(pred_path)
    if odds_csv:
        op = odds_csv if odds_csv.is_absolute() else root / odds_csv
        preds_df = predictions_to_dataframe(preds)
        odds = load_odds_csv(op, reference=preds_df, root=root)
    else:
        odds = None
    merged = merge_predictions_odds(preds, odds)

    p_df = predictions_to_dataframe(merged)
    stake_rows, s_df = portfolio_stakes(merged, bankroll=bankroll, root=root)

    xlp = rep / excel_name
    export_excel(p_df, s_df if not s_df.empty else None, xlp)
    meta = {
        "predictions_source": str(pred_path),
        "odds_source": str(odds_csv) if odds_csv else None,
        "bankroll": bankroll,
        "stake_rows": len(stake_rows),
    }
    jpath = rep / bundle_name
    export_json_bundle(meta, merged, stake_rows, jpath)
    return {"excel": str(xlp), "json": str(jpath)}


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Export predictions (+ stakes) to Excel and JSON.")
    p.add_argument("predictions_json", help="Path to reports/predictions.json")
    p.add_argument(
        "--odds-csv",
        help="CSV with prices; ids optional if league_id + home_team + away_team + date (auto-linked to predictions)",
    )
    p.add_argument("--bankroll", type=float, default=1000.0)
    p.add_argument("--excel-name", default="corner_report.xlsx")
    p.add_argument("--bundle-name", default="report_bundle.json")
    args = p.parse_args()
    root = project_root()
    paths = run_export(
        predictions_json=Path(args.predictions_json),
        odds_csv=Path(args.odds_csv) if args.odds_csv else None,
        bankroll=args.bankroll,
        root=root,
        excel_name=args.excel_name,
        bundle_name=args.bundle_name,
    )
    print(paths)


if __name__ == "__main__":
    main()
