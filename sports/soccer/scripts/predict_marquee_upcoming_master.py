"""
sports/soccer/scripts/predict_marquee_upcoming_master.py
========================================================================================
Institutional Master Upcoming Predictor (Zero-FDUK Serialized Bundle Engine)
========================================================================================
Automatically discovers ALL serialized `models/champion_bundle.joblib` models across
`sports/soccer/leagues/*/*/` and scores upcoming fixtures from `soccer_upcoming.csv`:
  - 100% Train/Serve Parity: uses the exact serialized `ChampionBundle` & live
    `OracleFeatureBuilder` state produced by `vnext2_pipeline.py`.
  - ZERO `football-data.co.uk` (`FDUK`) dependency and ZERO legacy TabNet V3 subprocesses.
  - Enforces 54-Competition Green Tier Gatekeeper (`resolve_competition`), mathematical
    odds sanitation (`sanitize_odds_dataframe`), team-alias canonicalization, hard
    `Odds >= 1.50` & `EV >= 1.05` floors, and `3/3` Val-Fold stream gating.
  - Generates:
      1. `sports/soccer/reports/marquee_upcoming_executive_dossier.xlsx`
      2. `sports/soccer/reports/marquee_upcoming_actionable_bets.csv`
      3. `sports/soccer/reports/marquee_upcoming_all_predictions.csv`
========================================================================================
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import joblib
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sports.soccer.engine.competition_registry import resolve_competition
from sports.soccer.engine.data_sanitizer import (
    canonicalize_team_name,
    sanitize_odds_dataframe,
)
from sports.soccer.engine.vnext2_pipeline import (
    ChampionBundle,
    LeagueCustomConfig,
    StreamGateConfig,
)

SOCCER_DIR = ROOT_DIR / "sports/soccer"
DATA_DIR = SOCCER_DIR / "data"
REPORTS_DIR = SOCCER_DIR / "reports"
LEAGUES_DIR = SOCCER_DIR / "leagues"

DEFAULT_UPCOMING_CSV = DATA_DIR / "soccer_upcoming.csv"
DEFAULT_OUT_EXCEL = REPORTS_DIR / "marquee_upcoming_executive_dossier.xlsx"
DEFAULT_OUT_CSV = REPORTS_DIR / "marquee_upcoming_actionable_bets.csv"
DEFAULT_ALL_CSV = REPORTS_DIR / "marquee_upcoming_all_predictions.csv"


def load_all_champion_bundles() -> Dict[str, ChampionBundle]:
    bundles: Dict[str, ChampionBundle] = {}
    for bp in sorted(LEAGUES_DIR.rglob("models/champion_bundle.joblib")):
        if "archive" in bp.parts:
            continue
        try:
            b: ChampionBundle = joblib.load(bp)
            bundles[b.league_key] = b
        except Exception as exc:
            print(f"[WARN] Could not load bundle {bp}: {exc}")
    return bundles


def build_executive_upcoming_workbook(
    all_preds: pd.DataFrame,
    tickets_df: pd.DataFrame,
    bundles: Dict[str, ChampionBundle],
    out_excel: Path,
    source_name: str,
) -> None:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Executive Scorecard"

    navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    slate = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    green = PatternFill(start_color="D4EDDA", end_color="D4EDDA", fill_type="solid")
    tot_fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")

    f_title = Font(name="Segoe UI", size=13, bold=True, color="1B365D")
    f_sub = Font(name="Segoe UI", size=9, italic=True, color="4A5568")
    f_hdr = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    f_bold = Font(name="Segoe UI", size=9, bold=True)
    f_reg = Font(name="Segoe UI", size=9)
    f_win = Font(name="Segoe UI", size=9, bold=True, color="155724")

    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")
    border = Border(
        left=Side(style="thin", color="CBD5E0"),
        right=Side(style="thin", color="CBD5E0"),
        top=Side(style="thin", color="CBD5E0"),
        bottom=Side(style="thin", color="CBD5E0"),
    )

    ws1["A1"] = "ORACLE UPCOMING MATCHWEEK: EXECUTIVE QUANTITATIVE DOSSIER (ZERO-FDUK)"
    ws1["A1"].font = f_title
    ws1["A2"] = f"Source: {source_name} | Loaded Bundles: {len(bundles)} Green-Tier Competitions | Flat 1.0u | Odds >= 1.50 | EV >= +5%"
    ws1["A2"].font = f_sub

    hdr1 = ["Competition", "Trained Through", "Historical N", "Physics (ρ / κ)", "Upcoming Fixtures", "Totals Bets", "BTTS Bets", "Total Stake (u)", "Stream Status"]
    for ci, h in enumerate(hdr1, 1):
        c = ws1.cell(4, ci, h)
        c.fill = navy
        c.font = f_hdr
        c.alignment = center

    r_i = 5
    for lk, b in sorted(bundles.items(), key=lambda kv: kv[1].display_name):
        sub_p = all_preds[all_preds["Competition"] == b.display_name] if not all_preds.empty else pd.DataFrame()
        sub_t = tickets_df[tickets_df["Competition"] == b.display_name] if not tickets_df.empty else pd.DataFrame()
        n_up = len(sub_p)
        n_tot = int((sub_t["Market"] == "Totals").sum()) if not sub_t.empty else 0
        n_bt = int((sub_t["Market"] == "BTTS").sum()) if not sub_t.empty else 0
        st_str = f"Tot: {'ON' if b.tot_gate.enabled else 'OFF'} | BTTS: {'ON' if b.bt_gate.enabled else 'OFF'}"
        vals = [b.display_name, b.trained_through_date, b.n_historical_matches, f"{b.rho:+.2f} / {b.dispersion:.2f}", n_up, n_tot, n_bt, float(n_tot + n_bt), st_str]
        for ci, v in enumerate(vals, 1):
            c = ws1.cell(r_i, ci, v)
            c.border = border
            c.font = f_reg
            c.alignment = left if ci in (1, 9) else center
        r_i += 1

    tot_vals = [
        "COMBINED SYNDICATE PORTFOLIO", "—", sum(b.n_historical_matches for b in bundles.values()), "—",
        len(all_preds), int((tickets_df["Market"] == "Totals").sum()) if not tickets_df.empty else 0,
        int((tickets_df["Market"] == "BTTS").sum()) if not tickets_df.empty else 0,
        float(len(tickets_df)), "Strict Flat 1.0u Policy",
    ]
    for ci, v in enumerate(tot_vals, 1):
        c = ws1.cell(r_i, ci, v)
        c.border = border
        c.fill = tot_fill
        c.font = f_bold
        c.alignment = left if ci in (1, 9) else center

    # Tab 2: Actionable Bets Card
    ws2 = wb.create_sheet(title="Actionable Bets Card")
    ws2["A1"] = "OFFICIAL SYNDICATE ACTIONABLE BETTING CARD (FLAT 1.0u | ODDS >= 1.50 | EV >= +5%)"
    ws2["A1"].font = f_title
    hdr2 = ["Ticket #", "Competition", "Date", "Time", "Match", "Market", "Engine Pick", "Odds", "Model Prob %", "EV %", "Stake (u)", "Most Likely Score", "Shock Alert"]
    for ci, h in enumerate(hdr2, 1):
        c = ws2.cell(3, ci, h)
        c.fill = navy
        c.font = f_hdr
        c.alignment = center

    if not tickets_df.empty:
        for idx, (_, t) in enumerate(tickets_df.iterrows(), 1):
            vals = [
                idx, t["Competition"], t["Date"], t["Time"], t["Match"], t["Market"],
                t["Pick"], t["Odds"], f"{t['Model_Prob']*100:.1f}%", f"{(t['EV_Ratio']-1)*100:+.1f}%",
                1.0, t["Most_Likely_Score"], t["Shock_Alert"],
            ]
            for ci, v in enumerate(vals, 1):
                c = ws2.cell(idx + 3, ci, v)
                c.border = border
                c.font = f_win if ci == 7 else f_reg
                if ci == 7:
                    c.fill = green
                c.alignment = left if ci in (2, 5, 7, 13) else center
    else:
        ws2.cell(4, 1, "No upcoming fixtures cleared the strict +5% EV & 3/3 Val-Fold deployment gates. (Capital Preserved — The Power of the Pass).").font = f_sub

    # Tab 3: All Green-Tier Upcoming Predictions
    ws3 = wb.create_sheet(title="All Green-Tier Predictions")
    ws3["A1"] = "COMPLETE UPCOMING FIXTURE PROBABILITIES & EXPLICIT PASS DIAGNOSTICS"
    ws3["A1"].font = f_title
    hdr3 = ["Competition", "Date", "Time", "Match", "Exp λH", "Exp λA", "Most Likely Score", "Shock Alert", "Over 2.5 %", "Under 2.5 %", "BTTS Yes %", "BTTS No %", "Totals Decision", "BTTS Decision"]
    for ci, h in enumerate(hdr3, 1):
        c = ws3.cell(3, ci, h)
        c.fill = slate
        c.font = f_hdr
        c.alignment = center

    if not all_preds.empty:
        for idx, (_, p) in enumerate(all_preds.iterrows(), 1):
            vals = [
                p["Competition"], p["Date"], p["Time"], p["Match"],
                p["Exp_Goals_Home"], p["Exp_Goals_Away"], p["Most_Likely_Score"], p["Shock_Alert"],
                f"{p['Prob_Over_2.5_%']:.1f}%", f"{p['Prob_Under_2.5_%']:.1f}%",
                f"{p['Prob_BTTS_Yes_%']:.1f}%", f"{p['Prob_BTTS_No_%']:.1f}%",
                p["Totals_Decision"], p["BTTS_Decision"],
            ]
            for ci, v in enumerate(vals, 1):
                c = ws3.cell(idx + 3, ci, v)
                c.border = border
                is_bet = ci in (13, 14) and not str(v).startswith("PASS")
                c.font = f_win if is_bet else f_reg
                if is_bet:
                    c.fill = green
                c.alignment = left if ci in (1, 4, 8, 13, 14) else center

    for ws in wb.worksheets:
        ws.freeze_panes = "A4" if ws.title != "Executive Scorecard" else "A5"
        for col in ws.columns:
            ml = max(len(str(cell.value or "")) for cell in col)
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(ml + 4, 12), 52)

    out_excel.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out_excel))


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Oracle Universal Upcoming Matchweek Predictor (Zero-FDUK)")
    parser.add_argument("--input", type=str, default=str(DEFAULT_UPCOMING_CSV), help="Path to upcoming fixtures CSV")
    parser.add_argument("--out-excel", type=str, default=str(DEFAULT_OUT_EXCEL), help="Output Excel dossier path")
    parser.add_argument("--out-csv", type=str, default=str(DEFAULT_OUT_CSV), help="Output actionable tickets CSV path")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"❌ Upcoming fixtures CSV not found: {in_path}")
        sys.exit(1)

    bundles = load_all_champion_bundles()
    print("=" * 100)
    print(f"🏆 ORACLE UNIVERSAL UPCOMING PREDICTOR | Loaded {len(bundles)} Serialized Green-Tier Bundles")
    print("=" * 100)

    raw_df = pd.read_csv(in_path, low_memory=False)
    clean_odds_df, _ = sanitize_odds_dataframe(raw_df)
    clean_odds_df["HomeTeam"] = clean_odds_df["HomeTeam"].map(canonicalize_team_name)
    clean_odds_df["AwayTeam"] = clean_odds_df["AwayTeam"].map(canonicalize_team_name)
    clean_odds_df["Date_Clean"] = pd.to_datetime(clean_odds_df["Date"], format="mixed", errors="coerce")

    # Resolve every row through the 54-Competition Green Tier Gatekeeper
    keys = []
    non_green = 0
    for _, r in clean_odds_df.iterrows():
        sp = resolve_competition(str(r.get("Country", "")), str(r.get("Competition", "")))
        if sp is None:
            non_green += 1
            keys.append("")
        else:
            keys.append(sp.league_key)
    clean_odds_df["_lkey"] = keys

    matched_df = clean_odds_df[clean_odds_df["_lkey"].isin(bundles.keys())].copy()
    print(f"Scanned {len(raw_df)} upcoming rows -> Non-Green filtered={non_green} | Matched to active bundles={len(matched_df)}")

    pred_rows: List[Dict] = []
    ticket_rows: List[Dict] = []

    for lk, grp in matched_df.groupby("_lkey", sort=False):
        b = bundles[lk]
        preds = b.predict_upcoming(grp)
        pred_rows.extend(preds)
        for p in preds:
            if p["Totals_Exec"]:
                ticket_rows.append({
                    "Competition": p["Competition"], "Date": p["Date"], "Time": p["Time"],
                    "Match": p["Match"], "Market": "Totals", "Pick": p["Totals_Decision"],
                    "Odds": p["Totals_Odds"], "Model_Prob": p["Totals_Prob"], "EV_Ratio": p["Totals_EV"],
                    "Stake_Units": 1.0, "Most_Likely_Score": p["Most_Likely_Score"], "Shock_Alert": p["Shock_Alert"],
                })
            if p["BTTS_Exec"]:
                ticket_rows.append({
                    "Competition": p["Competition"], "Date": p["Date"], "Time": p["Time"],
                    "Match": p["Match"], "Market": "BTTS", "Pick": p["BTTS_Decision"],
                    "Odds": p["BTTS_Odds"], "Model_Prob": p["BTTS_Prob"], "EV_Ratio": p["BTTS_EV"],
                    "Stake_Units": 1.0, "Most_Likely_Score": p["Most_Likely_Score"], "Shock_Alert": p["Shock_Alert"],
                })

    all_preds_df = pd.DataFrame(pred_rows)
    tickets_df = pd.DataFrame(
        ticket_rows,
        columns=["Competition", "Date", "Time", "Match", "Market", "Pick", "Odds", "Model_Prob", "EV_Ratio", "Stake_Units", "Most_Likely_Score", "Shock_Alert"],
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    all_preds_df.to_csv(DEFAULT_ALL_CSV, index=False)
    tickets_df.to_csv(Path(args.out_csv), index=False)
    build_executive_upcoming_workbook(all_preds_df, tickets_df, bundles, Path(args.out_excel), in_path.name)

    print(f"✅ Scored {len(all_preds_df)} Green-Tier fixtures -> {len(tickets_df)} actionable +5% EV tickets ({time.time()-t0:.2f}s)")
    print(f"   Excel Dossier : {args.out_excel}")
    print(f"   Actionable CSV: {args.out_csv}")


if __name__ == "__main__":
    main()
