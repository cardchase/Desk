"""
sports/soccer/scripts/predict_all_upcoming_universe.py
========================================================================================
Universal Upcoming Soccer Forecaster (Trained Oracle Tier 1 + Vanilla Dixon-Coles Tier 2)
========================================================================================
Scores EVERY upcoming fixture in `sports/soccer/data/soccer_upcoming.csv` across the
entire global soccer universe (~377+ matches across 3 days):
  - Tier 1 (Emerald Green Highlight): English Premier League (Crown Jewel — Option B-2.1
    Forward-Coherent DIBP-MLE serialized `ChampionBundle`).
  - Tier 1 (Mint Green Highlight): All other 11 Trained Green-Tier Oracle Leagues using
    their exact serialized `ChampionBundle` (100% Train/Serve Parity).
  - Tier 2 (Vanilla Dixon-Coles Universe): All remaining global competitions scored via
    Power-devigged Market-Implied (λH, λA) + Diagonal-Inflated Dixon-Coles 10x10 matrix
    for fun / full-universe visibility (strictly Forecast-Only, zero betting claims).

Output:
  - `sports/soccer/soccer_upcoming_predictions.xlsx`
========================================================================================
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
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
    _build_upgraded_dibp_matrix,
    _extract_dibp_matrix_metrics,
    _solve_match_display_xgs,
)

SOCCER_DIR = ROOT_DIR / "sports/soccer"
DATA_DIR = SOCCER_DIR / "data"
LEAGUES_DIR = SOCCER_DIR / "leagues"

DEFAULT_UPCOMING_CSV = DATA_DIR / "soccer_upcoming.csv"
DEFAULT_OUT_EXCEL = SOCCER_DIR / "soccer_upcoming_predictions.xlsx"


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


def format_threat_bar(lh: float, la: float) -> str:
    tot = max(lh + la, 0.01)
    h_pct = int(round(100.0 * lh / tot))
    a_pct = 100 - h_pct
    blocks = max(0, min(10, int(round(h_pct / 10.0))))
    bar = "█" * blocks + "|" + "░" * (10 - blocks)
    return f"◄ {h_pct}% [{bar}] {a_pct}% ►"


def _pick_vanilla_coherent_scoreline(mat: np.ndarray, lh: float, la: float) -> str:
    """Coherent Dixon-Coles scoreline selector (low-flip risk-minimized MAP over 10x10 matrix)."""
    # Compute expected directional flip-aware utility (consistent with Option B-2.1 philosophy)
    n = mat.shape[0]
    p_h = float(np.tril(mat, -1).sum())
    p_d = float(np.trace(mat))
    p_a = float(np.triu(mat, 1).sum())
    best_score = "1-1"
    best_val = -1e9
    for h in range(min(n, 7)):
        for a in range(min(n, 7)):
            p_ij = float(mat[h, a])
            # Penalize flip risk if predicting a winner against strong opposite probability
            if h > a:
                flip_pen = 1.15 * p_a
            elif a > h:
                flip_pen = 1.15 * p_h
            else:
                flip_pen = 0.0
            # Light closeness reward to (lh, la) so high-xG matches aren't collapsed to 1-1
            dist_pen = 0.015 * ((h - lh) ** 2 + (a - la) ** 2)
            score_val = p_ij - 0.12 * flip_pen - dist_pen
            if score_val > best_val:
                best_val = score_val
                best_score = f"{h}-{a}"
    return best_score


def score_vanilla_dc_row(row: pd.Series) -> Dict[str, Any]:
    """Scores any global fixture via Market-Implied (λH, λA) + Diagonal-Inflated Dixon-Coles."""
    oh = float(row.get("FT_HomeOdds", np.nan)) if pd.notna(row.get("FT_HomeOdds")) else np.nan
    od = float(row.get("FT_DrawOdds", np.nan)) if pd.notna(row.get("FT_DrawOdds")) else np.nan
    oa = float(row.get("FT_AwayOdds", np.nan)) if pd.notna(row.get("FT_AwayOdds")) else np.nan
    o25 = float(row.get("OU25_Over", np.nan)) if pd.notna(row.get("OU25_Over")) else np.nan
    u25 = float(row.get("OU25_Under", np.nan)) if pd.notna(row.get("OU25_Under")) else np.nan
    by = float(row.get("BTTS_Yes", np.nan)) if pd.notna(row.get("BTTS_Yes")) else np.nan
    bn = float(row.get("BTTS_No", np.nan)) if pd.notna(row.get("BTTS_No")) else np.nan

    # Fair OU2.5 probability if available; fallback to neutral 0.50 if missing
    p_mkt_ov = np.nan
    if np.isfinite(o25) and np.isfinite(u25) and o25 > 1.01 and u25 > 1.01:
        inv_o, inv_u = 1.0 / o25, 1.0 / u25
        if inv_o + inv_u > 0.0:
            p_mkt_ov = float(inv_o / (inv_o + inv_u))
    p_ov_target = p_mkt_ov if np.isfinite(p_mkt_ov) else 0.50

    xh, xa, _, _, _ = _solve_match_display_xgs(
        oh, od, oa, p_ov_target, p_mkt_ov, 1.45, 1.15, -0.06, 0.008,
    )
    lh = float(np.clip(xh, 0.25, 4.20))
    la = float(np.clip(xa, 0.25, 4.20))

    mat = _build_upgraded_dibp_matrix(lh, la, rho=-0.06, delta_diag=0.008)
    _, _, p_h, p_d, p_a, p_o25, p_btts, _ = _extract_dibp_matrix_metrics(mat)
    p_1x = p_h + p_d
    p_x2 = p_d + p_a
    mls = _pick_vanilla_coherent_scoreline(mat, lh, la)

    return {
        "Tier_Rank": 3,
        "Confidence_Tier": "⚪ VANILLA DC (Universe)",
        "Country": str(row.get("Country", "")),
        "Competition": str(row.get("Competition", "")),
        "Date": str(row.get("Date", "")),
        "Time": str(row.get("Time", "")),
        "HomeTeam": str(row.get("HomeTeam", "")),
        "AwayTeam": str(row.get("AwayTeam", "")),
        "Exp_H": round(lh, 2),
        "Exp_A": round(la, 2),
        "Threat_Bar": format_threat_bar(lh, la),
        "Most_Likely_Score": mls,
        "Over_25_Pct": round(p_o25 * 100.0, 1),
        "Under_25_Pct": round((1.0 - p_o25) * 100.0, 1),
        "BTTS_Yes_Pct": round(p_btts * 100.0, 1),
        "BTTS_No_Pct": round((1.0 - p_btts) * 100.0, 1),
        "Home_Win_Pct": round(p_h * 100.0, 1),
        "Draw_Pct": round(p_d * 100.0, 1),
        "Away_Win_Pct": round(p_a * 100.0, 1),
        "DC_1X_Pct": round(p_1x * 100.0, 1),
        "DC_X2_Pct": round(p_x2 * 100.0, 1),
        "FT_HomeOdds": round(oh, 2) if np.isfinite(oh) else None,
        "FT_DrawOdds": round(od, 2) if np.isfinite(od) else None,
        "FT_AwayOdds": round(oa, 2) if np.isfinite(oa) else None,
        "OU25_Over": round(o25, 2) if np.isfinite(o25) else None,
        "BTTS_Yes_Odds": round(by, 2) if np.isfinite(by) else None,
        "Engine_Note": "Vanilla Market-Implied Dixon-Coles (Forecast Only)",
    }


def build_universe_workbook(df_all: pd.DataFrame, out_excel: Path, n_bundles: int) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Upcoming Universe Forecasts"

    # Palette
    navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    slate = PatternFill(start_color="2B4C7E", end_color="2B4C7E", fill_type="solid")
    epl_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")       # Rich emerald green for EPL Crown Jewel
    oracle_fill = PatternFill(start_color="E2F4E9", end_color="E2F4E9", fill_type="solid")    # Soft mint green for other 11 Trained Oracle leagues
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")     # Subtle zebra for Vanilla DC
    white_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")

    f_title = Font(name="Segoe UI", size=14, bold=True, color="1B365D")
    f_sub = Font(name="Segoe UI", size=9, italic=True, color="4A5568")
    f_hdr = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    f_epl = Font(name="Segoe UI", size=9, bold=True, color="006100")
    f_ora = Font(name="Segoe UI", size=9, bold=True, color="155724")
    f_reg = Font(name="Segoe UI", size=9, color="1E293B")
    f_mls = Font(name="Segoe UI", size=10, bold=True, color="0F172A")
    f_bar = Font(name="Consolas", size=8, color="334155")

    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")
    border = Border(
        left=Side(style="thin", color="CBD5E0"),
        right=Side(style="thin", color="CBD5E0"),
        top=Side(style="thin", color="CBD5E0"),
        bottom=Side(style="thin", color="CBD5E0"),
    )

    n_epl = int((df_all["Tier_Rank"] == 1).sum())
    n_ora = int((df_all["Tier_Rank"] == 2).sum())
    n_van = int((df_all["Tier_Rank"] == 3).sum())

    ws["A1"] = "ORACLE UNIVERSAL SOCCER FORECASTS — TRAINED TIER 1 (GREEN) + FULL-UNIVERSE DIXON-COLES"
    ws["A1"].font = f_title
    ws["A2"] = (
        f"Total Upcoming Fixtures: {len(df_all)} | ⭐ EPL Crown Jewel (Option B-2.1): {n_epl} | "
        f"🟢 Other Trained Oracle Leagues ({n_bundles - 1} bundles): {n_ora} | "
        f"⚪ Vanilla Dixon-Coles (Global Universe): {n_van}"
    )
    ws["A2"].font = f_sub

    headers = [
        "Confidence Tier", "Date", "Time", "Country", "Competition",
        "Home Team", "Away Team",
        "Exp λH", "Exp λA", "Attack Threat Balance Bar", "Most Likely Score",
        "Over 2.5 %", "Under 2.5 %", "BTTS Yes %", "BTTS No %",
        "Home Win %", "Draw %", "Away Win %", "DC 1X %", "DC X2 %",
        "Mkt 1", "Mkt X", "Mkt 2", "Mkt O2.5", "Mkt BTTS Y",
        "Engine / Decision Note",
    ]
    for ci, h in enumerate(headers, 1):
        c = ws.cell(4, ci, h)
        c.fill = navy
        c.font = f_hdr
        c.alignment = center
        c.border = border
    ws.row_dimensions[4].height = 24

    cols_order = [
        "Confidence_Tier", "Date", "Time", "Country", "Competition",
        "HomeTeam", "AwayTeam",
        "Exp_H", "Exp_A", "Threat_Bar", "Most_Likely_Score",
        "Over_25_Pct", "Under_25_Pct", "BTTS_Yes_Pct", "BTTS_No_Pct",
        "Home_Win_Pct", "Draw_Pct", "Away_Win_Pct", "DC_1X_Pct", "DC_X2_Pct",
        "FT_HomeOdds", "FT_DrawOdds", "FT_AwayOdds", "OU25_Over", "BTTS_Yes_Odds",
        "Engine_Note",
    ]

    for idx, (_, r) in enumerate(df_all.iterrows(), 1):
        row_num = idx + 4
        tr = int(r["Tier_Rank"])
        if tr == 1:
            rfill = epl_fill
            rfont = f_epl
        elif tr == 2:
            rfill = oracle_fill
            rfont = f_ora
        else:
            rfill = zebra_fill if idx % 2 == 0 else white_fill
            rfont = f_reg

        for ci, col_key in enumerate(cols_order, 1):
            val = r[col_key]
            if pd.isna(val):
                val = None
            c = ws.cell(row_num, ci, val)
            c.fill = rfill
            c.border = border
            if col_key == "Most_Likely_Score":
                c.font = f_mls if tr == 3 else rfont
                c.alignment = center
            elif col_key == "Threat_Bar":
                c.font = f_bar
                c.alignment = center
            elif col_key in ("Confidence_Tier", "Country", "Competition", "HomeTeam", "AwayTeam", "Engine_Note"):
                c.font = rfont
                c.alignment = left
            else:
                c.font = rfont
                c.alignment = center
            if col_key in ("Over_25_Pct", "Under_25_Pct", "BTTS_Yes_Pct", "BTTS_No_Pct", "Home_Win_Pct", "Draw_Pct", "Away_Win_Pct", "DC_1X_Pct", "DC_X2_Pct") and val is not None:
                c.number_format = "0.0"
            elif col_key in ("Exp_H", "Exp_A", "FT_HomeOdds", "FT_DrawOdds", "FT_AwayOdds", "OU25_Over", "BTTS_Yes_Odds") and val is not None:
                c.number_format = "0.00"

    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:{get_column_letter(len(headers))}{len(df_all) + 4}"

    # Tab 2: Competition Summary
    ws2 = wb.create_sheet(title="Competition Summary")
    ws2["A1"] = "UPCOMING UNIVERSE BREAKDOWN BY COMPETITION & ENGINE TIER"
    ws2["A1"].font = f_title
    ws2["A2"] = f"Total Competitions: {df_all.groupby(['Country', 'Competition']).ngroups} | Total Matches: {len(df_all)}"
    ws2["A2"].font = f_sub

    hdr2 = ["Confidence Tier", "Country", "Competition", "Matches", "Avg Exp λH", "Avg Exp λA", "Avg Over 2.5 %", "Avg BTTS Yes %", "Avg Home Win %"]
    for ci, h in enumerate(hdr2, 1):
        c = ws2.cell(4, ci, h)
        c.fill = slate
        c.font = f_hdr
        c.alignment = center
        c.border = border
    ws2.row_dimensions[4].height = 22

    summary = (
        df_all.groupby(["Tier_Rank", "Confidence_Tier", "Country", "Competition"], as_index=False)
        .agg(
            Matches=("HomeTeam", "count"),
            Avg_H=("Exp_H", "mean"),
            Avg_A=("Exp_A", "mean"),
            Avg_O25=("Over_25_Pct", "mean"),
            Avg_BTTS=("BTTS_Yes_Pct", "mean"),
            Avg_HW=("Home_Win_Pct", "mean"),
        )
        .sort_values(["Tier_Rank", "Matches", "Country", "Competition"], ascending=[True, False, True, True])
    )
    for idx, (_, s) in enumerate(summary.iterrows(), 1):
        row_num = idx + 4
        tr = int(s["Tier_Rank"])
        rfill = epl_fill if tr == 1 else (oracle_fill if tr == 2 else (zebra_fill if idx % 2 == 0 else white_fill))
        rfont = f_epl if tr == 1 else (f_ora if tr == 2 else f_reg)
        vals = [
            s["Confidence_Tier"], s["Country"], s["Competition"], int(s["Matches"]),
            round(float(s["Avg_H"]), 2), round(float(s["Avg_A"]), 2),
            round(float(s["Avg_O25"]), 1), round(float(s["Avg_BTTS"]), 1), round(float(s["Avg_HW"]), 1),
        ]
        for ci, v in enumerate(vals, 1):
            c = ws2.cell(row_num, ci, v)
            c.fill = rfill
            c.font = rfont
            c.border = border
            c.alignment = left if ci in (1, 2, 3) else center

    ws2.freeze_panes = "A5"
    ws2.auto_filter.ref = f"A4:{get_column_letter(len(hdr2))}{len(summary) + 4}"

    # Auto-fit column widths cleanly
    for sheet in wb.worksheets:
        for col in sheet.columns:
            col_idx = col[0].column
            max_len = 0
            for cell in col:
                if cell.row <= 2:
                    continue
                v = str(cell.value or "")
                if len(v) > max_len:
                    max_len = len(v)
            sheet.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 3, 10), 42)

    out_excel.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out_excel))


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Universal Upcoming Soccer Forecaster (Trained Oracle + Vanilla Dixon-Coles)")
    parser.add_argument("--input", type=str, default=str(DEFAULT_UPCOMING_CSV), help="Path to upcoming fixtures CSV")
    parser.add_argument("--out-excel", type=str, default=str(DEFAULT_OUT_EXCEL), help="Output Excel workbook path")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"[ERROR] Upcoming CSV not found: {in_path}")
        sys.exit(1)

    bundles = load_all_champion_bundles()
    print("=" * 96)
    print(f"UNIVERSAL SOCCER UPCOMING FORECASTER | Loaded {len(bundles)} Trained Oracle Bundles + Vanilla Dixon-Coles")
    print("=" * 96)

    raw_df = pd.read_csv(in_path, low_memory=False)
    # Keep only valid event rows with # hash (or direct match URL) and at least 1X2 odds
    if "URL" in raw_df.columns:
        raw_df = raw_df.drop_duplicates(subset=["URL"]).copy()
    clean_df, _ = sanitize_odds_dataframe(raw_df)
    clean_df["HomeTeam"] = clean_df["HomeTeam"].map(canonicalize_team_name)
    clean_df["AwayTeam"] = clean_df["AwayTeam"].map(canonicalize_team_name)
    clean_df["Date_Clean"] = pd.to_datetime(clean_df["Date"], format="mixed", errors="coerce")

    lkeys = []
    for _, r in clean_df.iterrows():
        sp = resolve_competition(str(r.get("Country", "")), str(r.get("Competition", "")))
        lkeys.append(sp.league_key if sp is not None else "")
    clean_df["_lkey"] = lkeys

    rows_out: List[Dict[str, Any]] = []

    # 1. Score Tier 1 Trained Oracle Leagues with their exact ChampionBundles
    trained_mask = clean_df["_lkey"].isin(bundles.keys())
    trained_df = clean_df[trained_mask].copy()

    for lk, grp in trained_df.groupby("_lkey", sort=False):
        b = bundles[lk]
        preds = b.predict_upcoming(grp)
        is_epl = (lk == "premier_league")
        tier_rank = 1 if is_epl else 2
        tier_label = "⭐ EPL ORACLE (Tier 1)" if is_epl else "🟢 TRAINED ORACLE (Tier 1)"

        for pred, (_, orig) in zip(preds, grp.iterrows()):
            lh = float(pred["Exp_Goals_Home"])
            la = float(pred["Exp_Goals_Away"])
            # Derive coherent 1X2 & DC from the same DIBP matrix for display parity
            rho_v = float(b.forward_dc_cfg.get("rho", -0.06)) if b.forward_dc_cfg else -0.06
            dd_v = float(b.forward_dc_cfg.get("delta_diag", 0.008)) if b.forward_dc_cfg else 0.008
            mat = _build_upgraded_dibp_matrix(lh, la, rho=rho_v, delta_diag=dd_v)
            _, _, p_h, p_d, p_a, _, _, _ = _extract_dibp_matrix_metrics(mat)
            p_1x = p_h + p_d
            p_x2 = p_d + p_a

            t_dec = str(pred.get("Totals_Decision", ""))
            b_dec = str(pred.get("BTTS_Decision", ""))
            if not t_dec.startswith("PASS") or not b_dec.startswith("PASS"):
                note = f"ACTIONABLE: {t_dec} | {b_dec}"
            elif is_epl:
                note = "EPL Option B-2.1 Forward-Coherent DIBP-MLE (Trained)"
            else:
                note = f"Trained Oracle Bundle ({getattr(b, 'display_name', b.league_key)})"

            rows_out.append({
                "Tier_Rank": tier_rank,
                "Confidence_Tier": tier_label,
                "Country": str(orig.get("Country", "")),
                "Competition": str(orig.get("Competition", "")),
                "Date": str(orig.get("Date", "")),
                "Time": str(orig.get("Time", "")),
                "HomeTeam": str(orig.get("HomeTeam", "")),
                "AwayTeam": str(orig.get("AwayTeam", "")),
                "Exp_H": round(lh, 2),
                "Exp_A": round(la, 2),
                "Threat_Bar": format_threat_bar(lh, la),
                "Most_Likely_Score": str(pred["Most_Likely_Score"]),
                "Over_25_Pct": round(float(pred["Prob_Over_2.5_%"]), 1),
                "Under_25_Pct": round(float(pred["Prob_Under_2.5_%"]), 1),
                "BTTS_Yes_Pct": round(float(pred["Prob_BTTS_Yes_%"]), 1),
                "BTTS_No_Pct": round(float(pred["Prob_BTTS_No_%"]), 1),
                "Home_Win_Pct": round(p_h * 100.0, 1),
                "Draw_Pct": round(p_d * 100.0, 1),
                "Away_Win_Pct": round(p_a * 100.0, 1),
                "DC_1X_Pct": round(float(p_1x) * 100.0, 1),
                "DC_X2_Pct": round(float(p_x2) * 100.0, 1),
                "FT_HomeOdds": round(float(orig["FT_HomeOdds"]), 2) if pd.notna(orig.get("FT_HomeOdds")) else None,
                "FT_DrawOdds": round(float(orig["FT_DrawOdds"]), 2) if pd.notna(orig.get("FT_DrawOdds")) else None,
                "FT_AwayOdds": round(float(orig["FT_AwayOdds"]), 2) if pd.notna(orig.get("FT_AwayOdds")) else None,
                "OU25_Over": round(float(orig["OU25_Over"]), 2) if pd.notna(orig.get("OU25_Over")) else None,
                "BTTS_Yes_Odds": round(float(orig["BTTS_Yes"]), 2) if pd.notna(orig.get("BTTS_Yes")) else None,
                "Engine_Note": note,
            })

    # 2. Score Tier 2 Vanilla Dixon-Coles for ALL remaining upcoming matches globally
    vanilla_df = clean_df[~trained_mask].copy()
    for _, r in vanilla_df.iterrows():
        rows_out.append(score_vanilla_dc_row(r))

    out_df = pd.DataFrame(rows_out)
    out_df["_dt_sort"] = pd.to_datetime(out_df["Date"] + " " + out_df["Time"].astype(str), format="mixed", errors="coerce")
    out_df = out_df.sort_values(
        ["Tier_Rank", "_dt_sort", "Country", "Competition", "HomeTeam"],
        ascending=[True, True, True, True, True],
    ).drop(columns=["_dt_sort"]).reset_index(drop=True)

    out_excel = Path(args.out_excel)
    build_universe_workbook(out_df, out_excel, len(bundles))

    n_epl = int((out_df["Tier_Rank"] == 1).sum())
    n_ora = int((out_df["Tier_Rank"] == 2).sum())
    n_van = int((out_df["Tier_Rank"] == 3).sum())
    print(f"DONE in {time.time() - t0:.2f}s -> Scored {len(out_df)} upcoming matches!")
    print(f"  ⭐ EPL Crown Jewel (Tier 1) : {n_epl}")
    print(f"  🟢 Trained Oracle (Tier 1)  : {n_ora}")
    print(f"  ⚪ Vanilla DC (Universe)    : {n_van}")
    print(f"  Workbook saved to           : {out_excel}")


if __name__ == "__main__":
    main()
