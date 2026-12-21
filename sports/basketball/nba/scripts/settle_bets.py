"""
NBA PREDICTION AUDIT & BET SETTLEMENT ENGINE
============================================
Automated retrospective grading, Closing Line Value (CLV) auditing, and model version scorecard.

Workflow:
1. Loads betting_audit_ledger.csv (un-settled PENDING bets).
2. Matches against newly completed games in nba_historical.csv.
3. Automatically grades every bet: WIN, LOSS, or PUSH.
4. Computes Closing Line Value (CLV%) using pre-match vs closing market odds.
5. Flags diagnostic reasons for losses (e.g. BLOWOUT_SKEW, COLD_SHOOTING, CORRELATION_MISS).
6. Displays institutional model performance scorecard grouped by Model Version.
"""

import sys
import re
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

# Configure Windows terminal encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
DEFAULT_LEDGER_CSV = DATA_DIR / "betting_audit_ledger.csv"
DEFAULT_HISTORICAL_CSV = DATA_DIR / "nba_historical.csv"


def clean_team_name(name: str) -> str:
    """Normalize team names for robust string matching."""
    if not isinstance(name, str):
        return ""
    n = name.strip().lower()
    n = re.sub(r'[^a-z0-9 ]', '', n)
    return n


def parse_pick_details(pick_str: str, market: str):
    """
    Parses selection string into structured components.
    Examples:
      'FT Over 241.0' -> {'direction': 'Over', 'line': 241.0, 'team': None}
      'Q1 Under 62.5' -> {'direction': 'Under', 'line': 62.5, 'team': None}
      'Atlanta Hawks -4' -> {'direction': None, 'line': -4.0, 'team': 'Atlanta Hawks'}
      'Houston Rockets ML' -> {'direction': None, 'line': 0.0, 'team': 'Houston Rockets'}
    """
    res = {'direction': None, 'line': None, 'team': None}
    p = str(pick_str).strip()

    if 'Over' in p:
        res['direction'] = 'Over'
        m = re.search(r'Over\s+([0-9.]+)', p)
        if m:
            res['line'] = float(m.group(1))
    elif 'Under' in p:
        res['direction'] = 'Under'
        m = re.search(r'Under\s+([0-9.]+)', p)
        if m:
            res['line'] = float(m.group(1))
    elif 'ML' in p:
        res['team'] = p.replace(' ML', '').strip()
    elif market in ['FT_Spread', '1H_Spread']:
        m = re.search(r'^(.*?)\s+([+-]?[0-9.]+)$', p)
        if m:
            res['team'] = m.group(1).strip()
            res['line'] = float(m.group(2))
        else:
            res['team'] = p
    return res


def evaluate_bet(row: pd.Series, hist_match: pd.Series) -> dict:
    """
    Grades an individual pending bet against historical game results.
    Returns outcome, PnL, closing odds, CLV, error points, and diagnostics.
    """
    market = str(row['Market'])
    pick = str(row['Pick'])
    odds = float(row['Odds'])
    units = float(row.get('Rec_Units', 1.0)) if pd.notnull(row.get('Rec_Units')) else 1.0
    
    model_proj = np.nan
    raw_proj = row.get('Model_Proj_Pts')
    if pd.notnull(raw_proj):
        try:
            model_proj = float(raw_proj)
        except Exception:
            if market in ['FT_Spread', '1H_Spread']:
                m = re.search(r'Spread:\s*([+-]?[0-9.]+)', str(raw_proj))
                if m:
                    model_proj = float(m.group(1))
            else:
                m = re.search(r'Total:\s*([0-9.]+)', str(raw_proj))
                if not m:
                    m = re.search(r'([0-9.]+)\s*pts', str(raw_proj))
                if m:
                    model_proj = float(m.group(1))

    home_team = str(hist_match['HomeTeam'])
    away_team = str(hist_match['AwayTeam'])
    h_score = float(hist_match['FT_HomeScore'])
    a_score = float(hist_match['FT_AwayScore'])
    ft_total = h_score + a_score
    q1_total = float(hist_match['Q1_HomeScore']) + float(hist_match['Q1_AwayScore']) if pd.notnull(hist_match.get('Q1_HomeScore')) and pd.notnull(hist_match.get('Q1_AwayScore')) else np.nan
    ht_total = float(hist_match['HT_HomeScore']) + float(hist_match['HT_AwayScore']) if pd.notnull(hist_match.get('HT_HomeScore')) and pd.notnull(hist_match.get('HT_AwayScore')) else np.nan

    parsed = parse_pick_details(pick, market)
    outcome = "UNKNOWN"
    pnl = 0.0
    closing_odds = np.nan
    error_pts = np.nan
    actual_pts_disp = ""
    diag_flags = []

    # Check Blowout
    margin = abs(h_score - a_score)
    if margin >= 18:
        diag_flags.append(f"BLOWOUT_MARGIN_{int(margin)}")

    if market == 'FT_OU':
        actual_pts_disp = f"FT {ft_total:.0f} pts"
        error_pts = ft_total - model_proj if pd.notnull(model_proj) else np.nan
        closing_odds = float(hist_match['OU_FT_Over']) if parsed['direction'] == 'Over' and pd.notnull(hist_match.get('OU_FT_Over')) else (float(hist_match['OU_FT_Under']) if pd.notnull(hist_match.get('OU_FT_Under')) else np.nan)
        if parsed['line'] is not None:
            if ft_total > parsed['line']:
                outcome = "WIN" if parsed['direction'] == 'Over' else "LOSS"
            elif ft_total < parsed['line']:
                outcome = "WIN" if parsed['direction'] == 'Under' else "LOSS"
            else:
                outcome = "PUSH"

    elif market == '1H_OU':
        actual_pts_disp = f"1H {ht_total:.0f} pts" if pd.notnull(ht_total) else "1H N/A"
        error_pts = ht_total - model_proj if pd.notnull(model_proj) and pd.notnull(ht_total) else np.nan
        closing_odds = float(hist_match['OU_1H_Over']) if parsed['direction'] == 'Over' and pd.notnull(hist_match.get('OU_1H_Over')) else (float(hist_match['OU_1H_Under']) if pd.notnull(hist_match.get('OU_1H_Under')) else np.nan)
        if parsed['line'] is not None and pd.notnull(ht_total):
            if ht_total > parsed['line']:
                outcome = "WIN" if parsed['direction'] == 'Over' else "LOSS"
            elif ht_total < parsed['line']:
                outcome = "WIN" if parsed['direction'] == 'Under' else "LOSS"
            else:
                outcome = "PUSH"

    elif market == 'Q1_OU':
        actual_pts_disp = f"Q1 {q1_total:.0f} pts" if pd.notnull(q1_total) else "Q1 N/A"
        error_pts = q1_total - model_proj if pd.notnull(model_proj) and pd.notnull(q1_total) else np.nan
        closing_odds = float(hist_match['OU_Q1_Over']) if parsed['direction'] == 'Over' and pd.notnull(hist_match.get('OU_Q1_Over')) else (float(hist_match['OU_Q1_Under']) if pd.notnull(hist_match.get('OU_Q1_Under')) else np.nan)
        if parsed['line'] is not None and pd.notnull(q1_total):
            if q1_total > parsed['line']:
                outcome = "WIN" if parsed['direction'] == 'Over' else "LOSS"
            elif q1_total < parsed['line']:
                outcome = "WIN" if parsed['direction'] == 'Under' else "LOSS"
            else:
                outcome = "PUSH"

    elif market == 'FT_ML':
        pick_team = clean_team_name(parsed['team'])
        is_home_pick = clean_team_name(home_team) in pick_team or pick_team in clean_team_name(home_team)
        actual_winner = "Home" if h_score > a_score else ("Away" if a_score > h_score else "Tie")
        actual_pts_disp = f"{home_team} {h_score:.0f} - {away_team} {a_score:.0f}"
        closing_odds = float(hist_match['HA_FT_Home']) if is_home_pick and pd.notnull(hist_match.get('HA_FT_Home')) else (float(hist_match['HA_FT_Away']) if pd.notnull(hist_match.get('HA_FT_Away')) else np.nan)
        if is_home_pick:
            outcome = "WIN" if actual_winner == "Home" else "LOSS"
        else:
            outcome = "WIN" if actual_winner == "Away" else "LOSS"

    elif market == 'FT_Spread':
        pick_team = clean_team_name(parsed['team'])
        is_home_pick = clean_team_name(home_team) in pick_team or pick_team in clean_team_name(home_team)
        spread_line = parsed['line'] if parsed['line'] is not None else 0.0
        
        # Net margin from picked team's perspective
        pick_margin = (h_score - a_score) if is_home_pick else (a_score - h_score)
        actual_pts_disp = f"Margin: {pick_margin:+.0f} pts"
        error_pts = pick_margin - model_proj if pd.notnull(model_proj) else np.nan
        
        covered_diff = pick_margin + spread_line
        if covered_diff > 0:
            outcome = "WIN"
        elif covered_diff < 0:
            outcome = "LOSS"
        else:
            outcome = "PUSH"

    # Compute PnL
    if outcome == "WIN":
        pnl = round((odds - 1.0) * units, 2)
    elif outcome == "LOSS":
        pnl = round(-units, 2)
    elif outcome == "PUSH":
        pnl = 0.0

    # Closing Line Value (CLV%)
    # Positive CLV means scraped odds were higher than the market closed at (Beat the closing line)
    clv_pct = np.nan
    if pd.notnull(closing_odds) and closing_odds > 1.0:
        clv_pct = round(((odds / closing_odds) - 1.0) * 100.0, 2)
        if clv_pct > 1.5:
            diag_flags.append(f"BEAT_CLV_+{clv_pct:.1f}%")
        elif clv_pct < -2.0:
            diag_flags.append(f"NEGATIVE_CLV_{clv_pct:.1f}%")

    if pd.notnull(error_pts) and abs(error_pts) >= 16.0:
        diag_flags.append("HIGH_PROJ_ERROR")

    score_summary = f"{home_team} {int(h_score)} - {away_team} {int(a_score)} ({actual_pts_disp})"

    return {
        'Status': 'SETTLED',
        'Actual_Score': score_summary,
        'Outcome': outcome,
        'Closing_Odds': round(closing_odds, 2) if pd.notnull(closing_odds) else np.nan,
        'CLV_%': clv_pct,
        'PnL_Units': pnl,
        'Error_Pts': round(error_pts, 1) if pd.notnull(error_pts) else np.nan,
        'Diagnostic_Notes': "; ".join(diag_flags) if diag_flags else "NORMAL_FLOW"
    }


def safe_save_csv(df: pd.DataFrame, target_path: Path, index: bool = False) -> Path:
    """Saves a DataFrame to CSV, with graceful fallback if the target file is locked by Excel."""
    target = Path(target_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=index)
        return target
    except PermissionError:
        fallback = target.parent / f"{target.stem}_latest{target.suffix}"
        print(f"\n⚠️  [FILE LOCK: EXCEL] '{target.name}' is open in another program (e.g., Excel).")
        print(f"   Saving latest output to: '{fallback.name}' instead.")
        fallback.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(fallback, index=index)
        return fallback


def settle_audit_ledger(ledger_path: Path = None, historical_path: Path = None) -> pd.DataFrame:
    """
    Scans the audit ledger for PENDING bets and settles them against finished matches.
    """
    l_path = ledger_path or DEFAULT_LEDGER_CSV
    h_path = historical_path or DEFAULT_HISTORICAL_CSV

    if not l_path.exists():
        print(f"Audit ledger not found at: {l_path}. No pending bets to settle.")
        return pd.DataFrame()

    if not h_path.exists():
        print(f"Historical results file not found at: {h_path}.")
        return pd.DataFrame()

    df_ledger = pd.read_csv(l_path, low_memory=False)
    if df_ledger.empty:
        print("Audit ledger is empty.")
        return df_ledger

    for col in ['Actual_Score', 'Status', 'Outcome', 'Diagnostic_Notes']:
        if col in df_ledger.columns:
            df_ledger[col] = df_ledger[col].astype(object)

    pending_mask = df_ledger['Status'] == 'PENDING'
    pending_count = pending_mask.sum()
    print(f"\nAudit Ledger: {len(df_ledger)} total bets recorded | {pending_count} currently PENDING settlement.")

    if pending_count == 0:
        print("All recorded bets are already settled!")
        print_audit_scorecard(df_ledger)
        return df_ledger

    # Load historical database
    df_hist = pd.read_csv(h_path, low_memory=False)
    df_hist['Date_Clean'] = pd.to_datetime(df_hist['Date'], format='mixed', errors='coerce')
    df_hist_finished = df_hist[
        (df_hist['Match_Status'] == 'Finished') &
        pd.notnull(df_hist['FT_HomeScore']) &
        pd.notnull(df_hist['FT_AwayScore'])
    ].copy()

    settled_this_run = 0
    for idx, r in df_ledger[pending_mask].iterrows():
        b_date = pd.to_datetime(r['Date'], format='mixed', errors='coerce')
        m_str = str(r['Matchup'])
        
        # Parse teams from 'Away @ Home'
        if '@' in m_str:
            away_cand, home_cand = m_str.split('@')[0].strip(), m_str.split('@')[1].strip()
        else:
            continue

        c_home = clean_team_name(home_cand)
        c_away = clean_team_name(away_cand)

        # Match in history (same date +/- 1 day for timezone buffer, and matching teams)
        cand_matches = df_hist_finished[
            (df_hist_finished['Date_Clean'].dt.date >= (b_date.date() - pd.Timedelta(days=1))) &
            (df_hist_finished['Date_Clean'].dt.date <= (b_date.date() + pd.Timedelta(days=1)))
        ]

        matched_row = None
        for _, h_row in cand_matches.iterrows():
            h_home = clean_team_name(str(h_row['HomeTeam']))
            h_away = clean_team_name(str(h_row['AwayTeam']))
            if (c_home in h_home or h_home in c_home) and (c_away in h_away or h_away in c_away):
                matched_row = h_row
                break

        if matched_row is not None:
            res = evaluate_bet(r, matched_row)
            for k, v in res.items():
                df_ledger.at[idx, k] = v
            settled_this_run += 1
            print(f"  Graded: [{res['Outcome']}] {r['Matchup']} -> {r['Pick']} (PnL: {res['PnL_Units']:+g}u) | Note: {res['Diagnostic_Notes']}")

    if settled_this_run > 0:
        safe_save_csv(df_ledger, l_path, index=False)
        print(f"\nSuccessfully graded and saved {settled_this_run} newly settled bets to {l_path.name}!")
    else:
        print("No newly completed games matched pending bets yet.")

    print_audit_scorecard(df_ledger)
    return df_ledger


def print_audit_scorecard(df_ledger: pd.DataFrame):
    """
    Renders an institutional model audit scorecard grouped by Model Version.
    """
    settled = df_ledger[df_ledger['Status'] == 'SETTLED'].copy()
    if settled.empty:
        print("\nNo bets have completed/settled yet. Scorecard will populate after games finish.")
        return

    print("\n" + "=" * 105)
    print("📊 INSTITUTIONAL NBA MODEL VERSION AUDIT & RETROSPECTIVE SCORECARD")
    print("   Evaluates Out-of-Sample Profitability, Strike Rates, and Closing Line Value (CLV)")
    print("=" * 105)

    summary_rows = []
    for m_ver, grp in settled.groupby('Model_Version'):
        n_bets = len(grp)
        wins = (grp['Outcome'] == 'WIN').sum()
        losses = (grp['Outcome'] == 'LOSS').sum()
        pushes = (grp['Outcome'] == 'PUSH').sum()
        win_pct = (wins / max(1, (wins + losses))) * 100.0
        tot_units_bet = grp['Rec_Units'].sum() if 'Rec_Units' in grp.columns else float(n_bets)
        net_pnl = grp['PnL_Units'].sum()
        roi_pct = (net_pnl / max(0.1, tot_units_bet)) * 100.0
        
        valid_clv = grp['CLV_%'].dropna()
        avg_clv = valid_clv.mean() if len(valid_clv) > 0 else 0.0
        
        valid_err = grp['Error_Pts'].dropna().abs()
        avg_err = valid_err.mean() if len(valid_err) > 0 else 0.0

        summary_rows.append({
            'Model_Version': m_ver,
            'Bets': n_bets,
            'Record': f"{wins}-{losses}-{pushes}",
            'Win_%': f"{win_pct:.1f}%",
            'Total_Staked': f"{tot_units_bet:.1f}u",
            'Net_PnL': f"{net_pnl:+.2f}u",
            'ROI_%': f"{roi_pct:+.1f}%",
            'Avg_CLV_%': f"{avg_clv:+.2f}%",
            'Avg_Proj_Error': f"±{avg_err:.1f} pts"
        })

    df_score = pd.DataFrame(summary_rows)
    print(df_score.to_string(index=False))
    print("=" * 105 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Settle pending NBA audit bets against historical results.")
    parser.add_argument("--ledger", type=str, default=str(DEFAULT_LEDGER_CSV), help="Path to audit ledger CSV")
    parser.add_argument("--history", type=str, default=str(DEFAULT_HISTORICAL_CSV), help="Path to historical database CSV")
    args = parser.parse_args()

    settle_audit_ledger(Path(args.ledger), Path(args.history))
