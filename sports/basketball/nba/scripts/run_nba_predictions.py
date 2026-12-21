"""
NBA PREDICTION & BETTING COMMAND CENTER (INTERACTIVE RUNNER)
============================================================
Institutionalized, single-entrypoint command for NBA sports predictions and bet placements.

Workflow:
1. Interactive prompt or CLI flags:
   - Option to scrape fresh odds from OddsPortal (or use cached upcoming_games.csv)
   - Slate selection (Today, Tomorrow, All, or Custom Date)
2. Executes Master ML Prediction Engine (nba_master_predictor.py)
3. Generates two deliverables:
   - Detailed Multi-Market Card: test_NBA/weekly_betting_card.csv
   - Executive Actionable Checklist: test_NBA/actionable_betting_checklist.csv
4. Displays formatted Actionable Checklist with plain-English game notes directly on the console.

Usage:
  python test_NBA/run_nba_predictions.py                 # Fully interactive prompt menu
  python test_NBA/run_nba_predictions.py --today         # Predict today's games (skips prompts)
  python test_NBA/run_nba_predictions.py --tomorrow      # Predict tomorrow's games
  python test_NBA/run_nba_predictions.py --all           # Predict all upcoming games
  python test_NBA/run_nba_predictions.py --scrape        # Force scrape live OddsPortal odds first
  python test_NBA/run_nba_predictions.py --date "24 Oct" # Predict specific date
"""

import sys
import os
import subprocess
import argparse
from pathlib import Path
import datetime

# Configure Windows terminal encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
SCRAPER_SCRIPT = SCRIPT_DIR / "basketball_upcoming.py"
HISTORY_UPDATER_SCRIPT = SCRIPT_DIR / "update_nba_history.py"
PREDICTOR_SCRIPT = SCRIPT_DIR / "nba_master_predictor.py"
HISTORICAL_CSV = DATA_DIR / "nba_historical.csv"
UPCOMING_CSV = DATA_DIR / "upcoming_games.csv"
ACTIONABLE_CSV = DATA_DIR / "actionable_betting_checklist.csv"


def get_historical_status() -> dict:
    """Returns summary metadata about nba_historical.csv (row count, latest date, recent matchups, staleness)."""
    info = {
        "exists": HISTORICAL_CSV.exists(),
        "count": 0,
        "max_date_str": "Not Found",
        "days_behind": 999,
        "recent_games": []
    }
    if not info["exists"]:
        return info
    try:
        import pandas as pd
        df_h = pd.read_csv(HISTORICAL_CSV, usecols=['Date', 'HomeTeam', 'AwayTeam', 'FT_HomeScore', 'FT_AwayScore'], low_memory=False)
        info["count"] = len(df_h)
        tail_df = df_h.tail(200).copy()
        tail_df['Date_Clean'] = pd.to_datetime(tail_df['Date'], format='mixed', dayfirst=True, errors='coerce')
        max_dt = tail_df['Date_Clean'].max()
        if pd.notnull(max_dt):
            info["max_date_str"] = max_dt.strftime('%d %b %Y')
            info["days_behind"] = max(0, (pd.Timestamp.now().normalize() - max_dt.normalize()).days)
            latest_rows = tail_df[tail_df['Date_Clean'] == max_dt].tail(4)
            info["recent_games"] = [
                f"{r['AwayTeam']} {int(r['FT_AwayScore'])} @ {r['HomeTeam']} {int(r['FT_HomeScore'])}"
                for _, r in latest_rows.iterrows()
                if pd.notnull(r['FT_HomeScore']) and pd.notnull(r['FT_AwayScore'])
            ]
    except Exception:
        pass
    return info


def get_upcoming_status() -> dict:
    """Returns summary metadata about upcoming_games.csv (staleness, dates, match count, completed games)."""
    info = {
        "exists": UPCOMING_CSV.exists(),
        "status_str": "Not Found (Scrape required)",
        "is_stale": True,
        "default_choice": "1",
        "dates": []
    }
    if not info["exists"]:
        return info

    try:
        import pandas as pd
        mtime = datetime.datetime.fromtimestamp(UPCOMING_CSV.stat().st_mtime)
        time_str = mtime.strftime('%d %b %I:%M %p')
        df_u = pd.read_csv(UPCOMING_CSV, usecols=['Date', 'HomeTeam', 'AwayTeam'], low_memory=False)

        if len(df_u) == 0:
            info["status_str"] = f"Empty file (Last scraped: {time_str}) -> Scrape required"
            return info

        df_u['Date_Clean'] = pd.to_datetime(df_u['Date'], format='mixed', dayfirst=True, errors='coerce')
        max_dt = df_u['Date_Clean'].max()
        dates_list = df_u['Date_Clean'].dropna().dt.strftime('%d %b %Y').unique().tolist()
        info["dates"] = dates_list

        today_norm = pd.Timestamp.now().normalize()
        all_in_past = max_dt < today_norm if pd.notnull(max_dt) else False

        all_finished = False
        if HISTORICAL_CSV.exists():
            df_h = pd.read_csv(HISTORICAL_CSV, usecols=['Date', 'HomeTeam', 'AwayTeam'], low_memory=False)
            df_h['Date_Clean'] = pd.to_datetime(df_h['Date'], format='mixed', dayfirst=True, errors='coerce')
            h_keys = set(zip(
                df_h['HomeTeam'].astype(str).str.strip().str.lower(),
                df_h['AwayTeam'].astype(str).str.strip().str.lower(),
                df_h['Date_Clean'].dt.strftime('%Y-%m-%d')
            ))
            u_keys = set(zip(
                df_u['HomeTeam'].astype(str).str.strip().str.lower(),
                df_u['AwayTeam'].astype(str).str.strip().str.lower(),
                df_u['Date_Clean'].dt.strftime('%Y-%m-%d')
            ))
            if u_keys and u_keys.issubset(h_keys):
                all_finished = True

        if all_in_past or all_finished:
            info["is_stale"] = True
            info["default_choice"] = "1"
            info["status_str"] = f"⚠️  STALE (Scraped {time_str}; all {len(df_u)} games from {', '.join(dates_list)} are ALREADY COMPLETED!)"
        else:
            hours_old = (datetime.datetime.now() - mtime).total_seconds() / 3600.0
            if hours_old < 6:
                info["is_stale"] = False
                info["default_choice"] = "2"
                info["status_str"] = f"✅ FRESH (Scraped {time_str} - {len(df_u)} unplayed games across {', '.join(dates_list)})"
            else:
                info["is_stale"] = True
                info["default_choice"] = "1"
                info["status_str"] = f"⚠️  AGED ({int(hours_old)}h old; scraped {time_str} - Scrape Recommended)"
    except Exception:
        pass
    return info


def prompt_user_menu() -> dict:
    """Interactively prompts the user for run preferences."""
    now = datetime.datetime.now()
    today_str = now.strftime('%d %b %Y')
    tomorrow_str = (now + datetime.timedelta(days=1)).strftime('%d %b %Y')

    print("\n" + "=" * 80)
    print("🏀 NBA PREDICTION & BETTING COMMAND CENTER (V4 ENGINE)")
    print(f"   Current System Date/Time: {now.strftime('%A, %d %B %Y - %I:%M %p')}")
    print("=" * 80)

    # Question 0: Historical Database Status & Sync
    h_info = get_historical_status()
    if h_info["days_behind"] <= 0:
        fresh_badge = "✅ UP TO DATE (Includes today's finished games)"
        default_hist = "2"
    elif h_info["days_behind"] == 1:
        fresh_badge = "✅ UP TO DATE THROUGH YESTERDAY (Sync if games finished earlier today)"
        default_hist = "2"
    else:
        fresh_badge = f"⚠️  STALE ({h_info['days_behind']} days behind - Sync Recommended!)"
        default_hist = "1"

    print(f"\n[STEP 0: HISTORICAL DATABASE STATUS] (nba_historical.csv)")
    print(f"  * Total Verified Games : {h_info['count']:,} regular-season/playoff matches")
    print(f"  * Latest Finished Date : {h_info['max_date_str']} -> {fresh_badge}")
    if h_info["recent_games"]:
        print(f"  * Latest Recorded Games: {' | '.join(h_info['recent_games'])}")
    print("Do you want to scrape & sync newly finished games into nba_historical.csv?")
    print("  [1] Yes - Run update_nba_history.py now (~1-2 mins)")
    print(f"  [2] No  - Use current nba_historical.csv (Instant, Recommended when UP TO DATE)")

    choice_hist = input(f"Enter choice [1 or 2] (default={default_hist}): ").strip()
    if not choice_hist:
        choice_hist = default_hist
    should_sync_history = (choice_hist == "1")

    # Question 1: Scrape live odds?
    u_info = get_upcoming_status()
    default_scrape = u_info["default_choice"]

    print(f"\n[STEP 1: ODDS & FIXTURE DATA] (Current upcoming_games.csv: {u_info['status_str']})")
    print("Do you want to scrape fresh upcoming games & odds from OddsPortal?")
    print(f"  [1] Yes - Scrape live odds now (~60-90 seconds{', Recommended' if default_scrape == '1' else ''})")
    print(f"  [2] No  - Use existing upcoming_games.csv (Instant{', Recommended if already scraped' if default_scrape == '2' else ' - Warning: may contain old games'})")
    
    choice_scrape = input(f"Enter choice [1 or 2] (default={default_scrape}): ").strip()
    if not choice_scrape:
        choice_scrape = default_scrape
    should_scrape = (choice_scrape == "1")

    # Question 2: Which games to predict? (Default is 2: Tomorrow / Next Slate)
    print("\n[STEP 2: PREDICTION SLATE SELECTION]")
    print("Which games do you want to run predictions for?")
    print(f"  [1] Today's Games ({today_str})")
    print(f"  [2] Tomorrow's Games ({tomorrow_str}) / Next Available Slate (Recommended)")
    print("  [3] All Upcoming Games in Slate")
    print("  [4] Custom Date (Enter any date or team keyword)")

    choice_date = input("Enter choice [1-4] (default=2): ").strip()
    if not choice_date:
        choice_date = "2"

    if choice_date == "1":
        date_arg = "today"
    elif choice_date == "2":
        date_arg = "tomorrow"
    elif choice_date == "3":
        date_arg = "all"
    elif choice_date == "4":
        custom = input("Enter target date (e.g., '24 Oct', '2026-10-24'): ").strip()
        date_arg = custom if custom else "tomorrow"
    else:
        date_arg = "tomorrow"

    return {
        "sync_history": should_sync_history,
        "scrape": should_scrape,
        "date": date_arg
    }


def run_scraper(date_filter: str = None, concurrency: int = 10) -> bool:
    """Executes the Playwright scraper to refresh upcoming games and odds."""
    print("\n" + "=" * 80)
    print(f"📡 SCRAPING LIVE ODDS FROM ODDSPORTAL (Concurrency: {concurrency})...")
    print("=" * 80)
    cmd = [sys.executable, str(SCRAPER_SCRIPT), "--concurrency", str(concurrency)]
    if date_filter and date_filter not in ["all", "full"]:
        cmd.extend(["--date", date_filter])

    try:
        proc = subprocess.run(cmd, cwd=str(SCRIPT_DIR), check=True)
        return proc.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error during scraping: {e}")
        return False


def run_predictor(date_arg: str, stress_test: bool = True) -> bool:
    """Executes the master prediction pipeline."""
    print("\n" + "=" * 80)
    print(f"🧠 RUNNING MASTER PREDICTOR ENGINE FOR SLATE: [{date_arg.upper()}]...")
    print("=" * 80)
    cmd = [sys.executable, str(PREDICTOR_SCRIPT), "--date", date_arg]
    if stress_test:
        cmd.append("--stress")

    try:
        proc = subprocess.run(cmd, cwd=str(SCRIPT_DIR), check=True)
        return proc.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error during prediction execution: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="NBA Prediction Command Center")
    parser.add_argument("--date", type=str, default=None, help="Target date (e.g. '24 Oct', '2026-10-24')")
    parser.add_argument("--today", action="store_true", help="Predict today's games immediately")
    parser.add_argument("--tomorrow", action="store_true", help="Predict tomorrow's games immediately")
    parser.add_argument("--all", action="store_true", help="Predict all upcoming games immediately")
    parser.add_argument("--scrape", action="store_true", help="Force live scrape before predicting")
    parser.add_argument("--no-scrape", action="store_true", help="Skip live scrape")
    parser.add_argument("--sync-history", action="store_true", help="Force historical sync (update_nba_history.py) before predicting")
    parser.add_argument("--concurrency", "-c", type=int, default=10, help="Scraper concurrency (default: 10)")
    parser.add_argument("--no-stress", action="store_true", help="Disable line sensitivity stress test")
    args = parser.parse_args()

    # Determine execution mode (interactive vs command-line flags)
    has_cli_flags = any([args.date, args.today, args.tomorrow, args.all, args.scrape, args.no_scrape, args.sync_history])

    if has_cli_flags:
        if args.today:
            target_date = "today"
        elif args.tomorrow:
            target_date = "tomorrow"
        elif args.all:
            target_date = "all"
        elif args.date:
            target_date = args.date
        else:
            target_date = "today"

        should_scrape = args.scrape and not args.no_scrape
        should_sync_history = args.sync_history
    else:
        # Interactive Prompt Menu
        user_pref = prompt_user_menu()
        should_sync_history = user_pref["sync_history"]
        should_scrape = user_pref["scrape"]
        target_date = user_pref["date"]

    # Step 0: Optional Historical Sync
    if should_sync_history:
        print("\n" + "=" * 80)
        print("🔄 SYNCING FINISHED GAMES INTO nba_historical.csv (update_nba_history.py)...")
        print("=" * 80)
        subprocess.run([sys.executable, str(HISTORY_UPDATER_SCRIPT)], cwd=str(SCRIPT_DIR), check=False)

    # Step 1: Optional Scraping
    if should_scrape:
        success = run_scraper(date_filter=target_date if target_date not in ["all", "full"] else None, concurrency=args.concurrency)
        if not success:
            print("Scraping encountered an issue. Falling back to existing upcoming_games.csv...")

    # Step 2: Prediction & Checklist Generation
    run_predictor(date_arg=target_date, stress_test=not args.no_stress)

    # Step 3: Final confirmation
    if ACTIONABLE_CSV.exists():
        print("=" * 80)
        print("✅ SUCCESS! Your Actionable Betting Checklist is updated and ready at:")
        print(f"   {ACTIONABLE_CSV}")
        print("   Open this CSV anytime in Excel or Google Sheets for your exact bet placements.")
        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
