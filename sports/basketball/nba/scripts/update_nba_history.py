"""
NBA HISTORICAL RESULTS UPDATER
==============================
Scrapes newly finished NBA matches from OddsPortal and automatically appends them 
to the master historical training dataset (data/nba_historical.csv).

Features:
- Incremental / Resume logic: Checks which matches already exist in nba_historical.csv.
- Only scrapes newly finished games (final scores, quarter progression, closing odds).
- Performs automatic deduplication and validation.
- Displays a clear summary of newly added matches.

Usage:
  python sports/basketball/nba/scripts/update_nba_history.py
  python sports/basketball/nba/scripts/update_nba_history.py --max-workers 10
"""

import sys
import os
import argparse
import subprocess
from pathlib import Path
import polars as pl

# Configure Windows terminal encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[3]
DATA_DIR = SCRIPT_DIR.parent / "data"
HISTORICAL_SCRAPER = SCRIPT_DIR / "basketball_historical.py"
HISTORICAL_CSV = DATA_DIR / "nba_historical.csv"
RESULTS_URL = "https://www.oddsportal.com/basketball/usa/nba/results/"


def update_history(max_workers: int = 10, headed: bool = False):
    print("=" * 80)
    print("🔄 NBA HISTORICAL DATABASE INCREMENTAL UPDATER")
    print("=" * 80)

    initial_count = 0
    existing_urls = set()
    latest_date_str = "None"

    if HISTORICAL_CSV.exists():
        try:
            df_init = pl.read_csv(HISTORICAL_CSV)
            initial_count = df_init.height
            if "URL" in df_init.columns:
                existing_urls = set(df_init["URL"].drop_nulls().to_list())
            if "Date" in df_init.columns and df_init.height > 0:
                latest_date_str = str(df_init["Date"][-1])
            print(f"📊 Current Historical Records : {initial_count:,} matches")
            print(f"📅 Latest Match in Database   : {latest_date_str}")
        except Exception as e:
            print(f"Notice reading existing CSV: {e}")

    print(f"\n📡 Scanning OddsPortal Results page for newly finished games...")
    print(f"   Target URL   : {RESULTS_URL}")
    print(f"   Concurrency  : {max_workers} workers | Headless: {not headed}")
    print(f"   Destination  : {HISTORICAL_CSV}\n")

    cmd = [
        sys.executable,
        str(HISTORICAL_SCRAPER),
        RESULTS_URL,
        "--single-season",
        "--output",
        str(HISTORICAL_CSV),
        "--max-workers",
        str(max_workers)
    ]
    if headed:
        cmd.append("--headed")

    try:
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
        if proc.returncode == 0 and HISTORICAL_CSV.exists():
            df_after = pl.read_csv(HISTORICAL_CSV)

            # Deduplicate by URL or Match Key to ensure 100% data hygiene
            orig_len = df_after.height
            if "URL" in df_after.columns:
                df_clean = df_after.unique(subset=["URL"], keep="last")
            else:
                df_clean = df_after.unique(subset=["Date", "HomeTeam", "AwayTeam"], keep="last")

            if df_clean.height < orig_len:
                dupes_removed = orig_len - df_clean.height
                print(f"🧹 Cleaned {dupes_removed} duplicate match entries.")
                df_clean.write_csv(HISTORICAL_CSV)
                df_after = df_clean

            new_count = df_after.height
            diff = new_count - initial_count

            print("\n" + "=" * 80)
            if diff > 0:
                print(f"✅ SUCCESS! Added {diff} newly finished matches to historical dataset.")
                print(f"📊 Total Historical Records Now: {new_count:,} matches.")
                
                # Display the newly added matches
                if "URL" in df_after.columns and existing_urls:
                    new_matches = df_after.filter(~pl.col("URL").is_in(list(existing_urls)))
                else:
                    new_matches = df_after.tail(diff)

                print("\n📋 NEWLY SYNCED MATCHES:")
                for idx, row in enumerate(new_matches.to_dicts(), 1):
                    away = row.get("AwayTeam", "Away")
                    home = row.get("HomeTeam", "Home")
                    a_sc = row.get("FT_AwayScore", "?")
                    h_sc = row.get("FT_HomeScore", "?")
                    date = row.get("Date", "")
                    a_sc_str = f"{int(a_sc)}" if isinstance(a_sc, (int, float)) and a_sc == a_sc else "?"
                    h_sc_str = f"{int(h_sc)}" if isinstance(h_sc, (int, float)) and h_sc == h_sc else "?"
                    print(f"  {idx:>2}. {date} | {away} {a_sc_str} @ {home} {h_sc_str}")
            else:
                print("✅ UP TO DATE! No new finished matches found on OddsPortal.")
                print(f"📊 Historical database remains at {initial_count:,} matches.")

            # Print latest date in database
            if "Date" in df_after.columns and df_after.height > 0:
                print(f"📅 Database is current through: {df_after['Date'][-1]}")
            print("=" * 80 + "\n")

            # Auto-settle any pending bets in the audit ledger against newly completed games
            try:
                from settle_bets import settle_audit_ledger
                settle_audit_ledger()
            except Exception as e:
                print(f"Notice running settle_bets: {e}")

    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error updating historical results: {e}")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NBA Historical Results Incremental Updater")
    parser.add_argument("--max-workers", type=int, default=10, help="Concurrent browser workers (default: 10)")
    parser.add_argument("--headed", action="store_true", help="Run browser in visible mode")
    args = parser.parse_args()

    update_history(max_workers=args.max_workers, headed=args.headed)

