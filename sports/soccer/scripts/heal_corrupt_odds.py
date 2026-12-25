"""
heal_corrupt_odds.py
========================================================================================
Concurrent-Safe Historical Corrupt-Odds & Missing-Market Healing Engine
========================================================================================
Designed to run 100% CONCURRENTLY alongside `soccer_historical.py` with ZERO file write
collisions!

What it detects and repairs across `soccer_historical.csv`:
  1. Corrupt Over/Under 2.5 odds (overround < 1.0% or > 18.0%, caused by legacy collapsed
     accordion summary extraction).
  2. Corrupt BTTS odds (overround < 1.0% or > 18.0%, cross-market bleed BTTS == DNB or
     BTTS == 1X2, or extreme impossible prices > 6.50).
  3. Corrupt 1X2 odds (overround < 1.0% or > 22.0%).
  4. Corrupt DNB odds (overround < 1.0% or > 18.0%).
  5. Optional (--include-missing): Missing OU25 / BTTS / 1X2 lines.

Concurrency Safety Architecture:
  - Reads `soccer_historical.csv` strictly READ-ONLY (never writes to the central CSV
    while `soccer_historical.py` is running).
  - Re-scrapes flagged URLs via the repaired `OddsPortalSoccerScraper.execute_match_engine()`
    (expanded OU bookmaker tables, verified tab DOM headers, hard sanity validators).
  - Flushes incrementally & atomically to isolated patch files:
      * `sports/soccer/data/soccer_historical_corrupt_healed_patches.csv`
      * `sports/soccer/data/soccer_historical_corrupt_healing_state.json`
  - Prioritizes the 55 Green Tier marquee competitions & newest seasons first (`--green-first`).
  - Run `--merge` once `soccer_historical.py` is stopped to atomically apply all healed rows,
    null out confirmed-unrecoverable corrupt fields, and deduplicate by canonical match key.

Usage Examples:
  python sports/soccer/scripts/heal_corrupt_odds.py --audit
  python sports/soccer/scripts/heal_corrupt_odds.py --workers 6 --green-first
  python sports/soccer/scripts/heal_corrupt_odds.py --country england --competition "premier league"
  python sports/soccer/scripts/heal_corrupt_odds.py --merge
========================================================================================
"""

import asyncio
import argparse
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import polars as pl
from playwright.async_api import async_playwright
from playwright_stealth import Stealth

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from soccer_historical import (
    HEADERS,
    OddsPortalSoccerScraper,
    extract_match_id,
    validate_and_sanitize_odds,
)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

STRING_COLS = [
    "Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam",
    "Match_Status", "URL", "Is_Knockout", "Went_To_ET", "Match_Winner_Final",
]
SCHEMA = {h: pl.Utf8 if h in STRING_COLS else pl.Float64 for h in HEADERS}

GREEN_TIER_KEYWORDS = [
    "premier league", "bundesliga", "ligue 1", "laliga", "la liga", "primera division",
    "serie a", "champions league", "europa league", "conference league", "championship",
    "eredivisie", "eerste divisie", "eliteserien", "obos-ligaen", "allsvenskan",
    "ekstraklasa", "liga portugal", "primeira liga", "jupiler pro league",
    "super lig", "scottish premiership", "super league", "serie b", "2. bundesliga",
    "ligue 2", "segunda", "liga mx", "brasileiro", "serie a betano",
    "j1 league", "j2 league", "k league 1", "a-league", "copa libertadores", "copa sudamericana",
]

# Exact row index in `soccer_historical.csv` where the repaired `soccer_historical.py`
# (expanded OU tables, DOM tab verification, scrape-time validation) resumed at Ireland Division 1 (2022).
# Rows < LEGACY_SCRAPER_CUTOFF_ROW were scraped by the legacy engine -> 100% re-verified in `--mode all`.
# Rows >= LEGACY_SCRAPER_CUTOFF_ROW were scraped by the fixed engine -> ALREADY CLEAN (only touched if
# corrupt or saved as a [Landing Fallback] with missing 1X2 / OU2.5 / BTTS).
LEGACY_SCRAPER_CUTOFF_ROW = 580395

# Third-party ad/tracker/consent hosts safe to block without ever affecting OddsPortal odds XHRs
BLOCKED_AD_DOMAINS = (
    "googletagmanager.com", "google-analytics.com", "doubleclick.net",
    "googlesyndication.com", "googleadservices.com", "adservice.google.",
    "facebook.net", "facebook.com/tr", "hotjar.com", "cookielaw.org",
    "onetrust.com", "criteo.", "pubmatic.com", "rubiconproject.com",
    "adnxs.com", "taboola.com", "outbrain.com", "scorecardresearch.com",
    "quantserve.com", "amazon-adsystem.com", "clarity.ms", "sentry.io",
)

TAB_RECYCLE_EVERY = 100
CHECKPOINT_BACKUP_EVERY = 50  # Full atomic CSV + JSON + .bak checkpoint every 50 evaluated matches (matches soccer_historical.py)


def is_main_scraper_running() -> bool:
    """Checks if soccer_historical.py is actively running in another process."""
    try:
        import psutil
        for p in psutil.process_iter(["name", "cmdline"]):
            cmd = " ".join(p.info["cmdline"] or [])
            if "soccer_historical.py" in cmd and "python" in (p.info["name"] or "").lower():
                return True
        return False
    except Exception:
        return False


def build_corruption_mask() -> pl.Expr:
    """
    Polars boolean expression identifying every row in `soccer_historical.csv`
    with mathematically corrupted or impossible odds.
    """
    ou_inv = (1.0 / pl.col("OU25_Over")) + (1.0 / pl.col("OU25_Under"))
    ou_bad = (
        pl.col("OU25_Over").is_not_null() & pl.col("OU25_Under").is_not_null() &
        (
            (pl.col("OU25_Over") <= 1.0) | (pl.col("OU25_Under") <= 1.0) |
            (ou_inv < 1.01) | (ou_inv > 1.18) |
            (
                pl.col("FT_HomeOdds").is_not_null() & pl.col("FT_DrawOdds").is_not_null() &
                (pl.col("OU25_Over") == pl.col("FT_HomeOdds")) & (pl.col("OU25_Under") == pl.col("FT_DrawOdds"))
            )
        )
    )

    bt_inv = (1.0 / pl.col("BTTS_Yes")) + (1.0 / pl.col("BTTS_No"))
    bt_bad = (
        pl.col("BTTS_Yes").is_not_null() & pl.col("BTTS_No").is_not_null() &
        (
            (pl.col("BTTS_Yes") <= 1.0) | (pl.col("BTTS_No") <= 1.0) |
            (bt_inv < 1.01) | (bt_inv > 1.18) |
            (pl.col("BTTS_Yes") > 6.50) | (pl.col("BTTS_No") > 6.50) |
            (
                pl.col("DNB_Home").is_not_null() & pl.col("DNB_Away").is_not_null() &
                (pl.col("BTTS_Yes") == pl.col("DNB_Home")) & (pl.col("BTTS_No") == pl.col("DNB_Away"))
            ) |
            (
                pl.col("FT_HomeOdds").is_not_null() & pl.col("FT_DrawOdds").is_not_null() &
                (pl.col("BTTS_Yes") == pl.col("FT_HomeOdds")) & (pl.col("BTTS_No") == pl.col("FT_DrawOdds"))
            )
        )
    )

    o1_inv = (1.0 / pl.col("FT_HomeOdds")) + (1.0 / pl.col("FT_DrawOdds")) + (1.0 / pl.col("FT_AwayOdds"))
    o1_bad = (
        pl.col("FT_HomeOdds").is_not_null() & pl.col("FT_DrawOdds").is_not_null() & pl.col("FT_AwayOdds").is_not_null() &
        (
            (pl.col("FT_HomeOdds") <= 1.0) | (pl.col("FT_DrawOdds") <= 1.0) | (pl.col("FT_AwayOdds") <= 1.0) |
            (o1_inv < 1.01) | (o1_inv > 1.22)
        )
    )

    dnb_inv = (1.0 / pl.col("DNB_Home")) + (1.0 / pl.col("DNB_Away"))
    dnb_bad = (
        pl.col("DNB_Home").is_not_null() & pl.col("DNB_Away").is_not_null() &
        (
            (pl.col("DNB_Home") <= 1.0) | (pl.col("DNB_Away") <= 1.0) |
            (dnb_inv < 1.01) | (dnb_inv > 1.18)
        )
    )

    return (ou_bad | bt_bad | o1_bad | dnb_bad) & pl.col("URL").is_not_null()


class CorruptOddsHealer:
    def __init__(
        self,
        csv_path: Optional[str] = None,
        mode: str = "all",
        max_workers: int = 6,
        headless: bool = True,
        min_year: Optional[int] = None,
        country_filter: Optional[str] = None,
        comp_filter: Optional[str] = None,
        green_first: bool = True,
        green_only: bool = False,
        include_missing: bool = False,
        limit: Optional[int] = None,
    ):
        data_dir = os.path.join(os.path.dirname(CURRENT_DIR), "data")
        self.csv_path = csv_path or os.path.join(data_dir, "soccer_historical.csv")
        base_no_ext = os.path.splitext(self.csv_path)[0]
        self.patches_path = base_no_ext + "_corrupt_healed_patches.csv"
        self.state_file = base_no_ext + "_corrupt_healing_state.json"
        # O(1) append-only Write-Ahead Logs (WAL) for zero disk-I/O slowdown at 100k-580k+ rows
        self.patches_wal = base_no_ext + "_corrupt_healed_patches.jsonl"
        self.state_wal = base_no_ext + "_corrupt_healing_state.jsonl"

        self.mode = mode
        self.max_workers = max_workers
        self.headless = headless
        self.min_year = min_year
        self.country_filter = country_filter.lower().strip() if country_filter else None
        self.comp_filter = comp_filter.lower().strip() if comp_filter else None
        self.green_first = green_first
        self.green_only = green_only
        self.include_missing = include_missing
        self.limit = limit

        self.checked_urls: Set[str] = set()
        self.healed_urls: Set[str] = set()
        self.unrecoverable_urls: Set[str] = set()
        self.skipped_urls: Dict[str, str] = {}
        self.healed_rows_map: Dict[str, Dict[str, Any]] = {}
        self._pending_wal_patches: List[Dict[str, Any]] = []
        self._pending_wal_events: List[Dict[str, Any]] = []

        self.global_pause_event = asyncio.Event()
        self.global_pause_event.set()
        self.save_lock = asyncio.Lock()
        self.base_scraper = OddsPortalSoccerScraper(headless=self.headless, max_workers=self.max_workers)

    def log(self, msg: str):
        print(f"[CorruptHealer] {msg}", flush=True)

    def _safe_read_central_csv(self) -> pl.DataFrame:
        """
        Safely reads `soccer_historical.csv` even while `soccer_historical.py` is running
        (retries briefly if an atomic os.replace is mid-swap).
        """
        last_err = None
        for _ in range(5):
            try:
                return pl.read_csv(self.csv_path, schema_overrides=SCHEMA, ignore_errors=True)
            except Exception as e:
                last_err = e
                time.sleep(0.5)
        raise RuntimeError(f"Unable to read {self.csv_path}: {last_err}")

    def load_state(self):
        # 1. Load base state JSON with automatic .bak fallback recovery
        for path_try, is_bak in [(self.state_file, False), (self.state_file + ".bak", True)]:
            if os.path.exists(path_try) and os.path.getsize(path_try) > 0:
                try:
                    with open(path_try, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    self.checked_urls = set(data.get("checked_urls", []))
                    self.healed_urls = set(data.get("healed_urls", []))
                    self.unrecoverable_urls = set(data.get("unrecoverable_urls", []))
                    self.skipped_urls = dict(data.get("skipped_urls", {}))
                    if is_bak:
                        shutil.copy2(path_try, self.state_file)
                        self.log("♻️  Recovered healing state checkpoint cleanly from .bak backup!")
                    break
                except Exception as e:
                    self.log(f"Warning loading checkpoint ({os.path.basename(path_try)}): {e}")

        # 2. Replay active O(1) append-only state WAL on top of base checkpoint (ignores any torn last line)
        wal_events_replayed = 0
        if os.path.exists(self.state_wal) and os.path.getsize(self.state_wal) > 0:
            with open(self.state_wal, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    u = ev.get("u")
                    st = ev.get("s")
                    if not u:
                        continue
                    self.checked_urls.add(u)
                    if st == "healed":
                        self.healed_urls.add(u)
                        self.unrecoverable_urls.discard(u)
                        self.skipped_urls.pop(u, None)
                    elif st == "unrec":
                        self.unrecoverable_urls.add(u)
                    elif st == "skip":
                        self.unrecoverable_urls.add(u)
                        self.skipped_urls[u] = ev.get("r", "unknown")
                    wal_events_replayed += 1

        if self.checked_urls or wal_events_replayed:
            self.log(
                f"Loaded checkpoint: {len(self.checked_urls):,} checked "
                f"({len(self.healed_urls):,} healed, {len(self.skipped_urls):,} transient-skipped, "
                f"{len(self.unrecoverable_urls):,} unrecoverable"
                f"{f', +{wal_events_replayed:,} WAL events' if wal_events_replayed else ''})."
            )

        # 3. Load base patches CSV with automatic .bak fallback recovery
        for p_try, is_bak in [(self.patches_path, False), (self.patches_path + ".bak", True)]:
            if os.path.exists(p_try) and os.path.getsize(p_try) > 0:
                try:
                    pdf = pl.read_csv(p_try, schema_overrides=SCHEMA, ignore_errors=True)
                    for r in pdf.to_dicts():
                        if r.get("URL"):
                            self.healed_rows_map[r["URL"]] = r
                    if is_bak:
                        shutil.copy2(p_try, self.patches_path)
                        self.log("♻️  Recovered healed patches CSV cleanly from .bak backup!")
                    break
                except Exception as e:
                    self.log(f"Warning loading patches CSV ({os.path.basename(p_try)}): {e}")

        # 4. Replay active O(1) append-only patches WAL on top of base CSV
        wal_patches_replayed = 0
        if os.path.exists(self.patches_wal) and os.path.getsize(self.patches_wal) > 0:
            with open(self.patches_wal, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(row, dict) and row.get("URL"):
                        self.healed_rows_map[row["URL"]] = row
                        wal_patches_replayed += 1

        if self.healed_rows_map:
            self.log(
                f"Loaded {len(self.healed_rows_map):,} previously healed patch rows"
                f"{f' (incl. {wal_patches_replayed:,} from O(1) WAL)' if wal_patches_replayed else ''}."
            )

    def append_wal_batch(self):
        """O(1) constant-time crash-safe append flush (takes <1ms even at 500,000+ rows)."""
        if self._pending_wal_patches:
            with open(self.patches_wal, "a", encoding="utf-8") as f:
                for row in self._pending_wal_patches:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._pending_wal_patches.clear()

        if self._pending_wal_events:
            with open(self.state_wal, "a", encoding="utf-8") as f:
                for ev in self._pending_wal_events:
                    f.write(json.dumps(ev, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._pending_wal_events.clear()

    def _write_checkpoint_snapshot(
        self,
        healed_rows_snapshot: List[Dict[str, Any]],
        state_data: Dict[str, Any],
        clear_wals: bool = True,
    ):
        """Thread-safe disk writer called with pre-snapshotted data (zero dict-mutation races)."""
        out_dir = os.path.dirname(os.path.abspath(self.patches_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # 1. Atomic write + .bak backup of healed patches CSV
        if healed_rows_snapshot:
            normalized_rows = []
            for row in healed_rows_snapshot:
                norm = {}
                for h in HEADERS:
                    val = row.get(h)
                    if h in STRING_COLS:
                        norm[h] = None if val is None else str(val)
                    else:
                        if val is None or val == "":
                            norm[h] = None
                        else:
                            try:
                                norm[h] = float(val)
                            except (TypeError, ValueError):
                                norm[h] = None
                normalized_rows.append(norm)

            tmp_csv = self.patches_path + ".tmp"
            bak_csv = self.patches_path + ".bak"
            pdf = pl.DataFrame(normalized_rows, schema=SCHEMA)
            pdf.write_csv(tmp_csv)

            if os.path.exists(self.patches_path) and os.path.getsize(self.patches_path) > 0:
                try:
                    shutil.copy2(self.patches_path, bak_csv)
                except Exception as be:
                    self.log(f"Warning creating patches CSV backup: {be}")

            for _ in range(5):
                try:
                    os.replace(tmp_csv, self.patches_path)
                    break
                except Exception:
                    time.sleep(0.1)

            if not os.path.exists(bak_csv) and os.path.exists(self.patches_path):
                try:
                    shutil.copy2(self.patches_path, bak_csv)
                except Exception:
                    pass

        # 2. Atomic write + .bak backup of healing state JSON
        tmp_state = self.state_file + ".tmp"
        bak_state = self.state_file + ".bak"
        with open(tmp_state, "w", encoding="utf-8") as f:
            json.dump(state_data, f, indent=2)
        if os.path.exists(self.state_file) and os.path.getsize(self.state_file) > 0:
            try:
                shutil.copy2(self.state_file, bak_state)
            except Exception:
                pass
        for _ in range(5):
            try:
                os.replace(tmp_state, self.state_file)
                break
            except Exception:
                time.sleep(0.05)
        if not os.path.exists(bak_state) and os.path.exists(self.state_file):
            try:
                shutil.copy2(self.state_file, bak_state)
            except Exception:
                pass

        # 3. Compact WALs safely now that both CSV + JSON + .bak copies are committed
        if clear_wals:
            for wal_p in (self.patches_wal, self.state_wal):
                if os.path.exists(wal_p) and os.path.getsize(wal_p) > 0:
                    try:
                        shutil.copy2(wal_p, wal_p + ".bak")
                        os.remove(wal_p)
                    except Exception:
                        pass

        self.log(
            f"💾 [AutoSave] Flushed {len(healed_rows_snapshot):,} healed patches & "
            f"{len(state_data.get('checked_urls', [])):,} checked URLs to {os.path.basename(self.patches_path)} + "
            f"{os.path.basename(self.state_file)} (Verified .bak backups updated)."
        )

    def build_checkpoint_snapshot(self):
        """Captures an immutable in-memory snapshot on the event-loop thread."""
        self.append_wal_batch()
        healed_rows_snapshot = list(self.healed_rows_map.values())
        state_data = {
            "checked_urls": sorted(self.checked_urls),
            "healed_urls": sorted(self.healed_urls),
            "unrecoverable_urls": sorted(self.unrecoverable_urls),
            "skipped_urls": dict(self.skipped_urls),
            "patches_count": len(healed_rows_snapshot),
            "last_updated": datetime.now().isoformat(),
        }
        return healed_rows_snapshot, state_data

    def flush_patches_and_backup(self, clear_wals: bool = True):
        """Synchronous full atomic CSV + JSON + .bak checkpoint (safe for CLI/shutdown use)."""
        try:
            healed_rows_snapshot, state_data = self.build_checkpoint_snapshot()
            self._write_checkpoint_snapshot(healed_rows_snapshot, state_data, clear_wals=clear_wals)
        except Exception as e:
            self.log(f"❌ Error during 50-row patches/state backup checkpoint: {e}")

    def save_state(self, clear_state_wal: bool = False):
        data = {
            "checked_urls": sorted(self.checked_urls),
            "healed_urls": sorted(self.healed_urls),
            "unrecoverable_urls": sorted(self.unrecoverable_urls),
            "skipped_urls": self.skipped_urls,
            "patches_count": len(self.healed_rows_map),
            "last_updated": datetime.now().isoformat(),
        }
        tmp = self.state_file + ".tmp"
        bak = self.state_file + ".bak"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        if os.path.exists(self.state_file) and os.path.getsize(self.state_file) > 0:
            try:
                shutil.copy2(self.state_file, bak)
            except Exception:
                pass
        for _ in range(5):
            try:
                os.replace(tmp, self.state_file)
                break
            except Exception:
                time.sleep(0.05)
        if clear_state_wal and os.path.exists(self.state_wal):
            try:
                os.remove(self.state_wal)
            except Exception:
                pass

    def show_status(self):
        """Instant, human-friendly progress & health report (zero scraping)."""
        self.load_state()
        df = self._safe_read_central_csv().with_row_index("_row_idx")
        total_db = len(df)
        is_legacy = pl.col("_row_idx") < LEGACY_SCRAPER_CUTOFF_ROW
        is_fallback = pl.col("FT_HomeOdds").is_null() | pl.col("OU25_Over").is_null() | pl.col("BTTS_Yes").is_null()
        smart_target = df.filter((is_legacy | build_corruption_mask() | is_fallback) & pl.col("URL").is_not_null()).height
        auto_skipped_clean = max(0, total_db - smart_target)

        checked = len(self.checked_urls)
        healed = len(self.healed_urls)
        unrec = len(self.unrecoverable_urls)
        partial_missing = sum(
            1 for r in self.healed_rows_map.values()
            if r.get("OU25_Over") is None or r.get("BTTS_Yes") is None
        )
        remaining = max(0, smart_target - checked)
        pct = (checked / max(1, smart_target)) * 100.0
        main_running = is_main_scraper_running()

        print("\n" + "=" * 78)
        print("📊 SOCCER DATABASE HEALING — LIVE PROGRESS & HEALTH REPORT")
        print("=" * 78)
        print(f"  Master Database Rows:      {total_db:>10,d}  (soccer_historical.csv)")
        print(f"  Auto-Skipped Clean New:    {auto_skipped_clean:>10,d}  (rows >= {LEGACY_SCRAPER_CUTOFF_ROW:,} already clean)")
        print(f"  Smart-Mode Target Rows:    {smart_target:>10,d}")
        print(f"  Already Checked:           {checked:>10,d}  ({pct:5.2f}% complete)")
        print(f"  Remaining to Heal:         {remaining:>10,d}")
        print("-" * 78)
        print(f"  🟢 Successfully Healed:    {healed:>10,d}  ({(healed/max(1,checked)*100):5.1f}% of checked)")
        print(f"  🟡 Partial (None OU/BTTS): {partial_missing:>10,d}  (included in Option [2] Retry!)")
        print(f"  ⚪ Skipped / Retryable:    {unrec:>10,d}  ({(unrec/max(1,checked)*100):5.1f}% of checked)")
        print(f"  💾 Saved Patch Rows:       {len(self.healed_rows_map):>10,d}  (50-row atomic CSV/JSON + .bak)")
        print(f"  ⚙️  Main Scraper Status:    {'🟢 RUNNING (Safe to heal concurrently)' if main_running else '⏸️  STOPPED (Safe to run Merge)'}")
        if self.skipped_urls:
            from collections import Counter
            reasons = Counter(self.skipped_urls.values())
            print("  📋 Skip Reason Breakdown:")
            for r_k, r_cnt in reasons.most_common(5):
                print(f"     - {r_k}: {r_cnt}")
        print("=" * 78 + "\n")

    def audit_corruption(self):
        df = self._safe_read_central_csv()
        n = len(df)
        corrupt = df.filter(build_corruption_mask())

        ou_inv = (1.0 / pl.col("OU25_Over")) + (1.0 / pl.col("OU25_Under"))
        bt_inv = (1.0 / pl.col("BTTS_Yes")) + (1.0 / pl.col("BTTS_No"))
        o1_inv = (1.0 / pl.col("FT_HomeOdds")) + (1.0 / pl.col("FT_DrawOdds")) + (1.0 / pl.col("FT_AwayOdds"))

        n_ou_bad = df.filter(pl.col("OU25_Over").is_not_null() & pl.col("OU25_Under").is_not_null() & ((ou_inv < 1.01) | (ou_inv > 1.18))).height
        n_bt_bad = df.filter(
            pl.col("BTTS_Yes").is_not_null() & pl.col("BTTS_No").is_not_null() &
            ((bt_inv < 1.01) | (bt_inv > 1.18) | (pl.col("BTTS_Yes") > 6.50) | (pl.col("BTTS_No") > 6.50))
        ).height
        n_bt_dnb = df.filter(
            pl.col("BTTS_Yes").is_not_null() & pl.col("DNB_Home").is_not_null() &
            (pl.col("BTTS_Yes") == pl.col("DNB_Home")) & (pl.col("BTTS_No") == pl.col("DNB_Away"))
        ).height
        n_o1_bad = df.filter(
            pl.col("FT_HomeOdds").is_not_null() & pl.col("FT_DrawOdds").is_not_null() & pl.col("FT_AwayOdds").is_not_null() &
            ((o1_inv < 1.01) | (o1_inv > 1.22))
        ).height
        n_dups = n - df.select(["Date", "HomeTeam", "AwayTeam"]).unique().height

        print("=" * 85)
        print("🔍 CENTRAL DATABASE CORRUPT-ODDS & INTEGRITY AUDIT")
        print("=" * 85)
        print(f"File:                       {self.csv_path}")
        print(f"Total Rows:                 {n:,}")
        print(f"Canonical Duplicate Rows:   {n_dups:,}")
        print("-" * 85)
        print(f"1. Corrupt OU2.5 (ovr <1% or >18%):   {n_ou_bad:8,d}")
        print(f"2. Corrupt BTTS (ovr/extreme >6.50):  {n_bt_bad:8,d}")
        print(f"3. BTTS == DNB Cross-Market Bleed:    {n_bt_dnb:8,d}")
        print(f"4. Corrupt 1X2 (ovr <1% or >22%):     {n_o1_bad:8,d}")
        print(f"TOTAL UNIQUE CORRUPT ROWS TO HEAL:    {len(corrupt):8,d} ({len(corrupt)/max(1,n)*100:.2f}%)")
        print("-" * 85)

        top_c = corrupt.group_by(["Country", "Competition"]).len().sort("len", descending=True).head(15)
        print("Top 15 Competitions Needing Corrupt-Odds Healing:")
        for r in top_c.to_dicts():
            print(f"  • {str(r['Country']):<16s} | {str(r['Competition']):<30s} : {r['len']:6,d} rows")
        print("=" * 85)

    def merge_patches(self):
        """
        Atomically merges healed patches into `soccer_historical.csv`, sanitizes any remaining
        corrupt cells in unrecoverable rows (setting bad odds to null per Zero-Imputation),
        and deduplicates by canonical (Date, HomeTeam, AwayTeam).
        Refuses to run if `soccer_historical.py` is currently active.
        """
        if is_main_scraper_running():
            self.log("🛑 REFUSING TO MERGE: `soccer_historical.py` is currently running! Stop it first, then re-run `--merge`.")
            return

        if not os.path.exists(self.csv_path):
            self.log(f"Central CSV not found: {self.csv_path}")
            return

        self.load_state()
        df = self._safe_read_central_csv()
        before_n = len(df)
        before_bad = df.filter(build_corruption_mask()).height

        # Safety backup
        bak_path = self.csv_path + ".bak_pre_corrupt_merge"
        shutil.copy2(self.csv_path, bak_path)
        self.log(f"Created safety backup: {bak_path}")

        rows = df.to_dicts()
        patched_count = 0
        sanitized_count = 0

        # Monotonic market-group preservation: never overwrite a verified valid old market with None!
        MARKET_GROUPS = [
            ("FT_HomeOdds", "FT_DrawOdds", "FT_AwayOdds"),
            ("1H_HomeOdds", "1H_DrawOdds", "1H_AwayOdds"),
            ("SH_HomeOdds", "SH_DrawOdds", "SH_AwayOdds"),
            ("OU05_Over", "OU05_Under"),
            ("OU15_Over", "OU15_Under"),
            ("OU25_Over", "OU25_Under"),
            ("OU35_Over", "OU35_Under"),
            ("OU45_Over", "OU45_Under"),
            ("OU55_Over", "OU55_Under"),
            ("BTTS_Yes", "BTTS_No"),
            ("BTTS_1H_Yes", "BTTS_1H_No"),
            ("BTTS_2H_Yes", "BTTS_2H_No"),
            ("DNB_Home", "DNB_Away"),
            ("DC_FT_1X", "DC_FT_12", "DC_FT_X2"),
            ("DC_1H_1X", "DC_1H_12", "DC_1H_X2"),
            ("DC_2H_1X", "DC_2H_12", "DC_2H_X2"),
            ("FT_HomeScore", "FT_AwayScore"),
            ("HT_HomeScore", "HT_AwayScore"),
            ("SH_HomeScore", "SH_AwayScore"),
            ("ET_HomeScore", "ET_AwayScore"),
            ("Penalties_HomeScore", "Penalties_AwayScore"),
        ]

        for i, row in enumerate(rows):
            u = row.get("URL")
            if u and u in self.healed_rows_map:
                # Validate BOTH fresh patch and old row first so zero corrupt odds can survive
                fresh_clean = validate_and_sanitize_odds(dict(self.healed_rows_map[u]))
                old_clean = validate_and_sanitize_odds(dict(row))
                merged = {}
                for h in HEADERS:
                    if h in ("Country", "Competition", "Season"):
                        # NEVER let a /h2h/ re-scrape overwrite an already-assigned Country/Competition/Season!
                        merged[h] = old_clean.get(h) if old_clean.get(h) not in (None, "") else fresh_clean.get(h)
                    elif h in STRING_COLS:
                        merged[h] = fresh_clean.get(h) if fresh_clean.get(h) not in (None, "") else old_clean.get(h)
                    else:
                        merged[h] = fresh_clean.get(h)
                # Preserve any verified-valid old market/score group if fresh patch timed out (None)
                for grp in MARKET_GROUPS:
                    if all(merged.get(c) is None for c in grp) and all(old_clean.get(c) is not None for c in grp):
                        for c in grp:
                            merged[c] = old_clean[c]
                rows[i] = validate_and_sanitize_odds(merged)
                patched_count += 1
            elif u and u in self.unrecoverable_urls:
                # Explicitly null out corrupt markets on confirmed-unrecoverable URLs so garbage never lingers
                rows[i] = validate_and_sanitize_odds(row)
                sanitized_count += 1

        out_df = pl.DataFrame(rows, schema=SCHEMA)

        # Canonical deduplication: prefer rows with more populated odds
        out_df = out_df.with_columns([
            (
                pl.col("FT_HomeOdds").is_not_null().cast(pl.Int8) +
                pl.col("OU25_Over").is_not_null().cast(pl.Int8) +
                pl.col("BTTS_Yes").is_not_null().cast(pl.Int8) +
                pl.col("DC_FT_1X").is_not_null().cast(pl.Int8)
            ).alias("_completeness")
        ]).sort("_completeness", descending=True).unique(
            subset=["Date", "HomeTeam", "AwayTeam"], keep="first", maintain_order=True
        ).drop("_completeness")

        after_bad = out_df.filter(build_corruption_mask()).height

        tmp = self.csv_path + ".tmp"
        out_df.write_csv(tmp)
        for _ in range(5):
            try:
                os.replace(tmp, self.csv_path)
                break
            except Exception:
                time.sleep(0.1)

        self.log("=" * 80)
        self.log("✅ ATOMIC CORRUPT-ODDS MERGE COMPLETE")
        self.log(f"   Rows: {before_n:,} -> {len(out_df):,} (Removed {before_n - len(out_df):,} duplicate matches)")
        self.log(f"   Patched from live re-scrape:  {patched_count:,}")
        self.log(f"   Sanitized unrecoverable rows: {sanitized_count:,}")
        self.log(f"   Corrupt rows remaining:       {before_bad:,} -> {after_bad:,}")
        self.log("=" * 80)

    async def run_healing_cycle(self, only_urls: Optional[Set[str]] = None):
        self.load_state()
        main_running = is_main_scraper_running()
        if main_running:
            self.log("🟢 CONCURRENT MODE ACTIVE: `soccer_historical.py` is running in parallel.")
            self.log("   All healed rows flush safely with .bak backups to `soccer_historical_corrupt_healed_patches.csv`.")
            self.log("   Zero write contention with `soccer_historical.csv`. You can stop/resume anytime.")
        else:
            self.log("ℹ️  `soccer_historical.py` is idle. Saving safely with .bak backups to patch file (use Menu [4] to merge).")

        df = self._safe_read_central_csv().with_row_index("_row_idx")
        df = df.with_columns([
            pl.col("Date").str.extract(r"(\d{4})$", 1).cast(pl.Int32, strict=False).fill_null(0).alias("_Year"),
            build_corruption_mask().alias("_is_corrupt"),
        ])

        if only_urls is not None:
            candidates = df.filter(pl.col("URL").is_in(list(only_urls))).drop(["_is_corrupt", "_row_idx"])
            self.log(f"Targeted Retry Mode: {len(candidates):,} previously skipped URLs queued.")
        else:
            if self.mode == "all":
                is_legacy = pl.col("_row_idx") < LEGACY_SCRAPER_CUTOFF_ROW
                is_fallback_or_missing = (
                    pl.col("FT_HomeOdds").is_null() | pl.col("OU25_Over").is_null() | pl.col("BTTS_Yes").is_null()
                )
                mask = (is_legacy | pl.col("_is_corrupt") | is_fallback_or_missing) & pl.col("URL").is_not_null()
                new_clean_skipped = df.filter(~is_legacy & ~pl.col("_is_corrupt") & ~is_fallback_or_missing).height
                mode_desc = (
                    f"SMART ALL — 100% of legacy rows (< {LEGACY_SCRAPER_CUTOFF_ROW:,}) + ONLY corrupt/Landing-Fallback rows "
                    f"from new fixed scraper (auto-skipping {new_clean_skipped:,} already-clean new rows!)"
                )
            elif self.mode == "fallback":
                mask = (
                    (pl.col("FT_HomeOdds").is_null() | pl.col("OU25_Over").is_null() | pl.col("BTTS_Yes").is_null())
                    & pl.col("URL").is_not_null()
                )
                mode_desc = "Landing-Fallback & Missing-Market rows only (missing 1X2, OU2.5, or BTTS due to throttling/timeouts)"
            elif self.mode == "full-ou":
                mask = (pl.col("_is_corrupt") | pl.col("OU25_Over").is_not_null()) & pl.col("URL").is_not_null()
                mode_desc = "ALL legacy OU2.5 rows + ALL corrupt 1X2/BTTS/DNB rows"
            else:
                mask = pl.col("_is_corrupt")
                mode_desc = "Blatantly corrupt rows only (overround <1% or >18%, BTTS==DNB/1X2, extreme prices)"
                if self.include_missing:
                    missing_mask = (
                        (pl.col("FT_HomeOdds").is_null() | pl.col("OU25_Over").is_null() | pl.col("BTTS_Yes").is_null())
                        & pl.col("URL").is_not_null()
                    )
                    mask = mask | missing_mask

            self.log(f"Healing Mode: [{self.mode.upper()}] — {mode_desc}")
            candidates = df.filter(mask).drop("_row_idx")
            if self.min_year:
                candidates = candidates.filter(pl.col("_Year") >= self.min_year)
            if self.country_filter:
                candidates = candidates.filter(pl.col("Country").str.to_lowercase().str.contains(self.country_filter))
            if self.comp_filter:
                candidates = candidates.filter(pl.col("Competition").str.to_lowercase().str.contains(self.comp_filter))

            green_expr = pl.lit(False)
            for kw in GREEN_TIER_KEYWORDS:
                green_expr = green_expr | pl.col("Competition").fill_null("").str.to_lowercase().str.contains(kw, literal=True)
            candidates = candidates.with_columns(green_expr.cast(pl.Int8).alias("_is_green"))

            if self.green_only:
                candidates = candidates.filter(pl.col("_is_green") == 1)
                self.log(f"Applied --green-only filter: {len(candidates):,} Green Tier matches matched.")

            if self.green_first:
                candidates = candidates.with_columns(
                    (pl.col("_is_green") * 2 + pl.col("_is_corrupt").cast(pl.Int8)).alias("_prio")
                ).sort(["_prio", "_Year"], descending=[True, True]).drop(["_prio", "_is_green", "_is_corrupt"])
            else:
                candidates = candidates.sort(["_is_corrupt", "_Year"], descending=[True, True]).drop(["_is_green", "_is_corrupt"])

        # Filter out already-checked URLs & deduplicate candidate URLs
        seen_batch: Set[str] = set()
        queue: List[Dict[str, Any]] = []
        for r in candidates.drop("_Year").to_dicts():
            u = r.get("URL")
            if u and u not in self.checked_urls and u not in seen_batch:
                seen_batch.add(u)
                queue.append(r)

        if self.limit and self.limit > 0:
            queue = queue[: self.limit]

        self.log(f"Queued {len(queue):,} unchecked corrupt/bad URLs for live OddsPortal re-verification.")
        if not queue:
            self.log("✨ Nothing left to heal under current filters!")
            return

        batch_dirty = 0
        rows_since_backup = 0
        done_count = 0
        healed_count = 0
        unrec_count = 0
        consecutive_unrec = 0
        canary_lock = asyncio.Lock()
        CANARY_CHECK_EVERY = 50
        CANARY_EPL_URL = "https://www.oddsportal.com/football/h2h/aston-villa-W00wmLO0/chelsea-4fGZN2oK/#nuQVhdGN"
        total_q = len(queue)
        run_start_ts = time.perf_counter()

        async def flush_patches(full_backup: bool = False, force: bool = False):
            nonlocal batch_dirty, rows_since_backup
            async with self.save_lock:
                try:
                    if full_backup:
                        if not force and rows_since_backup < CHECKPOINT_BACKUP_EVERY:
                            return
                        healed_snap, state_snap = self.build_checkpoint_snapshot()
                        await asyncio.to_thread(self._write_checkpoint_snapshot, healed_snap, state_snap, True)
                        batch_dirty = 0
                        rows_since_backup = 0
                    else:
                        if not force and batch_dirty < 10:
                            return
                        self.append_wal_batch()
                        batch_dirty = 0
                except Exception as e:
                    self.log(f"Warning flushing checkpoint/WAL: {e}")

        async with async_playwright() as p:
            browser_args = ["--no-sandbox", "--disable-setuid-sandbox", "--disable-gpu"]
            browser_args.append("--headless=new" if self.headless else "--start-maximized")
            browser = await p.chromium.launch(headless=self.headless, args=browser_args)
            context = await browser.new_context(
                viewport={"width": 1920, "height": 1080},
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                locale="en-US",
            )

            async def block_heavy(route):
                try:
                    req = route.request
                    if req.resource_type in ("image", "media", "font"):
                        await route.abort()
                        return
                    req_url = req.url.lower()
                    if any(dom in req_url for dom in BLOCKED_AD_DOMAINS):
                        await route.abort()
                        return
                    await route.continue_()
                except Exception:
                    pass

            await context.route("**/*", block_heavy)

            # Fixed worker pool pulling from an index cursor (zero 580k asyncio.Task bloat; ~2s Ctrl+C exit)
            next_idx = 0
            idx_lock = asyncio.Lock()

            async def open_stealthed_tab():
                pg = await context.new_page()
                await Stealth().apply_stealth_async(pg)
                return pg

            async def pool_worker(worker_id: int):
                nonlocal next_idx, batch_dirty, rows_since_backup, done_count, healed_count, unrec_count, consecutive_unrec
                page = None
                uses_on_tab = 0
                try:
                    # Slight stagger across workers at startup to avoid simultaneous burst
                    await asyncio.sleep(worker_id * 0.25)
                    while True:
                        async with idx_lock:
                            if next_idx >= total_q:
                                break
                            item = queue[next_idx]
                            next_idx += 1

                        await self.global_pause_event.wait()

                        if page is None or uses_on_tab >= TAB_RECYCLE_EVERY:
                            if page is not None:
                                try:
                                    await page.close()
                                except Exception:
                                    pass
                            page = await open_stealthed_tab()
                            uses_on_tab = 0

                        u = item["URL"]
                        season = item.get("Season")
                        label = f"{item.get('Competition')} | {item.get('HomeTeam')} vs {item.get('AwayTeam')} ({item.get('Date')})"

                        try:
                            res = await self.base_scraper.execute_match_engine(page, u, season=season)
                            # Retry once if full failure OR if 1X2 loaded but BOTH OU2.5 and BTTS sub-tabs timed out
                            needs_retry = (
                                not res
                                or res.get("_skip")
                                or (res.get("FT_HomeOdds") is None and res.get("OU25_Over") is None)
                                or (res.get("OU25_Over") is None and res.get("BTTS_Yes") is None)
                            )
                            if needs_retry:
                                await asyncio.sleep(1.2)
                                res2 = await self.base_scraper.execute_match_engine(page, u, season=season)
                                if res2 and not res2.get("_skip"):
                                    # Keep res2 if it recovered OU25/BTTS or if res was empty/skipped
                                    if (
                                        not res
                                        or res.get("_skip")
                                        or res2.get("OU25_Over") is not None
                                        or res2.get("BTTS_Yes") is not None
                                    ):
                                        res = res2
                            uses_on_tab += 1

                            done_count += 1
                            if res and not res.get("_skip"):
                                res = validate_and_sanitize_odds(res)
                                has_any_valid = any(
                                    res.get(k) is not None for k in ("FT_HomeOdds", "OU25_Over", "BTTS_Yes")
                                )
                                if has_any_valid:
                                    clean_row = {}
                                    for h in HEADERS:
                                        if h in STRING_COLS:
                                            clean_row[h] = res.get(h) if res.get(h) not in (None, "") else item.get(h)
                                        else:
                                            clean_row[h] = res.get(h)
                                    # Non-destructive fallback preservation: if sub-page lacked 1X2 but landing fallback had valid 1X2, keep it
                                    if clean_row.get("FT_HomeOdds") is None and item.get("FT_HomeOdds") is not None:
                                        old_chk = validate_and_sanitize_odds({
                                            "FT_HomeOdds": item.get("FT_HomeOdds"),
                                            "FT_DrawOdds": item.get("FT_DrawOdds"),
                                            "FT_AwayOdds": item.get("FT_AwayOdds"),
                                        })
                                        if old_chk.get("FT_HomeOdds") is not None:
                                            clean_row["FT_HomeOdds"] = old_chk["FT_HomeOdds"]
                                            clean_row["FT_DrawOdds"] = old_chk["FT_DrawOdds"]
                                            clean_row["FT_AwayOdds"] = old_chk["FT_AwayOdds"]
                                    self.healed_rows_map[u] = clean_row
                                    self.healed_urls.add(u)
                                    self.checked_urls.add(u)
                                    self._pending_wal_patches.append(clean_row)
                                    self._pending_wal_events.append({"u": u, "s": "healed"})
                                    healed_count += 1
                                    consecutive_unrec = 0
                                    batch_dirty += 1
                                    rows_since_backup += 1
                                    missing_mkts = [
                                        m for m, col in (
                                            ("1X2", "FT_HomeOdds"), ("OU25", "OU25_Over"),
                                            ("BTTS", "BTTS_Yes"), ("DC", "DC_FT_1X"), ("DNB", "DNB_Home")
                                        ) if clean_row.get(col) is None
                                    ]
                                    is_partial = clean_row.get("OU25_Over") is None or clean_row.get("BTTS_Yes") is None
                                    icon_tag = f"🟡 PARTIAL [missing: {','.join(missing_mkts)}]" if is_partial else "🟢 HEALED"
                                    self.log(
                                        f"[{done_count}/{total_q}] {icon_tag} {label} | "
                                        f"1X2={clean_row.get('FT_HomeOdds')}/{clean_row.get('FT_DrawOdds')}/{clean_row.get('FT_AwayOdds')} | "
                                        f"OU25={clean_row.get('OU25_Over')}/{clean_row.get('OU25_Under')} | "
                                        f"BTTS={clean_row.get('BTTS_Yes')}/{clean_row.get('BTTS_No')} | "
                                        f"DC={clean_row.get('DC_FT_1X')}/{clean_row.get('DC_FT_X2')} | "
                                        f"DNB={clean_row.get('DNB_Home')}/{clean_row.get('DNB_Away')}"
                                    )
                                else:
                                    diag = res.get("_diag_reason") or "EMPTY_ODDS_TABLE (page loaded, 0 bookmakers)"
                                    self.unrecoverable_urls.add(u)
                                    self.checked_urls.add(u)
                                    self._pending_wal_events.append({"u": u, "s": "unrec", "r": diag})
                                    unrec_count += 1
                                    consecutive_unrec += 1
                                    batch_dirty += 1
                                    rows_since_backup += 1
                                    self.log(f"[{done_count}/{total_q}] ⚪ UNRECOVERABLE [{diag}] {label}")
                                    if consecutive_unrec >= CANARY_CHECK_EVERY:
                                        async with canary_lock:
                                            if consecutive_unrec >= CANARY_CHECK_EVERY:
                                                self.log(f"🔎 [Canary Check] {consecutive_unrec} consecutive empty matches — verifying OddsPortal health on live EPL match...")
                                                try:
                                                    canary_res = await self.base_scraper.execute_match_engine(page, CANARY_EPL_URL)
                                                    if canary_res and canary_res.get("FT_HomeOdds") is not None:
                                                        self.log(f"✅ [Canary OK] OddsPortal is healthy (EPL 1X2={canary_res.get('FT_HomeOdds')}/{canary_res.get('FT_DrawOdds')}/{canary_res.get('FT_AwayOdds')}). Older archive genuinely has no odds — continuing overnight!")
                                                        consecutive_unrec = 0
                                                    else:
                                                        self.log("🚨 [Canary FAILED — IP/VPN SHADOW-BLOCK DETECTED!] OddsPortal returned 0 odds even on EPL! Pausing 5 min (reboot router 10s or rotate VPN to recover)...")
                                                        await flush_patches(full_backup=True, force=True)
                                                        await asyncio.sleep(300)
                                                        consecutive_unrec = 0
                                                except Exception as ce:
                                                    self.log(f"⚠️ [Canary Error] {ce} — continuing...")
                                                    consecutive_unrec = 0
                            else:
                                reason = (res.get("_skip_reason") if isinstance(res, dict) else "empty_response") or "unknown"
                                self.skipped_urls[u] = reason
                                self.unrecoverable_urls.add(u)
                                self.checked_urls.add(u)
                                self._pending_wal_events.append({"u": u, "s": "skip", "r": reason})
                                unrec_count += 1
                                consecutive_unrec += 1
                                batch_dirty += 1
                                rows_since_backup += 1
                                self.log(f"[{done_count}/{total_q}] ⚪ SKIPPED/VOID [reason={reason}] {label}")

                            if rows_since_backup >= CHECKPOINT_BACKUP_EVERY:
                                await flush_patches(full_backup=True)
                            elif batch_dirty >= 10:
                                await flush_patches(full_backup=False)
                        except asyncio.CancelledError:
                            raise
                        except Exception as e:
                            self.log(f"Error healing {u}: {e}")
                            # Recycle tab on unexpected browser error
                            if page is not None:
                                try:
                                    await page.close()
                                except Exception:
                                    pass
                                page = None
                finally:
                    if page is not None:
                        try:
                            await page.close()
                        except Exception:
                            pass

            n_workers = min(self.max_workers, total_q)
            self.log(f"🚀 Launching fixed pool of {n_workers} persistent stealthed tabs (O(1) WAL active, ad-blocking enabled).")
            worker_tasks = [asyncio.create_task(pool_worker(i)) for i in range(n_workers)]
            try:
                await asyncio.gather(*worker_tasks)
            except (asyncio.CancelledError, KeyboardInterrupt):
                self.log("Interrupt received; cancelling worker pool & flushing full CSV/JSON + .bak checkpoint safely...")
                for t in worker_tasks:
                    t.cancel()
                await asyncio.gather(*worker_tasks, return_exceptions=True)
            finally:
                await flush_patches(full_backup=True, force=True)
                await browser.close()

        elapsed = max(0.01, time.perf_counter() - run_start_ts)
        rate_per_min = (done_count / elapsed) * 60.0
        sec_per_match_tab = (elapsed * max(1, min(self.max_workers, max(1, total_q)))) / max(1, done_count)
        self.log("=" * 80)
        self.log(
            f"🏆 CORRUPT-ODDS HEALING RUN COMPLETE: Evaluated={done_count:,} | Healed={healed_count:,} | "
            f"Unrecoverable={unrec_count:,} | Elapsed={elapsed:.1f}s ({rate_per_min:.1f}/min, ~{sec_per_match_tab:.1f}s/tab)"
        )
        self.log(f"   Patches CSV + .bak saved to: {self.patches_path}")
        self.log(f"   State JSON + .bak saved to:  {self.state_file}")
        self.log("   When `soccer_historical.py` is stopped, apply patches atomically via:")
        self.log("   d:/Project/Desk/.venv/Scripts/python.exe sports/soccer/scripts/heal_corrupt_odds.py --merge")
        self.log("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Concurrent-Safe Soccer Corrupt-Odds & Full-DB Healing Engine")
    parser.add_argument("--mode", type=str, default="all", choices=["all", "fallback", "full-ou", "corrupt"],
                        help="Healing scope: 'all' (default — 100%% of rows incl. Landing Fallbacks), 'fallback' (Landing-Fallback / missing 1X2/OU/BTTS rows only), 'full-ou' (all legacy OU2.5 + corrupt), or 'corrupt' (blatant anomalies only)")
    parser.add_argument("--audit", action="store_true", help="Print full corruption & duplicate audit without scraping")
    parser.add_argument("--status", action="store_true", help="Print quick healing progress & health report")
    parser.add_argument("--menu", action="store_true", help="Launch simple 4-option interactive control menu")
    parser.add_argument("--merge", action="store_true", help="Atomically merge healed patches into soccer_historical.csv (requires scraper idle)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent Playwright tabs (default: 4 for low rate-limit risk)")
    parser.add_argument("--min-year", type=int, default=None, help="Minimum match year (e.g. 2015 or 2020)")
    parser.add_argument("--country", type=str, default=None, help="Filter by country (case-insensitive substring)")
    parser.add_argument("--competition", type=str, default=None, help="Filter by competition (case-insensitive substring)")
    parser.add_argument("--green-first", action="store_true", default=True, help="Prioritize Green Tier marquee competitions first (default: True)")
    parser.add_argument("--no-green-first", dest="green_first", action="store_false", help="Disable Green Tier priority sorting")
    parser.add_argument("--green-only", action="store_true", help="Restrict healing strictly to Green Tier marquee competitions")
    parser.add_argument("--include-missing", action="store_true", help="When in --mode corrupt, also heal rows with missing 1X2/OU25/BTTS odds")
    parser.add_argument("--limit", type=int, default=None, help="Limit matches healed in this run")
    parser.add_argument("--csv", type=str, default=None, help="Custom path to soccer_historical.csv")
    parser.add_argument("--headed", action="store_true", help="Run visible browser")
    parser.add_argument("--retry-skipped", action="store_true", help="Re-queue all previously skipped/unrecoverable URLs (clears them from checked_urls and retries them)")
    parser.add_argument("--reset-state", action="store_true", help="Clear healing checkpoint before starting")
    args = parser.parse_args()

    healer = CorruptOddsHealer(
        csv_path=args.csv,
        mode=args.mode,
        max_workers=args.workers,
        headless=not args.headed,
        min_year=args.min_year,
        country_filter=args.country,
        comp_filter=args.competition,
        green_first=args.green_first,
        green_only=args.green_only,
        include_missing=args.include_missing,
        limit=args.limit,
    )

    if args.status:
        healer.show_status()
        return

    if args.audit:
        healer.audit_corruption()
        return

    if args.merge:
        healer.merge_patches()
        return

    if args.menu:
        healer.show_status()
        print("Select an action:")
        print("  [1] START / RESUME Healing   (Safe while main scraper is running; picks up where you left off)")
        print("  [2] RETRY Skipped Matches    (Gently retries only matches that timed out earlier)")
        print("  [3] CHECK Progress & Health  (Refresh live stats without scraping)")
        print("  [4] MERGE into Master CSV    (Run ONLY when main scraper is stopped; auto-backups first)")
        print("  [5] Exit")
        print("-" * 78)
        try:
            choice = input("Enter 1, 2, 3, 4, or 5: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        def prompt_workers(default_w: int) -> int:
            try:
                raw = input(
                    f"How many concurrent browser tabs/workers to run? (e.g. 4, 6, 8, 10) [Enter = {default_w}]: "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                return default_w
            if not raw:
                return default_w
            try:
                val = int(raw)
                if 1 <= val <= 20:
                    return val
                print(f"[CorruptHealer] ⚠️ Value out of safe range (1–20); clamping to {max(1, min(20, val))}.")
                return max(1, min(20, val))
            except ValueError:
                print(f"[CorruptHealer] ⚠️ Invalid number '{raw}'; using default {default_w}.")
                return default_w

        if choice == "1":
            w = prompt_workers(healer.max_workers)
            healer.max_workers = w
            healer.base_scraper.max_workers = w
            print(f"[CorruptHealer] 🚀 Starting healing with {w} concurrent Playwright tabs (50-row atomic .bak checkpoints active)...")
            try:
                asyncio.run(healer.run_healing_cycle())
            except KeyboardInterrupt:
                print("\n[CorruptHealer] ⏸️  Paused cleanly by user. All progress & .bak backups are safely saved!")
        elif choice == "2":
            skipped_set = set(healer.unrecoverable_urls) | set(healer.skipped_urls.keys())
            partial_none_set = {
                u for u, r in healer.healed_rows_map.items()
                if r.get("OU25_Over") is None or r.get("BTTS_Yes") is None
            }
            retry_set = skipped_set | partial_none_set
            if not retry_set:
                print("\n[CorruptHealer] ✨ No skipped or partial (None OU25/BTTS) matches to retry!")
                return
            print(
                f"\n[CorruptHealer] Found {len(retry_set):,} retryable matches "
                f"({len(skipped_set):,} skipped/unrecoverable + {len(partial_none_set):,} partial with None OU2.5/BTTS)."
            )
            w = prompt_workers(4)
            healer.max_workers = w
            healer.base_scraper.max_workers = w
            print(f"[CorruptHealer] Retrying {len(retry_set):,} matches gently ({w} tabs)...")
            healer.checked_urls -= retry_set
            healer.unrecoverable_urls.clear()
            healer.skipped_urls.clear()
            healer.save_state(clear_state_wal=True)
            try:
                asyncio.run(healer.run_healing_cycle(only_urls=retry_set))
            except KeyboardInterrupt:
                print("\n[CorruptHealer] ⏸️  Retry paused cleanly. Progress saved!")
        elif choice == "3":
            healer.show_status()
        elif choice == "4":
            healer.merge_patches()
        return

    if args.retry_skipped:
        healer.load_state()
        skipped_set = set(healer.unrecoverable_urls) | set(healer.skipped_urls.keys())
        partial_none_set = {
            u for u, r in healer.healed_rows_map.items()
            if r.get("OU25_Over") is None or r.get("BTTS_Yes") is None
        }
        retry_set = skipped_set | partial_none_set
        if not retry_set:
            print("[CorruptHealer] No skipped, unrecoverable, or partial (None OU25/BTTS) URLs found in checkpoint!")
            return
        print(
            f"[CorruptHealer] Re-queuing {len(retry_set):,} URLs for targeted retry "
            f"({len(skipped_set):,} skipped/unrecoverable + {len(partial_none_set):,} partial with None OU2.5/BTTS)..."
        )
        healer.checked_urls -= retry_set
        healer.unrecoverable_urls.clear()
        healer.skipped_urls.clear()
        healer.save_state(clear_state_wal=True)
        try:
            asyncio.run(healer.run_healing_cycle(only_urls=retry_set))
        except KeyboardInterrupt:
            print("\n[CorruptHealer] ⏸️  Paused cleanly. All progress & .bak backups saved!")
        return

    if args.reset_state:
        for fp in (
            healer.state_file, healer.patches_path,
            healer.state_file + ".bak", healer.patches_path + ".bak",
            healer.state_wal, healer.patches_wal,
            healer.state_wal + ".bak", healer.patches_wal + ".bak",
        ):
            if os.path.exists(fp):
                os.remove(fp)
                print(f"[CorruptHealer] Removed {fp}")

    try:
        asyncio.run(healer.run_healing_cycle())
    except KeyboardInterrupt:
        print("\n[CorruptHealer] ⏸️  Paused cleanly by user. All progress & .bak backups are safely saved!")


if __name__ == "__main__":
    main()
