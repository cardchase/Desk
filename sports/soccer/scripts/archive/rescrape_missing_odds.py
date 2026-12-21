"""
Soccer Historical Odds Enrichment & Healing Engine
===================================================
Targeted, high-throughput utility that visits match URLs with missing odds 
in soccer_historical.csv, re-extracts the full 38-market closing lines, and 
heals the dataset with zero data-loss guarantees.

Features:
- Direct-URL navigation bypassing catalog & pagination loops (5x–10x faster).
- Ephemeral page isolation with Playwright Stealth.
- Optimized resource blocking (aborts image, font, media) for low RAM & high speed.
- Dual persistence:
    1. Real-time incremental saves to soccer_historical_healed_patches.csv
       (Prevents write collision if the main scraper is running concurrently).
    2. Atomic disk flush to soccer_historical.csv (via --merge or in-place).
- Smart checkpoint state tracking (soccer_historical_healing_state.json).
- Automatic single-retry mechanism to overcome transient DOM hydration delays.
"""

import asyncio
import random
import re
import os
import sys
import json
import shutil
import argparse
import time
from datetime import datetime
from typing import Dict, Any, List, Optional, Set
import polars as pl
from playwright.async_api import async_playwright
from playwright_stealth import Stealth

# Ensure sports/soccer/scripts is on path to import base engine components
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from soccer_historical import HEADERS, OddsPortalSoccerScraper, validate_and_sanitize_odds

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass


def is_main_scraper_running() -> bool:
    """Check if soccer_historical.py is actively running in background."""
    try:
        import psutil
        for p in psutil.process_iter(['name', 'cmdline']):
            cmd = ' '.join(p.info['cmdline'] or [])
            if 'soccer_historical.py' in cmd and 'python' in (p.info['name'] or '').lower() and 'rescrape_missing_odds' not in cmd:
                return True
        return False
    except Exception:
        return False


class OddsHealingEngine:
    def __init__(
        self,
        headless: bool = True,
        max_workers: int = 8,
        csv_path: Optional[str] = None,
        min_year: Optional[int] = 2020,
        all_years: bool = False,
        country_filter: Optional[str] = None,
        comp_filter: Optional[str] = None,
        limit: Optional[int] = None,
        target_mode: str = "missing-1x2"
    ):
        if csv_path is None:
            data_dir = os.path.join(os.path.dirname(CURRENT_DIR), "data")
            csv_path = os.path.join(data_dir, "soccer_historical.csv")
        self.csv_path = csv_path
        self.target_mode = target_mode
        self.patches_path = os.path.splitext(self.csv_path)[0] + "_healed_patches.csv"
        state_suffix = f"_{target_mode.replace('-', '_')}" if target_mode != "missing-1x2" else ""
        self.state_file = os.path.splitext(self.csv_path)[0] + f"_healing_state{state_suffix}.json"
        self.headless = headless
        self.max_workers = max_workers
        self.min_year = min_year if not all_years else None
        self.all_years = all_years
        self.country_filter = country_filter.lower().strip() if country_filter else None
        self.comp_filter = comp_filter.lower().strip() if comp_filter else None
        self.limit = limit

        self.checked_urls: Set[str] = set()
        self.healed_urls: Set[str] = set()
        self.unrecoverable_urls: Set[str] = set()
        self.healed_rows_map: Dict[str, Dict[str, Any]] = {}

        self.global_pause_event = asyncio.Event()
        self.global_pause_event.set()
        self.is_cancelled = False
        self.save_lock = asyncio.Lock()
        
        # Base engine instance for executing match logic
        self.base_scraper = OddsPortalSoccerScraper(headless=self.headless, max_workers=self.max_workers)

    def log(self, msg: str):
        print(f"[OddsHealer] {msg}", flush=True)

    def load_state(self):
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.checked_urls = set(data.get("checked_urls", []))
                    self.healed_urls = set(data.get("healed_urls", []))
                    self.unrecoverable_urls = set(data.get("unrecoverable_urls", []))
                    self.log(f"Loaded healing state checkpoint: {len(self.checked_urls)} already evaluated ({len(self.healed_urls)} healed, {len(self.unrecoverable_urls)} unrecoverable/voided).")
            except Exception as e:
                self.log(f"Warning loading healing state: {e}")

        # Also load existing patches if available
        if os.path.exists(self.patches_path):
            try:
                string_cols = ["Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam", "Match_Status", "URL", "Is_Knockout", "Went_To_ET", "Match_Winner_Final"]
                schema = {h: pl.Utf8 if h in string_cols else pl.Float64 for h in HEADERS}
                patch_df = pl.read_csv(self.patches_path, schema_overrides=schema)
                for r in patch_df.to_dicts():
                    u = r.get("URL")
                    if u:
                        self.healed_rows_map[u] = r
                self.log(f"Loaded {len(self.healed_rows_map)} previously healed patches from {self.patches_path}")
            except Exception as e:
                self.log(f"Warning loading patches file: {e}")

    def save_state(self):
        try:
            out_dir = os.path.dirname(os.path.abspath(self.state_file))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            data = {
                "checked_urls": sorted(list(self.checked_urls)),
                "healed_urls": sorted(list(self.healed_urls)),
                "unrecoverable_urls": sorted(list(self.unrecoverable_urls)),
                "last_updated": datetime.now().isoformat()
            }
            tmp_json = self.state_file + ".tmp"
            with open(tmp_json, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            for _ in range(5):
                try:
                    os.replace(tmp_json, self.state_file)
                    break
                except Exception:
                    time.sleep(0.05)
        except Exception as e:
            self.log(f"Warning saving healing state: {e}")

    async def wait_for_clearance(self):
        if not self.global_pause_event.is_set():
            await self.global_pause_event.wait()

    def trigger_rate_limit_pause(self, seconds: int = 60):
        if self.global_pause_event.is_set():
            self.log(f"🛑 [RATE LIMIT DETECTED] Pausing worker pool for {seconds}s...")
            self.global_pause_event.clear()

            async def release():
                await asyncio.sleep(seconds)
                self.log("🟢 [RATE LIMIT CLEARED] Resuming healing pool.")
                self.global_pause_event.set()

            asyncio.create_task(release())

    def merge_patches(self):
        """Merge all healed patches into master soccer_historical.csv."""
        if not os.path.exists(self.patches_path):
            self.log(f"No patches file found at {self.patches_path}")
            return
        if not os.path.exists(self.csv_path):
            self.log(f"Master CSV not found at {self.csv_path}")
            return

        if is_main_scraper_running():
            self.log("⚠️ WARNING: soccer_historical.py is currently running! Please pause/stop the scraper before merging to avoid write collisions.")
            return

        self.log(f"Merging patches from {self.patches_path} into {self.csv_path}...")
        string_cols = ["Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam", "Match_Status", "URL", "Is_Knockout", "Went_To_ET", "Match_Winner_Final"]
        schema = {h: pl.Utf8 if h in string_cols else pl.Float64 for h in HEADERS}

        df = pl.read_csv(self.csv_path, schema_overrides=schema)
        patch_df = pl.read_csv(self.patches_path, schema_overrides=schema)

        old_missing = df.filter(pl.col("FT_HomeOdds").is_null()).height
        df_updated = df.update(patch_df, on="URL", how="left")
        new_missing = df_updated.filter(pl.col("FT_HomeOdds").is_null()).height

        # Write to tmp and swap
        tmp_csv = self.csv_path + ".tmp"
        df_updated.write_csv(tmp_csv)
        for _ in range(5):
            try:
                os.replace(tmp_csv, self.csv_path)
                break
            except Exception:
                time.sleep(0.1)

        self.log(f"✅ Merge complete! Restored closing odds for {old_missing - new_missing:,} matches.")
        self.log(f"   Matches missing 1X2 reduced from {old_missing:,} -> {new_missing:,} ({new_missing / len(df) * 100:.2f}% of dataset).")

    def audit_dataset(self):
        """Perform an instant, non-scraping audit of dataset odds completeness and provenance."""
        if not os.path.exists(self.csv_path):
            self.log(f"Error: Target CSV not found at {self.csv_path}")
            return

        string_cols = ["Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam", "Match_Status", "URL", "Is_Knockout", "Went_To_ET", "Match_Winner_Final"]
        schema = {h: pl.Utf8 if h in string_cols else pl.Float64 for h in HEADERS}
        df = pl.read_csv(self.csv_path, schema_overrides=schema)
        total_initial = len(df)

        df = df.with_columns([
            pl.col("Date").str.extract(r'(\d{4})$', 1).cast(pl.Int32, strict=False).alias("_Year")
        ])

        if self.min_year and not self.all_years:
            df = df.filter(pl.col("_Year") >= self.min_year)
        if self.country_filter:
            df = df.filter(pl.col("Country").str.to_lowercase().str.contains(self.country_filter))
        if self.comp_filter:
            df = df.filter(pl.col("Competition").str.to_lowercase().str.contains(self.comp_filter))

        total = len(df)
        if total == 0:
            self.log("No matches found matching the specified filters.")
            return

        # Classification
        # 1. Fully Enriched: Closing 1X2 AND OU25 populated
        c_full = df.filter(pl.col("FT_HomeOdds").is_not_null() & pl.col("OU25_Over").is_not_null()).height
        # 2. Minimal 1X2 (Landing Fallback signature): 1X2 present, zero sub-markets
        c_minimal = df.filter(
            pl.col("FT_HomeOdds").is_not_null() & 
            pl.col("OU25_Over").is_null() & 
            pl.col("BTTS_Yes").is_null() & 
            pl.col("1H_HomeOdds").is_null()
        ).height
        # 3. Partial 1X2: 1X2 present, OU25 null, but has some sub-market
        c_partial = df.filter(
            pl.col("FT_HomeOdds").is_not_null() & 
            pl.col("OU25_Over").is_null() & 
            (pl.col("BTTS_Yes").is_not_null() | pl.col("1H_HomeOdds").is_not_null())
        ).height
        # 4. Completely Missing 1X2
        c_missing = df.filter(pl.col("FT_HomeOdds").is_null()).height

        print("=" * 80)
        print("📊 DATASET ODDS COMPLETENESS & PROVENANCE AUDIT")
        print("=" * 80)
        print(f"Target Dataset:      {self.csv_path} (Total in DB: {total_initial:,})")
        filter_str = f"{'All Years' if self.all_years else f'Year >= {self.min_year}'}"
        if self.country_filter: filter_str += f", Country='{self.country_filter}'"
        if self.comp_filter: filter_str += f", Competition='{self.comp_filter}'"
        print(f"Audit Scope:         {total:,} matches ({filter_str})")
        print("-" * 80)
        print(f"1. 🟢 FULLY ENRICHED:            {c_full:8,d} ({c_full/total*100:5.1f}%)")
        print(f"   (Closing 1X2 + Over/Under 2.5 + Sub-markets populated from sub-page bookmakers)")
        print(f"2. ⚠️  MINIMAL 1X2 (FALLBACK):    {c_minimal:8,d} ({c_minimal/total*100:5.1f}%)")
        print(f"   (1X2 present, but ZERO sub-markets; captured via landing-page consensus odds)")
        print(f"3. 🟡 PARTIAL 1X2 (MISSING OU):  {c_partial:8,d} ({c_partial/total*100:5.1f}%)")
        print(f"   (1X2 present + HT/BTTS present, but Over/Under lines missing)")
        print(f"4. ❌ COMPLETELY MISSING 1X2:    {c_missing:8,d} ({c_missing/total*100:5.1f}%)")
        print(f"   (No 1X2 odds recorded; unpriced fixtures / failed scrapes)")
        print("-" * 80)

        # Top competitions table
        print("\n🏆 Top Competitions Breakdown:")
        comp_summary = df.group_by("Competition").agg([
            pl.len().alias("Total"),
            pl.col("FT_HomeOdds").filter(pl.col("FT_HomeOdds").is_not_null() & pl.col("OU25_Over").is_not_null()).len().alias("Full"),
            pl.col("FT_HomeOdds").filter(
                pl.col("FT_HomeOdds").is_not_null() & 
                pl.col("OU25_Over").is_null() & 
                pl.col("BTTS_Yes").is_null() & 
                pl.col("1H_HomeOdds").is_null()
            ).len().alias("Minimal"),
            pl.col("FT_HomeOdds").filter(pl.col("FT_HomeOdds").is_null()).len().alias("Missing")
        ]).sort("Total", descending=True).head(15)

        for row in comp_summary.to_dicts():
            c_name = row["Competition"][:28].ljust(28)
            tot = row["Total"]
            full_pct = row["Full"] / tot * 100
            min_pct = row["Minimal"] / tot * 100
            miss_pct = row["Missing"] / tot * 100
            print(f"  • {c_name} | Tot: {tot:5,d} | Full: {full_pct:4.0f}% | Minimal: {min_pct:4.0f}% | Missing: {miss_pct:4.0f}%")

        print("=" * 80)
        print("💡 HEALING RECOMMENDATIONS:")
        if c_missing > 0:
            print(f"  • To heal {c_missing:,} fixtures missing 1X2 lines:")
            print(f"    python sports/soccer/scripts/rescrape_missing_odds.py --mode missing-1x2")
        if c_minimal > 0:
            print(f"  • To verify/enrich {c_minimal:,} minimal landing-fallback fixtures:")
            print(f"    python sports/soccer/scripts/rescrape_missing_odds.py --mode fallback-only")
        if c_partial > 0:
            print(f"  • To enrich {c_partial + c_minimal:,} fixtures missing deeper markets (OU25/BTTS):")
            print(f"    python sports/soccer/scripts/rescrape_missing_odds.py --mode missing-deep")
        print("=" * 80)

    async def execute_healing_cycle(self):
        if not os.path.exists(self.csv_path):
            self.log(f"Error: Target CSV not found at {self.csv_path}")
            return

        self.load_state()

        main_is_running = is_main_scraper_running()
        if main_is_running:
            self.log("ℹ️  Note: soccer_historical.py is actively running in background.")
            self.log("   Healed odds will be safely flushed to soccer_historical_healed_patches.csv.")
            self.log("   You can run with --merge once the main crawl finishes to apply them in 1 second.")
        else:
            self.log("Master scraper is idle. Healed records will be applied directly to soccer_historical.csv.")

        # Step 1: Read dataset
        string_cols = ["Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam", "Match_Status", "URL", "Is_Knockout", "Went_To_ET", "Match_Winner_Final"]
        schema = {h: pl.Utf8 if h in string_cols else pl.Float64 for h in HEADERS}
        df = pl.read_csv(self.csv_path, schema_overrides=schema)
        total_rows = len(df)
        self.log(f"Loaded master dataset: {total_rows:,} matches from {self.csv_path}")

        # Step 2: Filter candidate matches based on target_mode
        df = df.with_columns([
            pl.col("Date").str.extract(r'(\d{4})$', 1).cast(pl.Int32, strict=False).alias("_Year")
        ])

        if self.target_mode == "missing-1x2":
            candidates = df.filter(pl.col("FT_HomeOdds").is_null() & pl.col("URL").is_not_null())
            mode_desc = "fixtures missing full-time 1X2 odds"
        elif self.target_mode == "fallback-only":
            candidates = df.filter(
                pl.col("FT_HomeOdds").is_not_null() & 
                pl.col("OU25_Over").is_null() & 
                pl.col("BTTS_Yes").is_null() & 
                pl.col("1H_HomeOdds").is_null() & 
                pl.col("URL").is_not_null()
            )
            mode_desc = "minimal landing-page fallback fixtures (1X2 present, zero sub-markets)"
        elif self.target_mode == "missing-deep":
            candidates = df.filter(
                pl.col("FT_HomeOdds").is_not_null() & 
                (pl.col("OU25_Over").is_null() | pl.col("BTTS_Yes").is_null()) & 
                pl.col("URL").is_not_null()
            )
            mode_desc = "fixtures missing deeper sub-markets (1X2 present, but OU25 or BTTS null)"
        elif self.target_mode == "corrupt-odds":
            ou_inv = (1.0 / pl.col("OU25_Over")) + (1.0 / pl.col("OU25_Under"))
            bt_inv = (1.0 / pl.col("BTTS_Yes")) + (1.0 / pl.col("BTTS_No"))
            o1_inv = (1.0 / pl.col("FT_HomeOdds")) + (1.0 / pl.col("FT_DrawOdds")) + (1.0 / pl.col("FT_AwayOdds"))
            ou_bad = pl.col("OU25_Over").is_not_null() & pl.col("OU25_Under").is_not_null() & ((ou_inv < 1.01) | (ou_inv > 1.18))
            bt_bad = pl.col("BTTS_Yes").is_not_null() & pl.col("BTTS_No").is_not_null() & (
                (bt_inv < 1.01) | (bt_inv > 1.18) | (pl.col("BTTS_Yes") > 6.50) | (pl.col("BTTS_No") > 6.50) |
                (pl.col("DNB_Home").is_not_null() & (pl.col("BTTS_Yes") == pl.col("DNB_Home")) & (pl.col("BTTS_No") == pl.col("DNB_Away")))
            )
            o1_bad = pl.col("FT_HomeOdds").is_not_null() & pl.col("FT_DrawOdds").is_not_null() & pl.col("FT_AwayOdds").is_not_null() & ((o1_inv < 1.01) | (o1_inv > 1.22))
            candidates = df.filter((ou_bad | bt_bad | o1_bad) & pl.col("URL").is_not_null())
            mode_desc = "fixtures with mathematically corrupted odds (negative/low vig, BTTS==DNB bleed, extreme prices)"
        elif self.target_mode == "all-incomplete":
            candidates = df.filter(
                (pl.col("FT_HomeOdds").is_null() | pl.col("OU25_Over").is_null() | pl.col("BTTS_Yes").is_null()) & 
                pl.col("URL").is_not_null()
            )
            mode_desc = "all incomplete fixtures (missing 1X2 OR missing deeper markets)"
        else:
            candidates = df.filter(pl.col("FT_HomeOdds").is_null() & pl.col("URL").is_not_null())
            mode_desc = "fixtures missing 1X2 closing odds"

        total_matching = len(candidates)
        self.log(f"Targeting Mode: [{self.target_mode}] ({mode_desc})")
        self.log(f"Total matching fixtures across dataset: {total_matching:,}")

        if self.min_year and not self.all_years:
            candidates = candidates.filter(pl.col("_Year") >= self.min_year)
            self.log(f"Filtered to matches with Year >= {self.min_year}: {len(candidates):,} candidate matches.")

        if self.country_filter:
            candidates = candidates.filter(pl.col("Country").str.to_lowercase().str.contains(self.country_filter))
            self.log(f"Filtered by country '{self.country_filter}': {len(candidates):,} matches.")

        if self.comp_filter:
            candidates = candidates.filter(pl.col("Competition").str.to_lowercase().str.contains(self.comp_filter))
            self.log(f"Filtered by competition '{self.comp_filter}': {len(candidates):,} matches.")

        # Exclude already evaluated URLs from checkpoint
        unprocessed_candidates = [r for r in candidates.to_dicts() if r["URL"] not in self.checked_urls]
        self.log(f"Unchecked candidate fixtures ready for healing: {len(unprocessed_candidates):,} matches.")

        if self.limit and self.limit > 0:
            unprocessed_candidates = unprocessed_candidates[:self.limit]
            self.log(f"Applied run limit: processing first {len(unprocessed_candidates):,} matches.")

        if not unprocessed_candidates:
            self.log("✨ All candidate fixtures have already been evaluated or meet no filter criteria!")
            return

        # Prepare fast in-memory URL-to-index lookup for atomic in-place updates if idle
        all_rows: List[Dict[str, Any]] = df.drop("_Year").to_dicts()
        url_to_idx: Dict[str, int] = {r["URL"]: i for i, r in enumerate(all_rows) if r.get("URL")}

        # Automatic safety backup before proceeding
        backup_path = self.csv_path + ".bak_heal"
        try:
            shutil.copyfile(self.csv_path, backup_path)
            self.log(f"Created safety backup at {backup_path}")
        except Exception as e:
            self.log(f"Warning creating safety backup: {e}")

        # Step 3: Run Playwright with optimized resource blocking
        semaphore = asyncio.Semaphore(self.max_workers)
        healed_batch_counter = 0
        total_candidates_count = len(unprocessed_candidates)
        completed_count = 0
        healed_count = 0
        unrecoverable_count = 0

        async with async_playwright() as p:
            browser_args = ['--no-sandbox', '--disable-setuid-sandbox', '--disable-gpu']
            if self.headless:
                browser_args.extend(['--headless=new'])
            else:
                browser_args.extend(['--start-maximized'])

            browser = await p.chromium.launch(headless=self.headless, args=browser_args)
            context = await browser.new_context(
                viewport={"width": 1920, "height": 1080},
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                locale="en-US"
            )

            # Block heavy images, media, and fonts for 3x speed and low RAM
            async def filter_resources(route):
                try:
                    if route.request.resource_type in ["image", "media", "font"]:
                        await route.abort()
                    else:
                        await route.continue_()
                except Exception:
                    pass

            await context.route("**/*", filter_resources)

            async def flush_patches_to_disk():
                nonlocal healed_batch_counter
                async with self.save_lock:
                    try:
                        # 1. Flush patches file
                        if self.healed_rows_map:
                            patch_list = list(self.healed_rows_map.values())
                            patch_df = pl.DataFrame(patch_list, schema=schema)
                            tmp_patch = self.patches_path + ".tmp"
                            patch_df.write_csv(tmp_patch)
                            for _ in range(5):
                                try:
                                    os.replace(tmp_patch, self.patches_path)
                                    break
                                except Exception:
                                    await asyncio.sleep(0.1)

                        # 2. Flush to master CSV only if main scraper is NOT currently active
                        if not is_main_scraper_running():
                            out_df = pl.DataFrame(all_rows, schema=schema)
                            tmp_file = self.csv_path + ".tmp"
                            out_df.write_csv(tmp_file)
                            for _ in range(5):
                                try:
                                    os.replace(tmp_file, self.csv_path)
                                    break
                                except Exception:
                                    await asyncio.sleep(0.1)

                        self.save_state()
                        healed_batch_counter = 0
                    except Exception as e:
                        self.log(f"Warning during disk flush: {e}")

            async def process_healing_target(item: Dict[str, Any], idx: int):
                nonlocal completed_count, healed_count, unrecoverable_count, healed_batch_counter
                target_url = item["URL"]
                target_season = item.get("Season")
                home = item.get("HomeTeam") or "Home"
                away = item.get("AwayTeam") or "Away"

                await self.wait_for_clearance()
                # Stagger worker starts
                await asyncio.sleep(random.uniform(0.15, 0.45))

                async with semaphore:
                    if self.is_cancelled:
                        return

                    await self.wait_for_clearance()
                    m_page = None
                    try:
                        m_page = await context.new_page()
                        await Stealth().apply_stealth_async(m_page)

                        # Execute match scraping engine (sub-page inspection)
                        res = await self.base_scraper.execute_match_engine(m_page, target_url, season=target_season)
                        
                        # Resilient single-retry if initial attempt missed odds
                        if not res or (res.get("FT_HomeOdds") is None and res.get("OU25_Over") is None):
                            await asyncio.sleep(1.2)
                            res = await self.base_scraper.execute_match_engine(m_page, target_url, season=target_season)

                        completed_count += 1

                        has_bookmaker_ft = res and res.get("FT_HomeOdds") is not None
                        has_deep = res and (res.get("OU25_Over") is not None or res.get("BTTS_Yes") is not None)

                        if res and not res.get("_skip") and (has_bookmaker_ft or has_deep):
                            # Data successfully recovered or enriched from sub-page!
                            healed_count += 1
                            healed_batch_counter += 1
                            self.healed_urls.add(target_url)
                            self.checked_urls.add(target_url)

                            # Sanitize newly scraped odds & avoid keeping old corrupt odds when in corrupt-odds mode
                            res = validate_and_sanitize_odds(res)
                            if self.target_mode == "corrupt-odds":
                                clean_res = {k: (res.get(k) if k not in string_cols else (res.get(k) if res.get(k) not in (None, "") else item.get(k))) for k in HEADERS}
                            else:
                                clean_res = validate_and_sanitize_odds({k: res.get(k) if res.get(k) is not None else item.get(k) for k in HEADERS})
                            self.healed_rows_map[target_url] = clean_res

                            # Update in-memory master row
                            row_idx = url_to_idx.get(target_url)
                            if row_idx is not None:
                                for col, val in res.items():
                                    if col in HEADERS and val is not None:
                                        all_rows[row_idx][col] = val

                            ft_odds_str = f"{clean_res.get('FT_HomeOdds')}/{clean_res.get('FT_DrawOdds')}/{clean_res.get('FT_AwayOdds')}"
                            ou_str = f"OU25: {clean_res.get('OU25_Over')}/{clean_res.get('OU25_Under')}" if clean_res.get('OU25_Over') else "OU: N/A"
                            tag = "ENRICHED" if item.get("FT_HomeOdds") is not None else "HEALED"
                            self.log(f"[{completed_count}/{total_candidates_count}] 🟢 [{tag}] {home} vs {away} | 1X2: {ft_odds_str} | {ou_str}")

                            if healed_batch_counter >= 10:
                                await flush_patches_to_disk()
                        else:
                            # Sub-page confirmed empty of active bookmakers / unrecoverable
                            unrecoverable_count += 1
                            self.unrecoverable_urls.add(target_url)
                            self.checked_urls.add(target_url)
                            if item.get("FT_HomeOdds") is not None:
                                self.log(f"[{completed_count}/{total_candidates_count}] ⚪ [CONFIRMED MINIMAL] {home} vs {away} (sub-page has no bookmakers; retained landing odds)")
                            else:
                                self.log(f"[{completed_count}/{total_candidates_count}] ⚪ [NO ODDS] {home} vs {away} (voided or not archived)")

                    except Exception as e:
                        self.log(f"Error healing {target_url}: {e}")
                    finally:
                        if m_page:
                            try:
                                await m_page.close()
                            except Exception:
                                pass

            self.log(f"Starting healing worker pool with {self.max_workers} concurrent tabs...")
            tasks = [asyncio.create_task(process_healing_target(item, i)) for i, item in enumerate(unprocessed_candidates)]

            try:
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                self.log("Interrupt received! Finalizing in-progress writes...")
            finally:
                # Final flush on completion
                await flush_patches_to_disk()
                await browser.close()

        self.log("=" * 75)
        self.log("🏆 HEALING CYCLE COMPLETE")
        self.log(f"Evaluated Fixtures:  {completed_count:,}")
        self.log(f"Successfully Healed: {healed_count:,} matches (populated with closing odds)")
        self.log(f"Unrecoverable/Void:  {unrecoverable_count:,} matches (confirmed without active lines)")
        self.log(f"Patches File:        {self.patches_path}")
        if is_main_scraper_running():
            self.log("ℹ️  To merge these patches into the master CSV after the main crawler stops, run:")
            self.log("   python sports/soccer/scripts/rescrape_missing_odds.py --merge")
        else:
            self.log(f"Master CSV Updated:  {self.csv_path}")
        self.log("=" * 75)


def main():
    parser = argparse.ArgumentParser(description="OddsPortal Soccer Odds Enrichment & Healing Tool")
    parser.add_argument("--mode", "--target", dest="mode", type=str, default="missing-1x2",
                        choices=["missing-1x2", "missing-deep", "fallback-only", "corrupt-odds", "all-incomplete"],
                        help="Targeting mode: 'missing-1x2', 'missing-deep', 'fallback-only', 'corrupt-odds', or 'all-incomplete'")
    parser.add_argument("--deep", action="store_true", help="Shortcut for --mode missing-deep (enriches fixtures missing OU25/BTTS)")
    parser.add_argument("--fallback-only", action="store_true", help="Shortcut for --mode fallback-only (checks fixtures with landing-only odds)")
    parser.add_argument("--audit", action="store_true", help="Run comprehensive dataset odds completeness & provenance audit without scraping")
    parser.add_argument("--min-year", type=int, default=2020, help="Minimum match year to heal (default: 2020)")
    parser.add_argument("--all", action="store_true", help="Process all years (overrides --min-year)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent browser tabs (default: 8)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of matches to heal in this run")
    parser.add_argument("--country", type=str, default=None, help="Filter to specific country")
    parser.add_argument("--competition", type=str, default=None, help="Filter to specific competition")
    parser.add_argument("--csv", type=str, default=None, help="Path to soccer_historical.csv")
    parser.add_argument("--headed", action="store_true", help="Run browser in visible mode")
    parser.add_argument("--menu", action="store_true", help="Launch interactive guided healing & audit menu")
    parser.add_argument("--reset-state", action="store_true", help="Reset healing checkpoint to re-evaluate all")
    parser.add_argument("--merge", action="store_true", help="Merge existing healed patches into master CSV and exit")

    args = parser.parse_args()

    if args.menu:
        print("=" * 75)
        print("⚽ SOCCER ODDS AUDIT & HEALING CONTROL CENTER")
        print("=" * 75)
        print(" [1] Quick Dataset Audit       - Inspect missing/fallback odds (Year >= 2020)")
        print(" [2] Full History Audit        - Inspect all historical matches (1998-2026)")
        print(" [3] Heal Missing 1X2 Lines    - Recover matches with zero odds")
        print(" [4] Check Landing Fallbacks   - Verify sub-pages for matches with 1X2 only")
        print(" [5] Enrich Deeper Markets     - Recover missing Over/Under & BTTS lines")
        print(" [6] Merge Healed Patches      - Apply recovered patches to master CSV")
        print("=" * 75)
        try:
            choice = input("Select an action [1-6]: ").strip()
        except EOFError:
            choice = "1"
        if choice == "1":
            engine = OddsHealingEngine(csv_path=args.csv, min_year=2020)
            engine.audit_dataset()
            return
        elif choice == "2":
            engine = OddsHealingEngine(csv_path=args.csv, all_years=True)
            engine.audit_dataset()
            return
        elif choice == "3":
            engine = OddsHealingEngine(csv_path=args.csv, min_year=2020, target_mode="missing-1x2", max_workers=args.workers, headless=not args.headed)
            asyncio.run(engine.execute_healing_cycle())
            return
        elif choice == "4":
            engine = OddsHealingEngine(csv_path=args.csv, min_year=2020, target_mode="fallback-only", max_workers=args.workers, headless=not args.headed)
            asyncio.run(engine.execute_healing_cycle())
            return
        elif choice == "5":
            engine = OddsHealingEngine(csv_path=args.csv, min_year=2022, target_mode="missing-deep", max_workers=args.workers, headless=not args.headed)
            asyncio.run(engine.execute_healing_cycle())
            return
        elif choice == "6":
            engine = OddsHealingEngine(csv_path=args.csv)
            engine.merge_patches()
            return
        else:
            print("Exiting.")
            return

    mode = args.mode
    if args.deep:
        mode = "missing-deep"
    elif args.fallback_only:
        mode = "fallback-only"

    engine = OddsHealingEngine(
        headless=not args.headed,
        max_workers=args.workers,
        csv_path=args.csv,
        min_year=args.min_year,
        all_years=args.all,
        country_filter=args.country,
        comp_filter=args.competition,
        limit=args.limit,
        target_mode=mode
    )

    if args.audit:
        engine.audit_dataset()
        return

    if args.merge:
        engine.merge_patches()
        return

    if args.reset_state:
        if os.path.exists(engine.state_file):
            os.remove(engine.state_file)
            print(f"[OddsHealer] Reset state file: {engine.state_file}")
        if os.path.exists(engine.patches_path):
            os.remove(engine.patches_path)
            print(f"[OddsHealer] Reset patches file: {engine.patches_path}")

    print("=" * 75)
    print("⚽ SOCCER HISTORICAL ODDS HEALER & ENRICHMENT ENGINE")
    print(f"Target CSV: {engine.csv_path}")
    print(f"Targeting Mode: [{engine.target_mode.upper()}]")
    print(f"Year Scope: {'All Years' if args.all else f'>= {args.min_year}'}")
    if args.country: print(f"Country Filter: {args.country}")
    if args.competition: print(f"Competition Filter: {args.competition}")
    if args.limit: print(f"Run Limit: {args.limit} matches")
    print(f"Workers: {args.workers} tabs | Headless: {not args.headed}")
    print(f"State File: {engine.state_file}")
    print(f"Patches File: {engine.patches_path}")
    print("=" * 75)

    asyncio.run(engine.execute_healing_cycle())


if __name__ == "__main__":
    main()
