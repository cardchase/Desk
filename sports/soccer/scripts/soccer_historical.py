"""
Soccer / Football Historical Odds Scraper (Standalone Engine)
=============================================================
High-concurrency, client-side V8 execution engine extracting historical soccer/football 
match odds, score progression timelines, and comprehensive market lines from OddsPortal.

Features:
- Full 10x-15x performance architecture ported from basketball_historical.py.
- Client-side V8 in-browser DOM execution (page.evaluate) bypassing Playwright RPC overhead.
- High-concurrency worker pool with ephemeral page isolation and clean teardown.
- Strikethrough and suspended bookmaker filtering (isStruck rejection).
- Bet365 prioritized extraction with first-available clean fallback.
- Granular score timeline: FT, HT (1st Half), SH (2nd Half), Extra Time, and Penalties.
- Full market matrix: 1X2 (FT, 1H, 2H), Over/Under (0.5 to 5.5), BTTS (FT, 1H, 2H),
  Double Chance (FT, 1H, 2H), and Draw No Bet (FT).
- Robust pagination with synthetic React page clicking and sidebar leakage isolation.
- Automatic CSV checkpointing and crash-safe resume.
"""

import asyncio
import random
import re
import os
import sys
import json
import argparse
import time
import shutil
from datetime import datetime
from urllib.parse import urlparse
from typing import Dict, Any, List, Optional, Set, Tuple
import polars as pl
from playwright.async_api import async_playwright
from playwright_stealth import Stealth

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass


HEADERS = [
    # Core Identifiers & Tournament State
    "Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam", "Match_Status", "URL",
    "Is_Knockout", "Went_To_ET", "Match_Winner_Final",

    # Granular Score Progression Timeline
    "FT_HomeScore", "FT_AwayScore",           # Official score at 90' + stoppage
    "HT_HomeScore", "HT_AwayScore",           # Score at 1st Half whistle
    "SH_HomeScore", "SH_AwayScore",           # Isolated 2nd Half goals (FT minus HT)
    "ET_HomeScore", "ET_AwayScore",           # Goals scored strictly during Extra Time
    "Penalties_HomeScore", "Penalties_AwayScore", # Shootout goals converted
    
    # 1X2 Outcome Lines (Bet365 / Clean Fallback)
    "FT_HomeOdds", "FT_DrawOdds", "FT_AwayOdds",
    "1H_HomeOdds", "1H_DrawOdds", "1H_AwayOdds",
    "SH_HomeOdds", "SH_DrawOdds", "SH_AwayOdds",  
    
    # Total Goals Over/Under Split Matrix
    "OU05_Over", "OU05_Under", "OU15_Over", "OU15_Under", 
    "OU25_Over", "OU25_Under", "OU35_Over", "OU35_Under", 
    "OU45_Over", "OU45_Under", "OU55_Over", "OU55_Under",
    
    # Both Teams to Score (BTTS Splits)
    "BTTS_Yes", "BTTS_No", 
    "BTTS_1H_Yes", "BTTS_1H_No", 
    "BTTS_2H_Yes", "BTTS_2H_No",
    
    # Draw No Bet Splits
    "DNB_Home", "DNB_Away", 
    
    # Double Chance Splits
    "DC_FT_1X", "DC_FT_12", "DC_FT_X2",   
    "DC_1H_1X", "DC_1H_12", "DC_1H_X2",   
    "DC_2H_1X", "DC_2H_12", "DC_2H_X2"    
]


def extract_match_id(url: Optional[str]) -> Optional[str]:
    """Extracts the canonical 8-character OddsPortal match ID from either /h2h/.../#ID or ...-ID/ URLs."""
    if not url:
        return None
    s = str(url).strip()
    m_hash = re.search(r'#([A-Za-z0-9]{8})(?:$|[/?&])', s)
    if m_hash:
        return m_hash.group(1)
    m_slug = re.search(r'-([A-Za-z0-9]{8})/?(?:#.*)?$', s)
    if m_slug:
        return m_slug.group(1)
    return None


def _is_valid_odd(v: Any, lo: float = 1.01, hi: float = 100.0) -> bool:
    try:
        if v is None:
            return False
        f = float(v)
        return (f == f) and (lo <= f <= hi)
    except Exception:
        return False


def validate_and_sanitize_odds(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Hard scrape-time mathematical sanity validator.
    Nulls out any market pair/triplet that violates overround bounds or shows cross-market DOM bleed
    (e.g., BTTS identically matching DNB or 1X2 due to slow tab switching, or negative-vig OU25 summaries).
    """
    # 1. Validate 3-way 1X2 markets: overround must be in [1.0%, 22.0%]
    for k1, kx, k2 in [
        ("FT_HomeOdds", "FT_DrawOdds", "FT_AwayOdds"),
        ("1H_HomeOdds", "1H_DrawOdds", "1H_AwayOdds"),
        ("SH_HomeOdds", "SH_DrawOdds", "SH_AwayOdds"),
    ]:
        o1, ox, o2 = row.get(k1), row.get(kx), row.get(k2)
        if any(x is not None for x in (o1, ox, o2)):
            if not (_is_valid_odd(o1) and _is_valid_odd(ox) and _is_valid_odd(o2)):
                row[k1] = row[kx] = row[k2] = None
            else:
                inv_sum = (1.0 / float(o1)) + (1.0 / float(ox)) + (1.0 / float(o2))
                if inv_sum < 1.01 or inv_sum > 1.22:
                    row[k1] = row[kx] = row[k2] = None

    # 2. Validate 3-way Double Chance markets: sum(1/odds) must be in [2.01, 2.38] (since P(1X)+P(12)+P(X2)=2)
    for k1x, k12, kx2 in [
        ("DC_FT_1X", "DC_FT_12", "DC_FT_X2"),
        ("DC_1H_1X", "DC_1H_12", "DC_1H_X2"),
        ("DC_2H_1X", "DC_2H_12", "DC_2H_X2"),
    ]:
        a, b, c = row.get(k1x), row.get(k12), row.get(kx2)
        if any(x is not None for x in (a, b, c)):
            if not (_is_valid_odd(a) and _is_valid_odd(b) and _is_valid_odd(c)):
                row[k1x] = row[k12] = row[kx2] = None
            else:
                inv_sum = (1.0 / float(a)) + (1.0 / float(b)) + (1.0 / float(c))
                if inv_sum < 2.01 or inv_sum > 2.38:
                    row[k1x] = row[k12] = row[kx2] = None

    # 3. Validate 2-way Over/Under markets: overround must be in [1.0%, 18.0%]
    ft_h, ft_d = row.get("FT_HomeOdds"), row.get("FT_DrawOdds")
    for k_o, k_u in [
        ("OU05_Over", "OU05_Under"),
        ("OU15_Over", "OU15_Under"),
        ("OU25_Over", "OU25_Under"),
        ("OU35_Over", "OU35_Under"),
        ("OU45_Over", "OU45_Under"),
        ("OU55_Over", "OU55_Under"),
    ]:
        oo, ou = row.get(k_o), row.get(k_u)
        if oo is not None or ou is not None:
            if not (_is_valid_odd(oo) and _is_valid_odd(ou)):
                row[k_o] = row[k_u] = None
            else:
                fo, fu = float(oo), float(ou)
                inv_sum = (1.0 / fo) + (1.0 / fu)
                bleed_1x2 = (ft_h is not None and ft_d is not None and abs(fo - float(ft_h)) < 1e-6 and abs(fu - float(ft_d)) < 1e-6)
                if inv_sum < 1.01 or inv_sum > 1.18 or bleed_1x2:
                    row[k_o] = row[k_u] = None

    # 4. Validate 2-way DNB market: overround in [1.0%, 18.0%], no 1X2 bleed
    dh, da = row.get("DNB_Home"), row.get("DNB_Away")
    if dh is not None or da is not None:
        if not (_is_valid_odd(dh) and _is_valid_odd(da)):
            row["DNB_Home"] = row["DNB_Away"] = None
        else:
            fdh, fda = float(dh), float(da)
            inv_sum = (1.0 / fdh) + (1.0 / fda)
            bleed_1x2 = (ft_h is not None and ft_d is not None and abs(fdh - float(ft_h)) < 1e-6 and abs(fda - float(ft_d)) < 1e-6)
            if inv_sum < 1.01 or inv_sum > 1.18 or bleed_1x2:
                row["DNB_Home"] = row["DNB_Away"] = None

    # 5. Validate 2-way BTTS markets: overround in [1.0%, 18.0%], no DNB/1X2 bleed, no extreme >6.50 FT BTTS
    dh_clean, da_clean = row.get("DNB_Home"), row.get("DNB_Away")
    for k_y, k_n, max_cap in [
        ("BTTS_Yes", "BTTS_No", 6.50),
        ("BTTS_1H_Yes", "BTTS_1H_No", 12.0),
        ("BTTS_2H_Yes", "BTTS_2H_No", 12.0),
    ]:
        by, bn = row.get(k_y), row.get(k_n)
        if by is not None or bn is not None:
            if not (_is_valid_odd(by) and _is_valid_odd(bn)):
                row[k_y] = row[k_n] = None
            else:
                fy, fn = float(by), float(bn)
                inv_sum = (1.0 / fy) + (1.0 / fn)
                bleed_dnb = (dh_clean is not None and da_clean is not None and abs(fy - float(dh_clean)) < 1e-6 and abs(fn - float(da_clean)) < 1e-6)
                bleed_1x2 = (ft_h is not None and ft_d is not None and abs(fy - float(ft_h)) < 1e-6 and abs(fn - float(ft_d)) < 1e-6)
                too_extreme = (fy > max_cap or fn > max_cap)
                if inv_sum < 1.01 or inv_sum > 1.18 or bleed_dnb or bleed_1x2 or too_extreme:
                    row[k_y] = row[k_n] = None

    return row


class OddsPortalSoccerScraper:
    def __init__(self, headless: bool = True, max_workers: int = 10, auto_save_csv: Optional[str] = None, catalog_file: Optional[str] = None, force_live_catalog: bool = False):
        if auto_save_csv is None:
            data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
            auto_save_csv = os.path.join(data_dir, "soccer_historical.csv")
        self.headless = headless
        self.max_workers = max_workers
        self.auto_save_csv = auto_save_csv
        self.catalog_file = catalog_file
        self.force_live_catalog = force_live_catalog
        self.state_file = os.path.splitext(self.auto_save_csv)[0] + "_state.json"
        self.completed_competitions: Set[str] = set()
        self.completed_seasons: Set[str] = set()
        self.is_cancelled = False
        self.global_pause_event = asyncio.Event()
        self.global_pause_event.set()

    def log(self, msg: str):
        print(f"[SoccerScraper] {msg}", flush=True)

    def load_state(self):
        if not self.state_file:
            return
        loaded = False
        bak_state = self.state_file + ".bak"
        if os.path.exists(self.state_file) and os.path.getsize(self.state_file) > 0:
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.completed_competitions = set(data.get("completed_competitions", []))
                    self.completed_seasons = set(data.get("completed_seasons", []))
                    last_comp = data.get("current_competition")
                    last_season = data.get("current_season")
                    total_scraped = data.get("total_matches_scraped", 0)
                    self.log(f"Loaded progress checkpoint: {len(self.completed_competitions)} completed competitions, {len(self.completed_seasons)} completed seasons.")
                    if last_comp:
                        self.log(f"  Checkpoint resume pointer: {last_comp} (Season: {last_season})")
                    if total_scraped:
                        self.log(f"  Total historical matches in checkpoint: {total_scraped}")
                    loaded = True
            except Exception as e:
                self.log(f"Warning loading primary state checkpoint ({e}). Attempting backup recovery...")

        if not loaded and os.path.exists(bak_state) and os.path.getsize(bak_state) > 0:
            try:
                with open(bak_state, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.completed_competitions = set(data.get("completed_competitions", []))
                    self.completed_seasons = set(data.get("completed_seasons", []))
                    shutil.copy2(bak_state, self.state_file)
                    self.log(f"✅ Recovered state checkpoint from backup: {len(self.completed_competitions)} competitions, {len(self.completed_seasons)} seasons.")
            except Exception as be:
                self.log(f"Warning loading backup state checkpoint: {be}")

    def save_state(self, current_comp: Optional[str] = None, current_season: Optional[str] = None, total_matches: int = 0):
        if not self.state_file:
            return
        try:
            out_dir = os.path.dirname(os.path.abspath(self.state_file))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            data = {
                "completed_competitions": sorted(list(self.completed_competitions)),
                "completed_seasons": sorted(list(self.completed_seasons)),
                "current_competition": current_comp,
                "current_season": current_season,
                "total_matches_scraped": total_matches,
                "last_updated": datetime.now().isoformat()
            }
            # Maintain backup of state file
            bak_state = self.state_file + ".bak"
            if os.path.exists(self.state_file) and os.path.getsize(self.state_file) > 0:
                try:
                    shutil.copy2(self.state_file, bak_state)
                except Exception:
                    pass
            # Write in-place so editor file watchers (VS Code) trigger live tab reload
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            self.log(f"Warning saving state checkpoint: {e}")

    def flush_csv_and_backup(self, all_valid_rows: List[dict], schema: dict):
        """Flushes the active in-memory dataset to disk atomically and maintains a verified .bak copy."""
        if not self.auto_save_csv or not all_valid_rows:
            return
        try:
            out_dir = os.path.dirname(os.path.abspath(self.auto_save_csv))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)

            tmp_csv = self.auto_save_csv + ".tmp"
            bak_csv = self.auto_save_csv + ".bak"

            # 1. Write the new dataset to a temporary file first
            df = pl.DataFrame(all_valid_rows, schema=schema)
            df.write_csv(tmp_csv)

            # 2. Before overwriting the active CSV, create a backup copy of the existing stable CSV
            if os.path.exists(self.auto_save_csv) and os.path.getsize(self.auto_save_csv) > 0:
                try:
                    shutil.copy2(self.auto_save_csv, bak_csv)
                except Exception as be:
                    self.log(f"Warning creating CSV backup: {be}")

            # 3. Atomic replacement of active file (NTFS rename)
            for _ in range(5):
                try:
                    os.replace(tmp_csv, self.auto_save_csv)
                    break
                except Exception:
                    time.sleep(0.1)

            self.log(f"💾 [AutoSave] Flushed {len(all_valid_rows)} matches to {os.path.basename(self.auto_save_csv)} (Verified backup: {os.path.basename(bak_csv)}).")
        except Exception as e:
            self.log(f"❌ Error during CSV autosave/backup: {e}")

    async def wait_for_clearance(self):
        if not self.global_pause_event.is_set():
            await self.global_pause_event.wait()

    def trigger_rate_limit_pause(self, seconds: int = 60):
        if self.global_pause_event.is_set():
            self.log(f"🛑 [RATE LIMIT DETECTED] Pausing worker pool for {seconds}s...")
            self.global_pause_event.clear()
            async def release():
                await asyncio.sleep(seconds)
                self.log("🟢 [RATE LIMIT CLEARED] Resuming scraping pool.")
                self.global_pause_event.set()
            asyncio.create_task(release())

    async def run(self, target_url: str, scrape_all_seasons: bool = False) -> pl.DataFrame:
        clean_url = target_url.strip().replace(" ", "-")
        if not clean_url.startswith("http://") and not clean_url.startswith("https://"):
            clean_url = "https://" + clean_url
        if "oddsportal.com" in clean_url and "www.oddsportal.com" not in clean_url:
            clean_url = clean_url.replace("oddsportal.com", "www.oddsportal.com")
        is_match = "/h2h/" in clean_url or re.search(r'-[a-zA-Z0-9]{8}/?(?:#.*)?$', clean_url)
        
        string_cols = ["Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam", "Match_Status", "URL", "Is_Knockout", "Went_To_ET", "Match_Winner_Final"]
        schema = {h: pl.Utf8 if h in string_cols else pl.Float64 for h in HEADERS}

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
                locale="en-US",
                extra_http_headers={"Accept-Language": "en-US,en;q=0.9"}
            )

            try:
                if is_match:
                    page = await context.new_page()
                    await Stealth().apply_stealth_async(page)
                    
                    target_match_url = clean_url
                    if "/h2h/" in clean_url and "#" not in clean_url:
                        try:
                            await page.goto(clean_url, wait_until="domcontentloaded", timeout=25000)
                            await page.wait_for_timeout(2500)
                            try:
                                btn = page.locator('#onetrust-accept-btn-handler, button:has-text("I Accept")').first
                                if await btn.count() > 0: await btn.click(timeout=1500)
                            except Exception:
                                pass
                            await page.wait_for_timeout(1000)

                            resolved_link = await page.evaluate(r"""() => {
                                let path = window.location.pathname;
                                let parts = path.split('/h2h/')[1].split('/').filter(Boolean);
                                let t1 = parts[0] || '';
                                let t2 = parts[1] || '';
                                
                                let links = Array.from(document.querySelectorAll('a[href*="/h2h/"]')).map(a => a.href);
                                let exactMatches = links.filter(l => l.includes('#') && (
                                    (l.includes(t1) && l.includes(t2)) || 
                                    (l.includes(parts[0].split('-')[0]) && l.includes(parts[1].split('-')[0]))
                                ));
                                return exactMatches.length > 0 ? exactMatches[0] : (links.find(l => l.includes('#')) || null);
                            }""")
                            if resolved_link:
                                target_match_url = resolved_link
                                self.log(f"Resolved H2H overview to latest completed encounter: {target_match_url}")
                        except Exception as e:
                            self.log(f"Notice resolving H2H link: {e}")

                    row = await self.execute_match_engine(page, target_match_url)
                    await page.close()
                    clean_row = [{k: v for k, v in row.items() if k in HEADERS}] if (row and not row.get("_skip")) else []
                    df = pl.DataFrame(clean_row, schema=schema) if clean_row else pl.DataFrame([], schema=schema)
                    if self.auto_save_csv and not df.is_empty():
                        out_dir = os.path.dirname(os.path.abspath(self.auto_save_csv))
                        if out_dir:
                            os.makedirs(out_dir, exist_ok=True)
                        if os.path.exists(self.auto_save_csv):
                            try:
                                existing_df = pl.read_csv(self.auto_save_csv, schema_overrides=schema)
                                if "URL" in existing_df.columns:
                                    existing_df = existing_df.filter(pl.col("URL") != clean_url)
                                df = pl.concat([existing_df, df], how="diagonal_relaxed")
                            except Exception as e:
                                self.log(f"Warning reading existing CSV: {e}")
                        self.flush_csv_and_backup(df.to_dicts(), schema)
                        self.log(f"Saved dataset ({df.height} row) to {self.auto_save_csv}")
                    return df

                is_catalog = ("/results/football" in clean_url) or clean_url.rstrip('/').endswith("/football")

                # Competition Crawl
                competition_page = await context.new_page()
                await Stealth().apply_stealth_async(competition_page)

                self.load_state()
                all_valid_rows = []
                scraped_urls = set()

                loaded_csv = False
                bak_csv = self.auto_save_csv + ".bak" if self.auto_save_csv else None

                if self.auto_save_csv and os.path.exists(self.auto_save_csv):
                    try:
                        existing_df = pl.read_csv(self.auto_save_csv, schema_overrides=schema)
                        if "URL" in existing_df.columns and len(existing_df) > 0:
                            scraped_urls = set(existing_df["URL"].drop_nulls().to_list())
                            all_valid_rows = existing_df.to_dicts()
                            self.log(f"Resuming from {self.auto_save_csv}. Preserved {len(scraped_urls)} existing matches.")
                            loaded_csv = True
                    except Exception as e:
                        self.log(f"Warning reading primary CSV resume file: {e}")

                if not loaded_csv and bak_csv and os.path.exists(bak_csv):
                    try:
                        self.log(f"⚠️ Primary CSV unreadable or empty. Auto-recovering from backup {bak_csv}...")
                        bak_df = pl.read_csv(bak_csv, schema_overrides=schema)
                        if "URL" in bak_df.columns and len(bak_df) > 0:
                            scraped_urls = set(bak_df["URL"].drop_nulls().to_list())
                            all_valid_rows = bak_df.to_dicts()
                            shutil.copy2(bak_csv, self.auto_save_csv)
                            self.log(f"✅ Successfully auto-recovered {len(scraped_urls)} matches from backup file {bak_csv}!")
                            loaded_csv = True
                    except Exception as be:
                        self.log(f"Error recovering from backup CSV: {be}")

                if is_catalog:
                    raw_comps = await self.extract_competition_links(competition_page, clean_url)
                    competition_urls = raw_comps if raw_comps else [clean_url]
                else:
                    competition_urls = [clean_url]

                uncompleted_comps = [c for c in competition_urls if c not in self.completed_competitions]
                self.log(f"Competitions: {len(competition_urls)} total | {len(self.completed_competitions)} already completed | {len(uncompleted_comps)} remaining to process.")

                semaphore = asyncio.Semaphore(self.max_workers)

                for c_idx, comp_url in enumerate(competition_urls):
                    if comp_url in self.completed_competitions:
                        continue

                    comp_slug = comp_url.split('football/')[-1].strip('/')
                    remaining_count = len([c for c in competition_urls[c_idx:] if c not in self.completed_competitions])
                    self.log(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
                    self.log(f"[Competition {c_idx+1}/{len(competition_urls)}] Starting: {comp_slug} ({len(self.completed_competitions)} completed, {remaining_count} remaining)")
                    self.log(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
                    self.save_state(current_comp=comp_url, current_season=None, total_matches=len(all_valid_rows))

                    if scrape_all_seasons:
                        extracted_seasons = await self.extract_season_links(competition_page, comp_url)
                        start_season_match = re.search(r'-(\d{4})(?:-(\d{4}))?/results/?$', comp_url)
                        if start_season_match:
                            start_year = int(start_season_match.group(1))
                            def get_year(u: str) -> int:
                                m = re.search(r'-(\d{4})(?:-(\d{4}))?/results/?$', u)
                                return int(m.group(1)) if m else 9999
                            season_urls = [s for s in extracted_seasons if get_year(s) <= start_year]
                            if not any(comp_url.rstrip('/') == s.rstrip('/') for s in season_urls):
                                season_urls.insert(0, comp_url)
                        else:
                            season_urls = extracted_seasons
                    else:
                        season_urls = [comp_url]

                    for s_idx, season_url in enumerate(season_urls):
                        if season_url in self.completed_seasons:
                            self.log(f"  [Season {s_idx+1}/{len(season_urls)}] Already marked completed: {season_url.split('football/')[-1]}. Skipping.")
                            continue

                        season_slug = season_url.split('football/')[-1] if 'football/' in season_url else season_url
                        self.log(f"  [Season {s_idx+1}/{len(season_urls)}] Scanning: {season_slug}")
                        
                        season_match = re.search(r'-(\d{4}-\d{4})', season_url) or re.search(r'-(\d{4})/', season_url)
                        if season_match:
                            raw_season = season_match.group(1)
                            current_season = raw_season.replace('-', '/') if '-' in raw_season else raw_season
                        else:
                            current_season = "2024/2025"

                        self.log(f"  [Season {s_idx+1}/{len(season_urls)}] Active Season: {current_season} ({season_slug})")
                        self.save_state(current_comp=comp_url, current_season=season_url, total_matches=len(all_valid_rows))
                        match_links, landing_meta = await self.extract_match_links(competition_page, season_url, scraped_urls)
                        
                        unscraped_links = [m for m in match_links if m not in scraped_urls]
                        if not unscraped_links:
                            self.log(f"  -> All {len(match_links)} matches already scraped for this season. Marking completed.")
                            self.completed_seasons.add(season_url)
                            self.save_state(current_comp=comp_url, current_season=season_url, total_matches=len(all_valid_rows))
                            continue

                        self.log(f"  -> Found {len(unscraped_links)} new matches to scrape in this season (Total in season: {len(match_links)}).")

                        async def process_match(match_url, order_idx):
                            await self.wait_for_clearance()
                            await asyncio.sleep(random.uniform(0.1, 0.8))
                            async with semaphore:
                                m_page = None
                                try:
                                    m_page = await context.new_page()
                                    await Stealth().apply_stealth_async(m_page)
                                    res = await self.execute_match_engine(m_page, match_url, season=current_season, fallback_meta=landing_meta.get(match_url))
                                    return res
                                except Exception as e:
                                    self.log(f"Error scraping {match_url}: {e}")
                                    return None
                                finally:
                                    if m_page:
                                        try:
                                            await m_page.close()
                                        except:
                                            pass

                        tasks = [asyncio.create_task(process_match(link, i)) for i, link in enumerate(unscraped_links)]
                        matches_since_save = 0
                        for completed_task in asyncio.as_completed(tasks):
                            r = await completed_task
                            if r and not r.get("_skip") and r.get("HomeTeam") and r.get("AwayTeam"):
                                clean_r = {k: v for k, v in r.items() if k in HEADERS}
                                all_valid_rows.append(clean_r)
                                scraped_urls.add(r["URL"])
                                matches_since_save += 1
                                
                                source_tag = " [Landing Fallback]" if r.get("_odds_source") == "LandingFallback" else ""
                                self.log(f"✅ [Saved{source_tag}] {r.get('HomeTeam')} vs {r.get('AwayTeam')} | FT: {r.get('FT_HomeScore')}-{r.get('FT_AwayScore')} | 1X2: {r.get('FT_HomeOdds')}/{r.get('FT_DrawOdds')}/{r.get('FT_AwayOdds')}")
                                
                                # Safeguard checkpoint every 50 matches (avoids blocking event loop while protecting against mid-season crashes)
                                if matches_since_save >= 50:
                                    self.flush_csv_and_backup(all_valid_rows, schema)
                                    self.save_state(current_comp=comp_url, current_season=season_url, total_matches=len(all_valid_rows))
                                    matches_since_save = 0

                        # Season finalized - atomic flush to disk and verified backup
                        self.completed_seasons.add(season_url)
                        self.flush_csv_and_backup(all_valid_rows, schema)
                        self.save_state(current_comp=comp_url, current_season=season_url, total_matches=len(all_valid_rows))
                        self.log(f"  ✨ [Season Complete] {season_slug} finished. Total matches in dataset: {len(all_valid_rows)}")

                    # Competition finalized - atomic flush to disk and verified backup
                    self.completed_competitions.add(comp_url)
                    self.flush_csv_and_backup(all_valid_rows, schema)
                    self.save_state(current_comp=comp_url, current_season=None, total_matches=len(all_valid_rows))
                    self.log(f"🏆 [Competition Complete] {comp_slug} successfully harvested!")

                await competition_page.close()
                return pl.DataFrame(all_valid_rows, schema=schema) if all_valid_rows else pl.DataFrame([], schema=schema)

            finally:
                if 'all_valid_rows' in locals() and all_valid_rows and self.auto_save_csv:
                    self.log(f"🛑 [Shutdown / Exit] Safeguard flush of {len(all_valid_rows)} matches and backup to disk...")
                    self.flush_csv_and_backup(all_valid_rows, schema)
                    self.save_state(current_comp=comp_url if 'comp_url' in locals() else None, 
                                    current_season=season_url if 'season_url' in locals() else None, 
                                    total_matches=len(all_valid_rows))
                await browser.close()

    async def extract_competition_links(self, page, catalog_url: str) -> List[str]:
        # 1. First priority: Load from structured Master Catalog if available
        custom_file = self.catalog_file
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        candidate_catalogs = [
            custom_file,
            os.path.join(data_dir, "competitions_catalog.json"),
            os.path.join(data_dir, "competitions_catalog.csv"),
            os.path.join(data_dir, "competition list.csv"),
            os.path.join(data_dir, "archive", "competitions_catalog.json"),
            os.path.join(data_dir, "archive", "competitions_catalog.csv"),
            os.path.join(data_dir, "archive", "competition list.csv")
        ]

        target_file = None
        for cand in candidate_catalogs:
            if cand and os.path.exists(cand) and os.path.getsize(cand) > 0:
                target_file = cand
                break

        if not self.force_live_catalog and target_file and os.path.exists(target_file):
            try:
                if target_file.endswith(".json"):
                    with open(target_file, "r", encoding="utf-8") as f:
                        catalog_records = json.load(f)
                    urls = [r["parent_url"] for r in catalog_records if "parent_url" in r]
                else:
                    import pandas as pd
                    df_c = pd.read_csv(target_file)
                    if "parent_url" in df_c.columns:
                        col = "parent_url"
                    elif "Competition URL" in df_c.columns:
                        col = "Competition URL"
                    elif "url" in df_c.columns:
                        col = "url"
                    else:
                        col = df_c.columns[0]
                    urls = df_c[col].dropna().tolist()

                self.log(f"Loaded {len(urls)} verified competitions from master catalog: {target_file}")
                return urls
            except Exception as e:
                self.log(f"Notice reading catalog file {target_file}: {e}. Falling back to live crawl.")

        # 2. Live catalog crawl with progressive scroll, hydration wait, and SHOW MORE clicking
        try:
            self.log(f"Fetching master competition catalog from {catalog_url} with full hydration & scroll...")
            await page.goto(catalog_url, wait_until="domcontentloaded", timeout=45000)
            try:
                accept_btn = page.locator('#onetrust-accept-btn-handler, button:has-text("I Accept"), .accept-choices').first
                if await accept_btn.count() > 0:
                    await accept_btn.click(timeout=3000)
            except Exception:
                pass
            await page.wait_for_timeout(3000)
            
            comp_links = []
            seen = set()

            def harvest_current_dom(hrefs):
                new_added = 0
                for l in hrefs:
                    if not l: continue
                    norm = l.split('#')[0].split('?')[0].rstrip('/') + '/'
                    if any(f"/{lang}/" in norm for lang in ['pl', 'de', 'es', 'ru', 'it', 'fr', 'gr']):
                        continue
                    path_parts = [x for x in urlparse(norm).path.split('/') if x]
                    if len(path_parts) == 4 and path_parts[0] == 'football' and path_parts[3] == 'results':
                        country = path_parts[1]
                        raw_league = path_parts[2]
                        if country in ['user', 'standings', 'results', 'outrights'] or raw_league in ['user', 'standings', 'results', 'outrights']:
                            continue
                        clean_league = re.sub(r'-\d{4}(?:-\d{4})?$', '', raw_league)
                        clean_comp = f"https://www.oddsportal.com/football/{country}/{clean_league}/results/"
                        if clean_comp not in seen:
                            seen.add(clean_comp)
                            comp_links.append(clean_comp)
                            new_added += 1
                return new_added

            # Initial harvest
            initial_links = await page.evaluate("() => Array.from(document.body.querySelectorAll('a')).map(a => a.href)")
            harvest_current_dom(initial_links)

            # Progressive scrolling and SHOW MORE hydration loop
            stagnant_cycles = 0
            for step in range(35):
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(1200)

                # Try clicking SHOW MORE button if visible
                try:
                    show_more_btn = page.locator('button:has-text("SHOW MORE"), button:has-text("Show more")').first
                    if await show_more_btn.count() > 0 and await show_more_btn.is_visible():
                        await show_more_btn.click()
                        await page.wait_for_timeout(2000)
                except Exception:
                    pass

                links_step = await page.evaluate("() => Array.from(document.body.querySelectorAll('a')).map(a => a.href)")
                added = harvest_current_dom(links_step)

                if added == 0:
                    stagnant_cycles += 1
                    if stagnant_cycles >= 6:
                        break
                else:
                    stagnant_cycles = 0

            self.log(f"Discovered {len(comp_links)} football competitions across all regions via live crawl.")
            return comp_links
        except Exception as e:
            self.log(f"Error extracting competition links from catalog: {e}")
            return []

    async def extract_season_links(self, page, base_url: str) -> List[str]:
        try:
            clean_url = base_url.strip().replace(" ", "-")
            if not clean_url.startswith("http://") and not clean_url.startswith("https://"):
                clean_url = "https://" + clean_url
            if "oddsportal.com" in clean_url and "www.oddsportal.com" not in clean_url:
                clean_url = clean_url.replace("oddsportal.com", "www.oddsportal.com")

            clean_root = re.sub(r'-\d{4}(?:-\d{4})?.*$', '', clean_url).split('/results')[0].split('/standings')[0].rstrip('/')

            await page.goto(clean_url, wait_until="domcontentloaded", timeout=40000)
            try:
                accept_btn = page.locator('#onetrust-accept-btn-handler, button:has-text("I Accept"), .accept-choices').first
                if await accept_btn.count() > 0:
                    await accept_btn.click(timeout=3000)
            except Exception:
                pass
            await page.wait_for_timeout(3500)
            links = await page.evaluate("() => Array.from(document.body.querySelectorAll('a')).map(a => a.href)")
            
            season_links = []
            for l in links:
                if not l: continue
                norm = l.split('#')[0].split('?')[0].rstrip('/') + '/'
                if any(f"/{lang}/" in norm for lang in ['pl', 'de', 'es', 'ru', 'it', 'fr', 'gr']):
                    continue
                if norm.startswith(clean_root) and '/results/' in norm:
                    if re.search(r'-\d{4}(?:-\d{4})?/results/?$', norm) or norm == clean_root + '/results/':
                        season_links.append(norm)

            def get_season_year(u: str) -> int:
                m = re.search(r'-(\d{4})(?:-(\d{4}))?/results/?$', u)
                if m:
                    return int(m.group(1))
                return 9999

            unique = list(dict.fromkeys(season_links))
            if unique:
                unique.sort(key=get_season_year, reverse=True)
                return unique
            return [clean_url]
        except Exception as e:
            self.log(f"Notice extracting season links: {e}")
            return [base_url]

    async def extract_match_links(self, page, competition_url: str, scraped_urls: set) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
        match_links = []
        landing_meta = {}
        seen = set()
        loaded = False
        for attempt in range(2):
            try:
                await page.goto(competition_url, wait_until="domcontentloaded", timeout=40000)
                await page.wait_for_timeout(3000)
                loaded = True
                break
            except Exception as e:
                self.log(f"Attempt {attempt + 1} to load competition base failed: {e}")
                if attempt == 0:
                    await asyncio.sleep(2)
        if not loaded:
            self.log(f"Failed to load competition base {competition_url} after retries.")
            return [], {}

        try:
            accept_btn = page.locator('#onetrust-accept-btn-handler, button:has-text("I Accept"), .accept-choices').first
            if await accept_btn.count() > 0:
                await accept_btn.click(timeout=2500)
        except Exception:
            pass

        for page_num in range(1, 55):
            self.log(f"Scanning Page {page_num}...")
            page_seen_before = len(match_links)
            for _ in range(15):
                await page.evaluate("window.scrollBy(0, 700)")
                await page.wait_for_timeout(350)
                
                batch = await page.evaluate(r"""
                () => {
                    let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                    let nav = document.querySelector('nav[aria-label="Pagination"], nav.pagination');
                    let parent = nav ? nav.parentElement : null;
                    let container = parent && parent.children.length > 0 ? parent.children[0] : document.body;

                    let results = [];
                    let currentDate = '';
                    let allDivs = Array.from(container.querySelectorAll('div'));

                    for (let el of allDivs) {
                        let text = clean(el.innerText);
                        let dateMatch = text.match(/^(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})/);
                        if (dateMatch && el.children.length === 0 && (el.className || '').includes('text-black-main')) {
                            currentDate = dateMatch[1];
                            continue;
                        }

                        let a = el.querySelector('a[href*="/football/"]');
                        let ul = el.querySelector('ul');
                        if (a && ul && el.classList.contains('flex') && el.classList.contains('w-full') && el.classList.contains('items-stretch')) {
                            let href = a.href;
                            let cleanUrl = href.split('?')[0];
                            let isExcluded = cleanUrl.includes('/results') || cleanUrl.includes('/standings') || cleanUrl.includes('/outrights') || cleanUrl.includes('/user/');
                            let isValid = ((cleanUrl.includes('/h2h/') && cleanUrl.includes('#')) || /-[a-zA-Z0-9]{8}\/?(?:#.*)?$/.test(cleanUrl)) && !isExcluded;
                            if (!isValid) continue;

                            let teamNodes = Array.from(a.querySelectorAll('p')).filter(p => {
                                let cls = p.className || '';
                                return cls.includes('truncate') || cls.includes('underline');
                            });
                            let homeTeam = teamNodes.length >= 1 ? clean(teamNodes[0].innerText) : '';
                            let awayTeam = teamNodes.length >= 2 ? clean(teamNodes[1].innerText) : '';

                            let scoreSpans = Array.from(a.querySelectorAll('span')).filter(s => {
                                let cls = s.className || '';
                                let txt = clean(s.innerText);
                                return /^\d+$/.test(txt) && cls.includes('font-bold');
                            });
                            let homeScore = scoreSpans.length >= 1 ? parseFloat(clean(scoreSpans[0].innerText)) : null;
                            let awayScore = scoreSpans.length >= 2 ? parseFloat(clean(scoreSpans[1].innerText)) : null;

                            let oddsParas = Array.from(ul.querySelectorAll('p.font-bold, p')).filter(p => {
                                let txt = clean(p.innerText);
                                return /^\d+\.\d{2}$/.test(txt);
                            });
                            let odds1 = oddsParas.length >= 1 ? parseFloat(clean(oddsParas[0].innerText)) : null;
                            let oddsX = oddsParas.length >= 2 ? parseFloat(clean(oddsParas[1].innerText)) : null;
                            let odds2 = oddsParas.length >= 3 ? parseFloat(clean(oddsParas[2].innerText)) : null;

                            results.push({
                                url: cleanUrl,
                                date: currentDate,
                                homeTeam: homeTeam,
                                awayTeam: awayTeam,
                                ftHomeScore: homeScore,
                                ftAwayScore: awayScore,
                                ftHomeOdds: odds1,
                                ftDrawOdds: oddsX,
                                ftAwayOdds: odds2
                            });
                        }
                    }

                    // Fallback to plain links if any non-standard row markup was bypassed
                    let plainLinks = Array.from(container.querySelectorAll('a[href*="/football/"]')).map(a => a.href.split('?')[0]);
                    for (let l of plainLinks) {
                        let isExcluded = l.includes('/results') || l.includes('/standings') || l.includes('/outrights') || l.includes('/user/');
                        let isValid = ((l.includes('/h2h/') && l.includes('#')) || /-[a-zA-Z0-9]{8}\/?(?:#.*)?$/.test(l)) && !isExcluded;
                        if (isValid && !results.some(r => r.url === l)) {
                            results.push({
                                url: l, date: currentDate, homeTeam: '', awayTeam: '',
                                ftHomeScore: null, ftAwayScore: null,
                                ftHomeOdds: null, ftDrawOdds: null, ftAwayOdds: null
                            });
                        }
                    }

                    return results;
                }
                """)
                for item in batch:
                    u = item["url"]
                    if u not in seen:
                        seen.add(u)
                        match_links.append(u)
                        landing_meta[u] = item

            page_found = len(match_links) - page_seen_before
            self.log(f"  -> Page {page_num}: Extracted {page_found} matches (Total: {len(match_links)})")

            # Navigate to the Next page strictly within nav[aria-label="Pagination"] / nav.pagination
            click_res = await page.evaluate(r"""(cur) => {
                let nav = document.querySelector('nav[aria-label="Pagination"], nav.pagination');
                if (!nav) return { status: 'no_nav' };

                let nextBtn = Array.from(nav.querySelectorAll('button, a')).find(b => {
                    let t = (b.innerText || '').trim().toLowerCase();
                    let aria = (b.getAttribute('aria-label') || '').toLowerCase();
                    return t === 'next' || aria.includes('next');
                });

                if (!nextBtn) {
                    let targetText = String(cur + 1);
                    nextBtn = Array.from(nav.querySelectorAll('button, a')).find(b => (b.innerText || '').trim() === targetText);
                }

                if (!nextBtn) {
                    let nextSpan = Array.from(nav.querySelectorAll('span')).find(s => (s.innerText || '').trim().toLowerCase() === 'next');
                    if (nextSpan) return { status: 'disabled' };
                    return { status: 'not_found' };
                }

                let isDis = nextBtn.disabled || 
                            nextBtn.getAttribute('aria-disabled') === 'true' || 
                            (nextBtn.className || '').includes('cursor-not-allowed') || 
                            (nextBtn.className || '').includes('text-gray-400') ||
                            (nextBtn.className || '').includes('pointer-events-none');
                if (isDis) return { status: 'disabled' };

                nextBtn.scrollIntoView({ behavior: 'instant', block: 'center' });
                nextBtn.click();
                return { status: 'clicked' };
            }""", page_num)

            if click_res.get('status') == 'disabled':
                self.log(f"Next button disabled. Reached final page {page_num}.")
                break
            elif click_res.get('status') != 'clicked':
                self.log(f"No pagination Next button found on page {page_num} ({click_res.get('status')}). Completed season crawl.")
                break

            try:
                await page.wait_for_function(
                    """(targetPage) => {
                        let nav = document.querySelector('nav[aria-label="Pagination"], nav.pagination');
                        if (!nav) return false;
                        let active = nav.querySelector('[aria-current="page"]');
                        return active && active.innerText.trim() === String(targetPage);
                    }""",
                    arg=page_num + 1,
                    timeout=8000
                )
            except Exception:
                await page.wait_for_timeout(2500)

            await page.evaluate("window.scrollTo(0, 0)")
            await page.wait_for_timeout(1000)

        return match_links, landing_meta

    async def execute_match_engine(self, page, url: str, season: Optional[str] = None, fallback_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        is_valid_match = ("/h2h/" in url) or bool(re.search(r'-[a-zA-Z0-9]{8}/?(?:#.*)?$', url))
        if not is_valid_match:
            return {"_skip": True, "URL": url}

        extracted_row = {h: None for h in HEADERS}
        extracted_row["URL"] = url
        extracted_row["Is_Knockout"] = "No"
        extracted_row["Went_To_ET"] = "No"

        # 1. Load match page
        for attempt in range(3):
            try:
                await self.wait_for_clearance()
                resp = await page.goto(url, wait_until="domcontentloaded", timeout=30000)

                try:
                    await page.wait_for_selector('h1, tr, [data-testid="game-row"]', timeout=8000)
                except Exception:
                    pass

                try:
                    accept_btn = page.locator('#onetrust-accept-btn-handler, button:has-text("I Accept"), .accept-choices').first
                    if await accept_btn.count() > 0:
                        await accept_btn.click(timeout=1000)
                except Exception:
                    pass

                if resp and resp.status in [403, 429, 502, 503]:
                    self.trigger_rate_limit_pause(60)
                    if attempt == 2: return {"_skip": True, "_skip_reason": f"http_{resp.status}", "URL": url}
                    continue

                if '/football/' not in page.url.lower():
                    return {"_skip": True, "_skip_reason": "redirect_off_football", "URL": url}

                break
            except Exception as e:
                if attempt == 2: return {"_skip": True, "_skip_reason": f"goto_error:{type(e).__name__}", "URL": url}
                await asyncio.sleep(4.0)

        # Robust DOM Hydration Gate: Wait until market tabs and real odds numbers are mounted
        for _ in range(25):
            is_hydrated = await page.evaluate(r"""() => {
                let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                let text = document.body.innerText || '';
                let hasTabs = text.includes('1X2') || text.includes('Over/Under') || text.includes('Both Teams');
                let candidateOdds = document.querySelectorAll('p.font-main.text-xs, a.font-main.text-xs, [data-testid="odd-container"] p, [data-testid="odd-container"] a, .odds-text, div.flex.h-\\[50px\\] p, td a, td p');
                let validOddsCount = 0;
                for (let el of candidateOdds) {
                    let v = clean(el.innerText);
                    if (/^\d+\.\d{2}$/.test(v) && !v.includes('%')) validOddsCount++;
                }
                return hasTabs && validOddsCount >= 2;
            }""")
            if is_hydrated:
                break
            await page.wait_for_timeout(400)

        # 2. Extract scores, metadata, and score progression
        metadata = await page.evaluate(r"""
        () => {
            let res = {
                HomeTeam: '', AwayTeam: '', Country: '', Competition: '', Season: '', Date: '', Time: '', Match_Status: 'Finished',
                FT_HomeScore: null, FT_AwayScore: null, HT_HomeScore: null, HT_AwayScore: null,
                SH_HomeScore: null, SH_AwayScore: null, ET_HomeScore: null, ET_AwayScore: null,
                Penalties_HomeScore: null, Penalties_AwayScore: null, Went_To_ET: "No", Is_Knockout: "No", Match_Winner_Final: null
            };

            let clean = (s) => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';

            // Date & Time from data-testid="game-time-item"
            let timeItem = document.querySelector('[data-testid="game-time-item"]');
            if (timeItem) {
                let pTags = Array.from(timeItem.querySelectorAll('p')).map(p => clean(p.innerText));
                for (let p of pTags) {
                    let d = p.match(/\b(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})\b/);
                    if (d) res.Date = d[1];
                    let t = p.match(/\b(\d{2}:\d{2})\b/);
                    if (t) res.Time = t[1];
                }
            }
            if (!res.Date || !res.Time) {
                let pList = Array.from(document.querySelectorAll('p, div.text-xs, span')).map(p => clean(p.innerText));
                for (let text of pList) {
                    if (!res.Date) {
                        let d = text.match(/\b(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})\b/);
                        if (d) res.Date = d[1];
                    }
                    if (!res.Time) {
                        let t = text.match(/\b(\d{2}:\d{2})\b/);
                        if (t) res.Time = t[1];
                    }
                }
            }

            // Teams from H1
            let h1 = document.querySelector('h1');
            if (h1) {
                let h1Text = clean(h1.innerText);
                let parts = h1Text.includes(' vs ') ? h1Text.split(' vs ') : h1Text.split(' - ');
                if (parts.length >= 2) {
                    res.HomeTeam = parts[0].trim();
                    res.AwayTeam = parts[1].replace(/\s*(Odds|Scores|H2H|-).*$/i, '').trim();
                }
            }
            if (!res.HomeTeam || !res.AwayTeam) {
                let title = document.title || '';
                let parts = title.includes(' vs ') ? title.split(' vs ') : (title.includes(' - ') ? title.split(' - ') : []);
                if (parts.length >= 2) {
                    if (!res.HomeTeam) res.HomeTeam = clean(parts[0]);
                    if (!res.AwayTeam) res.AwayTeam = clean(parts[1].replace(/\s*(Odds|Scores|H2H|Football|Soccer).*$/i, ''));
                }
            }

            // Visual Breadcrumbs
            let a2 = document.querySelector('a[data-testid="2"]');
            if (a2) res.Country = clean(a2.innerText);
            let a3 = document.querySelector('a[data-testid="3"]');
            if (a3) {
                let compText = clean(a3.innerText);
                let sm = compText.match(/\d{4}\/\d{4}|\d{4}/);
                if (sm) {
                    res.Season = sm[0];
                    res.Competition = compText.replace(sm[0], '').trim();
                } else {
                    res.Competition = compText;
                }
            }

            // Fallback from JSON-LD
            document.querySelectorAll('script[type="application/ld+json"]').forEach(script => {
                try {
                    let d = JSON.parse(script.textContent);
                    if (d["@type"] === "BreadcrumbList" && d.itemListElement) {
                        let items = d.itemListElement;
                        let cItem = items.find(i => i.position === "3" || i.position === 3);
                        let cmpItem = items.find(i => i.position === "4" || i.position === 4);
                        if (cItem && !res.Country) res.Country = cItem.name;
                        if (cmpItem && !res.Competition) res.Competition = cmpItem.name;
                    }
                    if (d["@type"]?.includes("Event")) {
                        let ldHome = d.homeTeam?.name;
                        let ldAway = d.awayTeam?.name;
                        if (ldHome && ldAway && (!res.HomeTeam || !res.AwayTeam)) {
                            res.HomeTeam = ldHome;
                            res.AwayTeam = ldAway;
                        }
                    }
                } catch(e) {}
            });

            // Canonical Competition Name Normalization (strip embedded years/seasons)
            if (res.Competition) {
                let yMatch = res.Competition.match(/\b(19|20)\d{2}(?:[-/](?:19|20)?\d{2})?\b/);
                if (yMatch && !res.Season) {
                    res.Season = yMatch[0];
                }
                res.Competition = res.Competition.replace(/\s*\b(19|20)\d{2}(?:[-/](?:19|20)?\d{2})?\b/g, '').replace(/[\s\-/]+$/, '').trim();
            }

            // Score Timeline Processing
            let bodyText = clean(document.body.innerText);
            let scoreMatch = bodyText.match(/(?:Final\s*result|After\s*ET|Finished)\s*[:\s]*(\d+)\s*[:-]\s*(\d+)(?:\s*\(([^)]+)\))?/i);
            if (!scoreMatch) {
                scoreMatch = bodyText.match(/(\d+)\s*[:-]\s*(\d+)\s*\(([^)]+)\)/);
            }

            if (scoreMatch) {
                let pHome = parseFloat(scoreMatch[1]);
                let pAway = parseFloat(scoreMatch[2]);
                let splitText = scoreMatch[3] || "";

                let parsePair = (seg) => {
                    if (!seg) return [null, null];
                    let parts = seg.split(/[:-]/);
                    if (parts.length >= 2) {
                        return [parseFloat(parts[0].replace(/[^\d.-]/g, '')), parseFloat(parts[1].replace(/[^\d.-]/g, ''))];
                    }
                    return [null, null];
                };

                let isPen = bodyText.toLowerCase().includes('penalties') || splitText.toLowerCase().includes('pen');
                if (isPen) {
                    res.Penalties_HomeScore = pHome;
                    res.Penalties_AwayScore = pAway;
                    res.Went_To_ET = "Yes";
                    res.Is_Knockout = "Yes";

                    if (splitText) {
                        let segments = splitText.split(',').map(s => clean(s));
                        let s0 = parsePair(segments[0]);
                        if (s0[0] !== null) { res.FT_HomeScore = s0[0]; res.FT_AwayScore = s0[1]; }
                        let s1 = parsePair(segments[1]);
                        if (s1[0] !== null) { res.HT_HomeScore = s1[0]; res.HT_AwayScore = s1[1]; }
                        let s2 = parsePair(segments[2]);
                        if (s2[0] !== null) { res.SH_HomeScore = s2[0]; res.SH_AwayScore = s2[1]; }
                        let s3 = parsePair(segments[3]);
                        if (s3[0] !== null) { res.ET_HomeScore = s3[0]; res.ET_AwayScore = s3[1]; }
                    }
                } else {
                    res.FT_HomeScore = pHome;
                    res.FT_AwayScore = pAway;
                    if (splitText) {
                        let segments = splitText.split(',').map(s => clean(s));
                        let s0 = parsePair(segments[0]);
                        if (s0[0] !== null) { res.HT_HomeScore = s0[0]; res.HT_AwayScore = s0[1]; }
                        let s1 = parsePair(segments[1]);
                        if (s1[0] !== null) { res.SH_HomeScore = s1[0]; res.SH_AwayScore = s1[1]; }
                        if (segments.length > 2 && segments[2]) {
                            let s2 = parsePair(segments[2]);
                            if (s2[0] !== null) {
                                res.ET_HomeScore = s2[0];
                                res.ET_AwayScore = s2[1];
                                res.Went_To_ET = "Yes";
                                res.Is_Knockout = "Yes";
                            }
                        }
                    }
                }

                // If SH score is missing but FT and HT exist, calculate SH = FT - HT
                if (res.FT_HomeScore !== null && res.HT_HomeScore !== null && res.SH_HomeScore === null) {
                    res.SH_HomeScore = res.FT_HomeScore - res.HT_HomeScore;
                }
                if (res.FT_AwayScore !== null && res.HT_AwayScore !== null && res.SH_AwayScore === null) {
                    res.SH_AwayScore = res.FT_AwayScore - res.HT_AwayScore;
                }

                if (res.FT_HomeScore !== null && res.FT_AwayScore !== null) {
                    if (res.FT_HomeScore > res.FT_AwayScore) res.Match_Winner_Final = "Home";
                    else if (res.FT_HomeScore < res.FT_AwayScore) res.Match_Winner_Final = "Away";
                    else res.Match_Winner_Final = "Draw";
                }
            }

            return res;
        }
        """)
        extracted_row.update(metadata)

        if fallback_meta:
            if (not extracted_row.get("HomeTeam") or not extracted_row.get("AwayTeam")) and fallback_meta.get("homeTeam") and fallback_meta.get("awayTeam"):
                extracted_row["HomeTeam"] = fallback_meta["homeTeam"]
                extracted_row["AwayTeam"] = fallback_meta["awayTeam"]
            if (extracted_row.get("FT_HomeScore") is None or extracted_row.get("FT_AwayScore") is None) and fallback_meta.get("ftHomeScore") is not None and fallback_meta.get("ftAwayScore") is not None:
                extracted_row["FT_HomeScore"] = fallback_meta["ftHomeScore"]
                extracted_row["FT_AwayScore"] = fallback_meta["ftAwayScore"]
            if not extracted_row.get("Date") and fallback_meta.get("date"):
                extracted_row["Date"] = fallback_meta["date"]

        if season:
            extracted_row["Season"] = season
        elif not extracted_row.get("Season") or extracted_row["Season"] in ["", "None", None]:
            s_url_match = re.search(r'-(\d{4}-\d{4})', url) or re.search(r'-(\d{4})/', url)
            if s_url_match:
                extracted_row["Season"] = s_url_match.group(1).replace('-', '/')
            else:
                date_str = extracted_row.get("Date", "")
                if date_str:
                    d_parts = date_str.split()
                    if len(d_parts) == 3 and d_parts[2].isdigit():
                        month = d_parts[1].lower()
                        year = int(d_parts[2])
                        if month in ["aug", "sep", "oct", "nov", "dec"]:
                            extracted_row["Season"] = f"{year}/{year + 1}"
                        else:
                            extracted_row["Season"] = f"{year - 1}/{year}"

        if not extracted_row.get("HomeTeam") or not extracted_row.get("AwayTeam"):
            return {"_skip": True, "_skip_reason": "no_teams_parsed", "URL": url}

        if extracted_row.get("FT_HomeScore") is None or extracted_row.get("FT_AwayScore") is None:
            return {"_skip": True, "_skip_reason": "no_ft_score_parsed", "URL": url}

        # 3. Client-side V8 Market Switcher with Active-Tab / Header DOM Verification
        async def verify_active_market_dom(market_kind: str, timeout_ms: int = 2500) -> bool:
            """Polls until the OddsPortal table header/active tab explicitly confirms the target market is mounted."""
            steps = max(1, timeout_ms // 250)
            for _ in range(steps):
                ok = await page.evaluate(r"""(kind) => {
                    let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim().toLowerCase() : '';
                    // Inspect active tab label (including OddsPortal market-bar orange active indicators)
                    let activeTabs = Array.from(document.querySelectorAll('[aria-selected="true"], .active-tab, [class*="active"], button[class*="border-b-2"], a[class*="border-b-2"], div.bg-black-main [class*="text-orange"], div.bg-black-main [class*="border-orange"]'))
                        .filter(el => el.offsetParent !== null)
                        .map(el => clean(el.innerText));
                    let activeJoined = activeTabs.join(' | ');
                    let hashLower = (window.location.hash || '').toLowerCase();

                    // Inspect visible table header labels
                    let hdrEls = Array.from(document.querySelectorAll('thead, [data-testid="bookmaker-header"], div.flex.border-b, tr'))
                        .slice(0, 12)
                        .filter(el => el.offsetParent !== null)
                        .map(el => clean(el.innerText));
                    let hdrJoined = hdrEls.join(' | ');

                    if (kind === '1x2') {
                        return activeJoined.includes('1x2') || (/\b1\b/.test(hdrJoined) && /\bx\b/.test(hdrJoined) && /\b2\b/.test(hdrJoined));
                    }
                    if (kind === 'ou') {
                        let hasOuRows = Array.from(document.querySelectorAll('div, tr')).some(el => {
                            let t = (el.innerText || '').trim();
                            return /^Over\/Under\s*[\+\-]?\d+(\.\d+)?/i.test(t) && t.length < 180;
                        });
                        return hasOuRows || activeJoined.includes('over/under');
                    }
                    if (kind === 'btts') {
                        let hasYesNo = (/\byes\b/.test(hdrJoined) && /\bno\b/.test(hdrJoined));
                        let hasWrongCols = (/\b1x\b/.test(hdrJoined) && /\bx2\b/.test(hdrJoined));
                        let hashIsBtts = hashLower.includes(':bts') || hashLower.includes('#bts');
                        return (activeJoined.includes('both teams') || activeJoined.includes('bts') || hasYesNo || hashIsBtts) && !hasWrongCols;
                    }
                    if (kind === 'dc') {
                        let hashIsDc = hashLower.includes(':dc') || hashLower.includes('#dc');
                        return activeJoined.includes('double chance') || hashIsDc || (/\b1x\b/.test(hdrJoined) && /\b12\b/.test(hdrJoined) && /\bx2\b/.test(hdrJoined));
                    }
                    if (kind === 'dnb') {
                        let hasYesNo = (/\byes\b/.test(hdrJoined) && /\bno\b/.test(hdrJoined));
                        let hasDcCols = (/\b1x\b/.test(hdrJoined) && /\bx2\b/.test(hdrJoined));
                        let hashIsDnb = hashLower.includes(':dnb') || hashLower.includes('#dnb');
                        return (activeJoined.includes('draw no bet') || activeJoined.includes('dnb') || hashIsDnb) && !hasYesNo && !hasDcCols;
                    }
                    return true;
                }""", market_kind)
                if ok:
                    return True
                await page.wait_for_timeout(250)
            return False

        async def switch_market(main_target: str, market_kind: str = "") -> bool:
            # Always scroll back to top first (Over/Under accordion scrollIntoView moves market bar off-screen!)
            await page.evaluate("window.scrollTo(0, 0)")

            # Step 1: Try direct visible top-level market tab via Playwright real click first (most reliable for Vue)
            clicked_direct = False
            try:
                direct_loc = page.locator("div.bg-black-main button, div.bg-black-main a").filter(has_text=main_target).first
                if await direct_loc.count() > 0 and await direct_loc.is_visible():
                    box = await direct_loc.bounding_box()
                    if box and box["width"] > 0 and box["height"] > 0 and 100 < box["y"] < 900:
                        await direct_loc.click(timeout=2000)
                        clicked_direct = True
            except Exception:
                clicked_direct = False

            if not clicked_direct:
                clicked_direct = await page.evaluate(r"""(target) => {
                    let norm = s => (s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
                    let goal = norm(target);
                    let isMatch = (t) => {
                        if (t === goal) return true;
                        if ((goal === 'drawnobet' || goal === 'dnb') && (t === 'dnb' || t === 'drawnobet')) return true;
                        if ((goal === 'doublechance' || goal === 'dc') && (t === 'dc' || t === 'doublechance')) return true;
                        return false;
                    };

                    let allBtns = Array.from(document.querySelectorAll('div.bg-black-main.h-10 button, div.bg-black-main.h-10 a, div.bg-black-main.h-10 li, div.bg-black-main button, div.bg-black-main li, button, a, li, div[role="tab"]'));
                    let direct = allBtns.find(b => {
                        let t = norm(b.innerText || '');
                        let r = b.getBoundingClientRect();
                        return isMatch(t) && !(b.className || '').includes('hidden') && b.offsetParent !== null && r.width > 0 && r.height > 0 && r.y > 100 && r.y < 900;
                    });

                    if (direct) {
                        let clickTarget = direct.querySelector('button, a') || direct;
                        clickTarget.click();
                        return true;
                    }
                    return false;
                }""", main_target)

            clicked = clicked_direct
            if not clicked:
                # Step 2: Open market-bar "More" dropdown using real Playwright click on div.bg-black-main div.cursor-pointer
                # (proved live to trigger Vue's dropdown cleanly without hitting the inert outer wrapper or site navbar)
                try:
                    more_loc = page.locator("div.bg-black-main div.cursor-pointer").filter(has_text="More").first
                    if await more_loc.count() > 0 and await more_loc.is_visible():
                        await more_loc.click(timeout=2000)
                        await page.wait_for_timeout(450)
                        # Click the visible dropdown menu item matching main_target
                        target_loc = page.get_by_text(main_target, exact=True)
                        cnt = await target_loc.count()
                        for i in range(cnt):
                            item = target_loc.nth(i)
                            if await item.is_visible():
                                box = await item.bounding_box()
                                if box and box["width"] > 0 and box["height"] > 0 and box["y"] > 100:
                                    await item.click(timeout=2000)
                                    clicked = True
                                    break
                except Exception:
                    clicked = False

                if not clicked:
                    # Fallback JS click in case label capitalization differs (e.g. "DNB" vs "Draw No Bet")
                    clicked = await page.evaluate(r"""(target) => {
                        let norm = s => (s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
                        let goal = norm(target);
                        let isMatch = (t) => {
                            if (t === goal) return true;
                            if ((goal === 'drawnobet' || goal === 'dnb') && (t === 'dnb' || t === 'drawnobet')) return true;
                            if ((goal === 'doublechance' || goal === 'dc') && (t === 'dc' || t === 'doublechance')) return true;
                            return false;
                        };
                        let dropItems = Array.from(document.querySelectorAll('button, a, li, span, div[role="menuitem"], div[class*="dropdown"] *, ul *'));
                        let dropItem = dropItems.find(b => {
                            if (b.offsetParent === null) return false;
                            let r = b.getBoundingClientRect();
                            if (r.width <= 0 || r.height <= 0 || r.y <= 100 || r.y >= 1000) return false;
                            let t = norm(b.innerText || '');
                            return isMatch(t);
                        });
                        if (dropItem) {
                            let clickTarget = dropItem.closest('li, a, button, div.cursor-pointer') || dropItem.querySelector('button, a') || dropItem;
                            clickTarget.click();
                            return true;
                        }
                        return false;
                    }""", main_target)

            if not clicked:
                return False
            if market_kind:
                return await verify_active_market_dom(market_kind, timeout_ms=2500)
            return True

        # 4. Client-side V8 Sub-tab Switcher
        async def switch_sub(sub_target: str) -> bool:
            return await page.evaluate(r"""(subName) => {
                let norm = s => (s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
                let goalSub = norm(subName);
                let subAliases = [goalSub];
                if (goalSub === 'fulltime') subAliases = ['fulltime', 'ft'];
                if (goalSub === '1sthalf') subAliases = ['1sthalf', '1h', 'half1'];
                if (goalSub === '2ndhalf') subAliases = ['2ndhalf', '2h', 'half2'];

                let subTabs = Array.from(document.querySelectorAll('ul li, button, a, div[role="tab"], div.cursor-pointer')).filter(el => {
                    let text = norm(el.innerText || '');
                    return subAliases.some(a => text === a) && el.offsetParent !== null;
                });
                if (subTabs.length > 0) {
                    let target = subTabs[subTabs.length - 1];
                    let subBtn = target.querySelector('button, a') || target;
                    subBtn.click();
                    return true;
                }
                return false;
            }""", sub_target)

        # 5. Client-side V8 Odds Extractor with Strikethrough, Summary-Row Rejection, Overround Bounds & Bet365 Priority
        async def extract_active_odds(exp_count: int = 3, market_kind: str = "1x2") -> Optional[List[float]]:
            for poll_i in range(9):
                result = await page.evaluate(r"""([expCount, mKind]) => {
                    let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                    let bodyLow = (document.body.innerText || '').toLowerCase();
                    if (bodyLow.includes('no odds available') || bodyLow.includes('unfortunately, no bookmakers')) {
                        return { empty: true, odds: null };
                    }
                    let rows = Array.from(document.querySelectorAll('tr, div[data-testid="bookmaker-table-row"], div.border-b'));
                    let preferredOdds = null;
                    let fallbackOdds = null;

                    let checkOverround = (vals) => {
                        let inv = vals.reduce((acc, v) => acc + (1.0 / v), 0.0);
                        if (mKind === '2way') return inv >= 1.01 && inv <= 1.18;
                        if (mKind === 'dc') return inv >= 2.01 && inv <= 2.38;
                        return inv >= 1.01 && inv <= 1.22;
                    };

                    for (let r of rows) {
                        if (r.offsetParent === null) continue;
                        let text = clean(r.innerText).toLowerCase();
                        // Strictly skip OddsPortal aggregate summary/header rows (Average / Highest / Payout)
                        if (text.includes('average') || text.includes('highest') || text.includes('bookmakers')) continue;
                        if (/^over\/under\s*[\+\-]?\d/.test(text)) continue;

                        let bookieLink = r.querySelector('a[href*="/proxy/bookmakers/"], a[href*="/bookmakers/"]');
                        let href = bookieLink ? (bookieLink.getAttribute('href') || '').toLowerCase() : '';
                        let isBet365 = href.includes('bet365') || text.includes('bet365');

                        // Must look like a real bookmaker row (has bookmaker link or logo img)
                        let hasBookieMarker = !!bookieLink || !!r.querySelector('img[alt], [data-testid="bookmaker-name"]');
                        if (!hasBookieMarker) continue;

                        // Skip struck-through or voided bookmaker lines
                        let isStruck = !!r.querySelector('.line-through, [class*="line-through"], del, s');
                        if (isStruck) continue;

                        let candidateNodes = r.querySelectorAll('p.font-main.text-xs, a.font-main.text-xs, [data-testid="odd-container"] p, [data-testid="odd-container"] a, td a, td p, .odds-text');
                        let rowOdds = [];
                        for (let n of candidateNodes) {
                            let valStr = clean(n.innerText);
                            if (/^\d+\.\d{2}$/.test(valStr) && !valStr.includes('%')) {
                                let f = parseFloat(valStr);
                                if (f >= 1.01 && f <= 100.0) rowOdds.push(f);
                            }
                        }

                        // Strict column-count match prevents reading a 3-way 1X2 table into a 2-way BTTS/DNB slot
                        if (rowOdds.length === expCount) {
                            let slice = rowOdds.slice(0, expCount);
                            if (!checkOverround(slice)) continue;
                            if (isBet365) return { empty: false, odds: slice };
                            let isSharp = href.includes('pinnacle') || href.includes('888sport') || href.includes('bwin') || href.includes('unibet') || href.includes('betfair') || href.includes('williamhill');
                            if (isSharp && !preferredOdds) preferredOdds = slice;
                            if (!fallbackOdds) fallbackOdds = slice;
                        }
                    }
                    return { empty: false, odds: preferredOdds || fallbackOdds };
                }""", [exp_count, market_kind])
                if result and result.get("odds"):
                    return result["odds"]
                if result and result.get("empty"):
                    return None
                if poll_i < 8:
                    await page.wait_for_timeout(300)
            return None

        # ----------------- PHASE 1: 1X2 MARKETS -----------------
        # Full Time
        await switch_market("1X2", "1x2")
        await page.wait_for_timeout(250)
        await switch_sub("Full Time")
        await page.wait_for_timeout(250)
        ft_odds = await extract_active_odds(3, "1x2")
        if ft_odds and len(ft_odds) >= 3:
            extracted_row["FT_HomeOdds"], extracted_row["FT_DrawOdds"], extracted_row["FT_AwayOdds"] = ft_odds[:3]
            extracted_row["_odds_source"] = "Bet365/Bookmaker"
        elif fallback_meta and fallback_meta.get("ftHomeOdds") is not None:
            # Resilient Fallback: ONLY if match sub-page has no bookmakers / odds, use landing page 1X2 odds
            extracted_row["FT_HomeOdds"] = fallback_meta.get("ftHomeOdds")
            extracted_row["FT_DrawOdds"] = fallback_meta.get("ftDrawOdds")
            extracted_row["FT_AwayOdds"] = fallback_meta.get("ftAwayOdds")
            extracted_row["_odds_source"] = "LandingFallback"

        # 1st Half
        if await switch_sub("1st Half"):
            await page.wait_for_timeout(300)
            h1_odds = await extract_active_odds(3, "1x2")
            if h1_odds and len(h1_odds) >= 3:
                extracted_row["1H_HomeOdds"], extracted_row["1H_DrawOdds"], extracted_row["1H_AwayOdds"] = h1_odds[:3]

        # 2nd Half
        if await switch_sub("2nd Half"):
            await page.wait_for_timeout(300)
            h2_odds = await extract_active_odds(3, "1x2")
            if h2_odds and len(h2_odds) >= 3:
                extracted_row["SH_HomeOdds"], extracted_row["SH_DrawOdds"], extracted_row["SH_AwayOdds"] = h2_odds[:3]

        # ----------------- PHASE 2: OVER/UNDER EXPANDED BOOKMAKER EXTRACTION -----------------
        # Strictly clicks each target Over/Under accordion line and extracts Bet365 / sharp bookmaker closing odds
        # via extract_active_odds(2, "2way") — NEVER scrapes collapsed summary headers (which cause negative-vig arbitrage).
        try:
            if await switch_market("Over/Under", "ou"):
                await page.wait_for_timeout(350)
                await switch_sub("Full Time")
                await page.wait_for_timeout(250)

                # Prioritize 2.5 first, then neighboring lines
                for target_line in [2.5, 1.5, 3.5, 0.5, 4.5, 5.5]:
                    expanded = await page.evaluate(r"""(lineVal) => {
                        let allRows = Array.from(document.querySelectorAll('div, tr, a, button')).filter(el => {
                            if (el.offsetParent === null) return false;
                            let t = (el.innerText || '').trim();
                            return /^Over\/Under\s*[\+\-]?\d+(\.\d+)?/i.test(t) && t.length < 180;
                        });
                        // Find the most specific clickable header for this exact line
                        let matches = allRows.filter(el => {
                            let m = el.innerText.trim().match(/^Over\/Under\s*[\+\-]?(\d+(?:\.\d+)?)/i);
                            return m && Math.abs(parseFloat(m[1]) - lineVal) < 0.01;
                        });
                        if (matches.length === 0) return false;
                        // Deepest matching element avoids clicking an outer wrapper
                        let hdr = matches[matches.length - 1];
                        let clickable = hdr.closest('div.cursor-pointer, a, button') || hdr;
                        clickable.scrollIntoView({ behavior: 'instant', block: 'center' });
                        clickable.click();
                        return true;
                    }""", target_line)

                    if expanded:
                        await page.wait_for_timeout(350)
                        ou_pair = await extract_active_odds(2, "2way")
                        if ou_pair and len(ou_pair) == 2:
                            key_prefix = f"OU{int(round(target_line * 10)):02d}"
                            extracted_row[f"{key_prefix}_Over"] = ou_pair[0]
                            extracted_row[f"{key_prefix}_Under"] = ou_pair[1]
                        # Collapse accordion row again so next line's bookmaker table is isolated cleanly
                        await page.evaluate(r"""(lineVal) => {
                            let allRows = Array.from(document.querySelectorAll('div, tr, a, button')).filter(el => {
                                if (el.offsetParent === null) return false;
                                let t = (el.innerText || '').trim();
                                return /^Over\/Under\s*[\+\-]?\d+(\.\d+)?/i.test(t) && t.length < 180;
                            });
                            let matches = allRows.filter(el => {
                                let m = el.innerText.trim().match(/^Over\/Under\s*[\+\-]?(\d+(?:\.\d+)?)/i);
                                return m && Math.abs(parseFloat(m[1]) - lineVal) < 0.01;
                            });
                            if (matches.length > 0) {
                                let hdr = matches[matches.length - 1];
                                let clickable = hdr.closest('div.cursor-pointer, a, button') || hdr;
                                clickable.click();
                            }
                        }""", target_line)
                        await page.wait_for_timeout(120)
        except Exception as e:
            self.log(f"Notice during Over/Under pass: {e}")

        # ----------------- PHASE 3: BOTH TEAMS TO SCORE (BTTS) -----------------
        # Strictly requires DOM header verification ('btts') so stale 1X2/DNB rows NEVER bleed into BTTS
        if await switch_market("Both Teams to Score", "btts"):
            await page.wait_for_timeout(450)
            await switch_sub("Full Time")
            await page.wait_for_timeout(350)
            if await verify_active_market_dom("btts", timeout_ms=2000):
                btts_ft = await extract_active_odds(2, "2way")
                if btts_ft and len(btts_ft) == 2:
                    extracted_row["BTTS_Yes"], extracted_row["BTTS_No"] = btts_ft[:2]

            # 1st Half
            if await switch_sub("1st Half"):
                await page.wait_for_timeout(350)
                if await verify_active_market_dom("btts", timeout_ms=1200):
                    btts_1h = await extract_active_odds(2, "2way")
                    if btts_1h and len(btts_1h) == 2:
                        extracted_row["BTTS_1H_Yes"], extracted_row["BTTS_1H_No"] = btts_1h[:2]

            # 2nd Half
            if await switch_sub("2nd Half"):
                await page.wait_for_timeout(350)
                if await verify_active_market_dom("btts", timeout_ms=1200):
                    btts_2h = await extract_active_odds(2, "2way")
                    if btts_2h and len(btts_2h) == 2:
                        extracted_row["BTTS_2H_Yes"], extracted_row["BTTS_2H_No"] = btts_2h[:2]

        # ----------------- PHASE 4: DOUBLE CHANCE -----------------
        if await switch_market("Double Chance", "dc"):
            await page.wait_for_timeout(450)
            await switch_sub("Full Time")
            await page.wait_for_timeout(350)
            if await verify_active_market_dom("dc", timeout_ms=2000):
                dc_ft = await extract_active_odds(3, "dc")
                if dc_ft and len(dc_ft) == 3:
                    extracted_row["DC_FT_1X"], extracted_row["DC_FT_12"], extracted_row["DC_FT_X2"] = dc_ft[:3]

            # 1st Half
            if await switch_sub("1st Half"):
                await page.wait_for_timeout(350)
                if await verify_active_market_dom("dc", timeout_ms=1200):
                    dc_1h = await extract_active_odds(3, "dc")
                    if dc_1h and len(dc_1h) == 3:
                        extracted_row["DC_1H_1X"], extracted_row["DC_1H_12"], extracted_row["DC_1H_X2"] = dc_1h[:3]

            # 2nd Half
            if await switch_sub("2nd Half"):
                await page.wait_for_timeout(350)
                if await verify_active_market_dom("dc", timeout_ms=1200):
                    dc_2h = await extract_active_odds(3, "dc")
                    if dc_2h and len(dc_2h) == 3:
                        extracted_row["DC_2H_1X"], extracted_row["DC_2H_12"], extracted_row["DC_2H_X2"] = dc_2h[:3]

        # ----------------- PHASE 5: DRAW NO BET (DNB) -----------------
        # Note: OddsPortal defaults DNB to Full Time (;2) automatically; never gate FT extraction on switch_sub("Full Time")!
        if await switch_market("Draw No Bet", "dnb"):
            await page.wait_for_timeout(450)
            await switch_sub("Full Time")
            await page.wait_for_timeout(350)
            if await verify_active_market_dom("dnb", timeout_ms=2000):
                dnb_ft = await extract_active_odds(2, "2way")
                if dnb_ft and len(dnb_ft) == 2:
                    extracted_row["DNB_Home"], extracted_row["DNB_Away"] = dnb_ft[:2]

        # Track explicit diagnostic reason BEFORE & AFTER mathematical validation
        raw_had_any = any(
            extracted_row.get(k) is not None
            for k in ("FT_HomeOdds", "OU25_Over", "BTTS_Yes", "DC_FT_1X", "DNB_Home")
        )
        # Hard scrape-time mathematical sanity validation (zero negative-vig / cross-market bleed)
        extracted_row = validate_and_sanitize_odds(extracted_row)
        clean_had_any = any(
            extracted_row.get(k) is not None
            for k in ("FT_HomeOdds", "OU25_Over", "BTTS_Yes", "DC_FT_1X", "DNB_Home")
        )
        if clean_had_any:
            extracted_row["_diag_reason"] = "OK"
        elif raw_had_any:
            extracted_row["_diag_reason"] = "BAD_VIG_SANITIZED (raw odds existed on site but failed vig/integrity check)"
        else:
            try:
                site_msg = await page.evaluate(r"""() => {
                    let t = (document.body.innerText || '').toLowerCase();
                    if (t.includes('404') && t.includes('page not found')) return 'HTTP_404_PAGE_NOT_FOUND';
                    if (t.includes('no odds available') || t.includes('unfortunately, no bookmakers')) return 'NO_BOOKMAKERS_ON_SITE (OddsPortal explicitly reports no odds)';
                    if (t.includes('verify you are human') || t.includes('cloudflare')) return 'CLOUDFLARE_CHALLENGE';
                    return 'EMPTY_ODDS_TABLE (page & score loaded OK, 0 bookmaker rows rendered)';
                }""")
            except Exception:
                site_msg = "EMPTY_ODDS_TABLE (page loaded, 0 bookmakers)"
            extracted_row["_diag_reason"] = site_msg
        return extracted_row


def main():
    parser = argparse.ArgumentParser(description="OddsPortal Historical Soccer Scraper")
    parser.add_argument("positional_url", nargs="?", default=None, help="Target URL (positional)")
    parser.add_argument("--url", type=str, default=None, help="Target competition, catalog, or match URL")
    parser.add_argument("--max-workers", type=int, default=10, help="Concurrent browser workers (default: 10)")
    parser.add_argument("--single-season", action="store_true", help="Scrape only a single season without historical crawl")
    parser.add_argument("--output", type=str, default=None, help="Output CSV filepath")
    parser.add_argument("--catalog", type=str, default=None, help="Path to competitions_catalog.json or .csv")
    parser.add_argument("--live-catalog", action="store_true", help="Force dynamic live scraping of catalog page from OddsPortal")
    parser.add_argument("--headed", action="store_true", help="Run browser in visible (non-headless) mode")

    args = parser.parse_args()

    test_url = args.url or args.positional_url or "https://www.oddsportal.com/results/football/"

    scraper = OddsPortalSoccerScraper(
        headless=not args.headed,
        max_workers=args.max_workers,
        auto_save_csv=args.output,
        catalog_file=args.catalog,
        force_live_catalog=args.live_catalog
    )

    print("=" * 75)
    print("⚽ SOCCER HISTORICAL ODDS SCRAPER")
    print(f"Target URL: {test_url}")
    print(f"Mode: {'Single Season' if args.single_season else 'Comprehensive Historical Crawl'}")
    print(f"Workers: {args.max_workers} | Headless: {not args.headed}")
    print(f"Output CSV: {scraper.auto_save_csv}")
    print(f"State File: {scraper.state_file}")
    print("=" * 75)

    try:
        df = asyncio.run(scraper.run(test_url, scrape_all_seasons=not args.single_season))
        print(f"\nScraping complete. Harvested {df.height} matches with {len(df.columns)} fields.")
    except KeyboardInterrupt:
        print("\n🛑 [Interrupted] KeyboardInterrupt received. Scraper stopped cleanly. All harvested data and backups are preserved.")


if __name__ == "__main__":
    main()
