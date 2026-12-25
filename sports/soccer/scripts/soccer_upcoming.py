"""
Soccer / Football Upcoming Odds & Fixtures Scraper
==================================================
High-performance, league-agnostic scraping engine for upcoming soccer matches
from OddsPortal across dynamic dates (Today, Tomorrow, Day After Tomorrow, etc.).

Features:
- Global/League-agnostic overview harvesting directly from OddsPortal daily feeds.
- Dynamic date navigation via interactive DOM next-day toggle button (`aria-label="Next day"`).
- Strict filter for UPCOMING fixtures only (excludes Finished, Live, In-Play, or Postponed games).
- Direct single-match deep extraction support via `--url <match_url>`.
- Extracts Country, Competition, Match Time, Home Team, Away Team, and FT 1X2 Odds.
- Bookmaker Priority: Bet365 (1st) -> Cloudbet (2nd) -> First available valid bookmaker.
- Comprehensive deep market splits:
  * 1H, 2H, and FT 1X2 Outcome Lines
  * Full Over/Under Matrix (0.5, 1.5, 2.5, 3.5, 4.5, 5.5 goals)
  * Both Teams to Score (BTTS: FT, 1H, 2H)
  * Double Chance (FT, 1H, 2H)
  * Draw No Bet (DNB: FT)
- Real-time incremental CSV checkpointing to `sports/soccer/data/soccer_upcoming.csv`.
- Ad-blocking & popunder tab termination adhering to OddsPortal scraper engineering rules.
"""

import asyncio
import os
import sys
import re
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Set
import polars as pl
from playwright.async_api import async_playwright, Page, BrowserContext
from playwright_stealth import Stealth

# Ensure UTF-8 console output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
SOCCER_DIR = SCRIPT_DIR.parent
DATA_DIR = SOCCER_DIR / "data"
DEFAULT_OUTPUT_CSV = DATA_DIR / "soccer_upcoming.csv"

HEADERS = [
    # Core Identifiers & Tournament State
    "Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam", "Match_Status", "URL",
    "Is_Knockout", "Went_To_ET", "Match_Winner_Final",

    # Granular Score Progression Timeline (Blank for upcoming)
    "FT_HomeScore", "FT_AwayScore",
    "HT_HomeScore", "HT_AwayScore",
    "SH_HomeScore", "SH_AwayScore",
    "ET_HomeScore", "ET_AwayScore",
    "Penalties_HomeScore", "Penalties_AwayScore",
    
    # 1X2 Outcome Lines (Bet365 -> Cloudbet -> First Available)
    "FT_HomeOdds", "FT_DrawOdds", "FT_AwayOdds",
    "1H_HomeOdds", "1H_DrawOdds", "1H_AwayOdds",
    "SH_HomeOdds", "SH_DrawOdds", "SH_AwayOdds",  
    
    # Total Goals Over/Under Split Matrix (0.5 to 5.5)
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


def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [SoccerUpcoming] {msg}", flush=True)


def clean_team_name(name: str) -> str:
    if not name:
        return ""
    s = re.sub(r'^(?:Postponed|Delayed|Cancelled|Canceled)\s+', '', name, flags=re.I)
    s = re.sub(r'\s+(?:Postponed|Delayed|Cancelled|Canceled)$', '', s, flags=re.I)
    s = re.sub(r'\s+\d+\.\d{2}.*$', '', s)
    return s.strip()


class SoccerUpcomingScraper:
    def __init__(
        self,
        days: int = 3,
        headless: bool = True,
        deep_scrape: bool = True,
        concurrency: int = 6,
        output_csv: Optional[Path] = None
    ):
        self.days = max(1, days)
        self.headless = headless
        self.deep_scrape = deep_scrape
        self.concurrency = concurrency
        self.output_csv = Path(output_csv).resolve() if output_csv else DEFAULT_OUTPUT_CSV
        self.global_pause_event = asyncio.Event()
        self.global_pause_event.set()

    def setup_popunder_killer(self, context: BrowserContext):
        """Rule 4: Ad-blocking and casino popunder tab killer."""
        async def on_new_page(new_page: Page):
            try:
                await asyncio.sleep(0.5)
                url = new_page.url or ""
                if url != "about:blank" and "oddsportal.com" not in url.lower():
                    log(f"Intercepted & closed pop-under tab: {url}")
                    await new_page.close()
            except Exception:
                pass

        context.on("page", lambda p: asyncio.create_task(on_new_page(p)))

    async def accept_cookies(self, page: Page):
        try:
            accept_btn = page.locator('#onetrust-accept-btn-handler, button:has-text("I Accept"), .accept-choices').first
            if await accept_btn.count() > 0:
                await accept_btn.click(timeout=1500)
        except Exception:
            pass

    async def setup_nextgames_429_guard(self, page: Page):
        """Transparently retries OddsPortal ajax-nextgames pagination on HTTP 429 or socket hiccups."""
        self._ajax_completed = 0
        self._ajax_in_flight = 0

        async def handle_nextgames(route):
            self._ajax_in_flight += 1
            url = route.request.url
            short_u = url.split("proxy/")[-1][:72]
            resp = None
            try:
                for attempt in range(6):
                    try:
                        resp = await route.fetch(timeout=25000)
                        if resp.status != 429:
                            self._ajax_completed += 1
                            if attempt > 0:
                                log(f"  [429 Backoff] Recovered on try {attempt + 1} -> {short_u}")
                            await route.fulfill(response=resp)
                            return
                        wait_s = 5.0 * (attempt + 1)
                        log(f"  [429 Backoff] Rate-limited on {short_u} -> waiting {wait_s:.0f}s (try {attempt + 2}/6)...")
                        await asyncio.sleep(wait_s)
                    except Exception as exc:
                        wait_s = 3.0 * (attempt + 1)
                        log(f"  [Ajax Retry] Transient fetch error ({type(exc).__name__}) on {short_u} -> waiting {wait_s:.0f}s...")
                        await asyncio.sleep(wait_s)
                if resp is not None:
                    await route.fulfill(response=resp)
                else:
                    await route.continue_()
            except Exception:
                try:
                    await route.continue_()
                except Exception:
                    pass
            finally:
                self._ajax_in_flight = max(0, self._ajax_in_flight - 1)

        await page.route("**/proxy/ajax-nextgames/**", handle_nextgames)

    async def extract_day_overview_matches(self, page: Page, date_obj: datetime) -> Dict[str, Any]:
        """Harvests all upcoming matches for the active day displayed on the overview page."""
        for _ in range(5):
            try:
                await page.wait_for_selector('a[href*="/football/"]', timeout=2000)
                break
            except Exception:
                await page.wait_for_timeout(500)

        # Allow OddsPortal's client-side timezone swap (e.g. UTC+2 -> local TZ page=1) to settle before scrolling
        await page.wait_for_timeout(2500)
        while getattr(self, "_ajax_in_flight", 0) > 0:
            await page.wait_for_timeout(400)

        # Full-universe progressive scroll-and-hydrate loop:
        # Never stop early mid-page or while an ajax-nextgames 429-backoff retry is in flight;
        # scroll to true document bottom and nudge IntersectionObserver until all pages hydrate.
        seen_urls_step = 0
        bottom_stagnant = 0
        prev_ajax = getattr(self, "_ajax_completed", 0)

        for step in range(300):
            while getattr(self, "_ajax_in_flight", 0) > 0:
                await page.wait_for_timeout(500)
                bottom_stagnant = 0

            await page.evaluate("window.scrollBy(0, 1000)")
            await page.wait_for_timeout(550)

            while getattr(self, "_ajax_in_flight", 0) > 0:
                await page.wait_for_timeout(500)
                bottom_stagnant = 0

            cur_ajax = getattr(self, "_ajax_completed", 0)
            if cur_ajax > prev_ajax:
                prev_ajax = cur_ajax
                bottom_stagnant = 0
                await page.wait_for_timeout(1200)

            state = await page.evaluate(r"""() => {
                let matchLinks = Array.from(document.querySelectorAll('a[href*="/football/"]')).filter(a => {
                    let l = a.href;
                    let isH2HMatch = l.includes('/h2h/') && /\/#[a-zA-Z0-9]{6,12}$/.test(l);
                    let isDirectMatch = !l.includes('/h2h/') && /-[a-zA-Z0-9]{8}\/?(?:#.*)?$/.test(l);
                    return (isH2HMatch || isDirectMatch) &&
                           !l.includes('/results/') && !l.includes('/standings/') && !l.includes('/outrights/');
                });
                return {
                    count: matchLinks.length,
                    y: window.scrollY,
                    ih: window.innerHeight,
                    sh: document.body.scrollHeight
                };
            }""")

            current_count = state["count"]
            at_bottom = (state["y"] + state["ih"]) >= (state["sh"] - 140)

            if current_count > seen_urls_step:
                seen_urls_step = current_count
                bottom_stagnant = 0
            elif at_bottom:
                if getattr(self, "_ajax_in_flight", 0) > 0:
                    continue
                bottom_stagnant += 1
                # Nudge IntersectionObserver by scrolling slightly up then back to bottom
                await page.evaluate("window.scrollTo(0, Math.max(0, document.body.scrollHeight - 700))")
                await page.wait_for_timeout(350)
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(1800 if bottom_stagnant == 1 else 2500)
                while getattr(self, "_ajax_in_flight", 0) > 0:
                    await page.wait_for_timeout(500)
                    bottom_stagnant = 0
                recheck = await page.evaluate(r"""() => {
                    let matchLinks = Array.from(document.querySelectorAll('a[href*="/football/"]')).filter(a => {
                        let l = a.href;
                        let isH2HMatch = l.includes('/h2h/') && /\/#[a-zA-Z0-9]{6,12}$/.test(l);
                        let isDirectMatch = !l.includes('/h2h/') && /-[a-zA-Z0-9]{8}\/?(?:#.*)?$/.test(l);
                        return (isH2HMatch || isDirectMatch) &&
                               !l.includes('/results/') && !l.includes('/standings/') && !l.includes('/outrights/');
                    });
                    return { count: matchLinks.length, sh: document.body.scrollHeight };
                }""")
                cur_ajax = getattr(self, "_ajax_completed", 0)
                if cur_ajax > prev_ajax or recheck["count"] > seen_urls_step or recheck["sh"] > state["sh"] + 50:
                    prev_ajax = cur_ajax
                    seen_urls_step = max(seen_urls_step, recheck["count"])
                    bottom_stagnant = 0
                elif bottom_stagnant >= 3:
                    break

        await page.evaluate("window.scrollTo(0, 0)")
        await page.wait_for_timeout(350)

        raw_data = await page.evaluate(r"""() => {
            let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
            
            let allHeaders = Array.from(document.querySelectorAll('div[class*="bg-gray-med_light"]'));
            let matchLinks = Array.from(document.querySelectorAll('a[href*="/football/"]')).filter(a => {
                let l = a.href;
                let isH2HMatch = l.includes('/h2h/') && /\/#[a-zA-Z0-9]{6,12}$/.test(l);
                let isDirectMatch = !l.includes('/h2h/') && /-[a-zA-Z0-9]{8}\/?(?:#.*)?$/.test(l);
                return (isH2HMatch || isDirectMatch) && 
                       !l.includes('/results/') && !l.includes('/standings/') && !l.includes('/outrights/');
            });

            let results = [];
            let seen = new Set();

            for (let a of matchLinks) {
                let href = a.href.split('?')[0];
                if (seen.has(href)) continue;
                seen.add(href);

                let row = a.closest('div.flex.w-full, div[data-testid], tr, div[class*="border"]') || a.parentElement;
                if (!row) continue;

                let rowText = clean(row.innerText);
                if (/\b(Finished|After\s*ET|After\s*Pen|Postp\.|Canc\.)\b/i.test(rowText)) continue;
                if (/\b(Live|HT|\d+'\b)/i.test(rowText) && !rowText.includes(" - ")) continue;

                let headerText = '';
                let preceding = allHeaders.filter(h => (h.compareDocumentPosition(row) & Node.DOCUMENT_POSITION_FOLLOWING));
                if (preceding.length > 0) {
                    headerText = clean(preceding[preceding.length - 1].innerText);
                }

                let odds = [];
                let oddsElements = Array.from(row.querySelectorAll('p.font-main.text-xs, [data-testid="odd-container"] p, .odds-text, p, span'));
                for (let el of oddsElements) {
                    let v = clean(el.innerText);
                    if (/^\d+\.\d{2}$/.test(v) && !v.includes('%')) {
                        let f = parseFloat(v);
                        if (f >= 1.01 && f <= 100.0 && !odds.includes(f)) {
                            odds.push(f);
                        }
                    }
                }

                results.push({
                    url: href,
                    rowText: rowText,
                    linkText: clean(a.innerText),
                    headerText: headerText,
                    odds: odds
                });
            }

            let nextBtn = document.querySelector('a[aria-label="Next day"]');
            let nextHref = nextBtn ? nextBtn.getAttribute('href') : null;
            let dateSpan = document.querySelector('div.relative.shrink-0 span.whitespace-nowrap');
            let activeLabel = dateSpan ? clean(dateSpan.innerText) : '';

            return {
                activeLabel: activeLabel,
                nextHref: nextHref,
                items: results
            };
        }""")

        date_str = date_obj.strftime("%d %b %Y")
        season_str = f"{date_obj.year}/{date_obj.year + 1}" if date_obj.month >= 7 else f"{date_obj.year - 1}/{date_obj.year}"
        formatted_rows = []

        for item in raw_data["items"]:
            url = item["url"]
            row_text = item["rowText"]
            header_text = item["headerText"]
            odds = item["odds"]

            country = ""
            comp = ""
            if "Football /" in header_text:
                parts = [p.strip() for p in header_text.split("/") if p.strip()]
                if len(parts) >= 3 and parts[0].lower() == "football":
                    country = parts[1]
                    comp = parts[2]
                elif len(parts) >= 2:
                    country = parts[1]

            m_time = re.search(r'\b(\d{2}:\d{2})\b', row_text)
            match_time = m_time.group(1) if m_time else "Upcoming"

            s_clean = re.sub(r'\b\d{2}:\d{2}\b', '', row_text).strip()
            teams = s_clean.split(' - ')
            h_team = ""
            a_team = ""
            if len(teams) >= 2:
                h_team = clean_team_name(teams[0])
                a_part = teams[1].strip()
                a_team = clean_team_name(re.split(r'\s+\d+\.\d{2}', a_part)[0])
            elif item["linkText"] and " - " in item["linkText"]:
                pts = item["linkText"].split(" - ")
                h_team = clean_team_name(pts[0])
                a_team = clean_team_name(pts[1])

            row = {h: None for h in HEADERS}
            row.update({
                "Date": date_str,
                "Time": match_time,
                "Country": country,
                "Competition": comp,
                "Season": season_str,
                "HomeTeam": h_team,
                "AwayTeam": a_team,
                "Match_Status": "Upcoming",
                "URL": url,
                "Is_Knockout": "No",
                "Went_To_ET": "No",
                "FT_HomeOdds": odds[0] if len(odds) >= 1 else None,
                "FT_DrawOdds": odds[1] if len(odds) >= 2 else None,
                "FT_AwayOdds": odds[2] if len(odds) >= 3 else None
            })

            if h_team and a_team:
                formatted_rows.append(row)

        return {
            "date_label": raw_data["activeLabel"],
            "next_href": raw_data["nextHref"],
            "rows": formatted_rows
        }

    async def scrape_match_deep_markets(self, context: BrowserContext, row: Dict[str, Any]) -> Dict[str, Any]:
        """Scrapes comprehensive market splits with Bet365 -> Cloudbet -> First Available bookmaker priority."""
        url = row["URL"]
        page = await context.new_page()
        await Stealth().apply_stealth_async(page)

        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(2500)
            await self.accept_cookies(page)

            # Metadata extraction
            meta = await page.evaluate(r"""() => {
                let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                let res = { HomeTeam: '', AwayTeam: '', Country: '', Competition: '', Date: '', Time: '' };

                document.querySelectorAll('script[type="application/ld+json"]').forEach(s => {
                    try {
                        let d = JSON.parse(s.textContent);
                        if (d["@type"]?.includes("Event")) {
                            res.HomeTeam = d.homeTeam?.name || '';
                            res.AwayTeam = d.awayTeam?.name || '';
                            if (d.startDate) {
                                let m = d.startDate.match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/);
                                if (m) {
                                    let months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
                                    let dayNum = ("0" + parseInt(m[3])).slice(-2);
                                    res.Date = dayNum + " " + months[parseInt(m[2])-1] + " " + m[1];
                                    res.Time = m[4] + ":" + m[5];
                                }
                            }
                        }
                        if (d["@type"] === "BreadcrumbList" && d.itemListElement) {
                            let items = d.itemListElement;
                            let cItem = items.find(i => i.position === 3 || i.position === "3");
                            let lItem = items.find(i => i.position === 4 || i.position === "4");
                            if (cItem) res.Country = cItem.name;
                            if (lItem) res.Competition = lItem.name;
                        }
                    } catch(e) {}
                });

                if (!res.Country) {
                    let a2 = document.querySelector('a[data-testid="2"]');
                    if (a2) res.Country = clean(a2.innerText);
                }
                if (!res.Competition) {
                    let a3 = document.querySelector('a[data-testid="3"]');
                    if (a3) res.Competition = clean(a3.innerText);
                }

                let h1 = document.querySelector('h1');
                if (h1 && (!res.HomeTeam || !res.AwayTeam)) {
                    let t = clean(h1.innerText);
                    let pts = t.includes(' vs ') ? t.split(' vs ') : t.split(' - ');
                    if (pts.length >= 2) {
                        res.HomeTeam = pts[0].trim();
                        res.AwayTeam = pts[1].replace(/\s*(Odds|Scores|H2H|-).*$/i, '').trim();
                    }
                }

                return res;
            }""")

            if meta.get("HomeTeam") and not row["HomeTeam"]: row["HomeTeam"] = clean_team_name(meta["HomeTeam"])
            if meta.get("AwayTeam") and not row["AwayTeam"]: row["AwayTeam"] = clean_team_name(meta["AwayTeam"])
            if meta.get("Country") and not row["Country"]: row["Country"] = meta["Country"]
            if meta.get("Competition") and not row["Competition"]: row["Competition"] = meta["Competition"]
            if meta.get("Date"): row["Date"] = meta["Date"]
            if meta.get("Time"): row["Time"] = meta["Time"]

            # Helper: Switch Market Tab
            async def switch_market(target: str) -> bool:
                # 1. Reset Scroll and Anchor to Top
                await page.evaluate("window.scrollTo(0, 0);")
                await page.wait_for_timeout(200)

                # Dropdown markets (e.g. Draw No Bet)
                if target in ["Draw No Bet", "European Handicap", "Correct Score"]:
                    try:
                        more = page.locator('div[class*="cursor-pointer"]:has-text("More"), div.shrink-0:has-text("More")').last
                        await more.click(timeout=2500)
                        await page.wait_for_timeout(350)
                        drop_btn = page.get_by_role("button", name=target).first
                        await drop_btn.click(timeout=3000)
                        await page.wait_for_timeout(500)
                        return True
                    except Exception:
                        return False

                # Direct top bar market buttons with auto-wait
                try:
                    btn = page.get_by_role("button", name=target).first
                    await btn.click(timeout=3000)
                    await page.wait_for_timeout(500)
                    return True
                except Exception:
                    pass

                return False

            # Helper: Switch Sub-tab
            async def switch_sub(sub_name: str) -> bool:
                await page.evaluate("window.scrollTo(0, 0);")
                await page.wait_for_timeout(200)

                try:
                    btn = page.get_by_role("button", name=sub_name).first
                    if await btn.count() > 0 and await btn.is_visible():
                        await btn.click(timeout=2000)
                        await page.wait_for_timeout(500)
                        return True
                except Exception:
                    pass

                return False

            # Helper: Extract Odds with Bet365 -> Cloudbet -> First Available Priority
            async def extract_active_odds(exp_count: int = 2) -> Optional[List[float]]:
                for _ in range(3):
                    odds = await page.evaluate(r"""(cnt) => {
                        let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                        let rows = Array.from(document.querySelectorAll('tr, div[data-testid="bookmaker-table-row"]')).filter(r => {
                            let a = r.querySelector('a[href*="/proxy/bookmakers/"], a[href*="/bookmakers/"]');
                            let isHistory = clean(r.innerText).includes('Previous Matches') || clean(r.innerText).includes('H2H Results') || clean(r.innerText).includes('Highest Odds');
                            return !!a && !isHistory;
                        });
                        
                        let bet365Odds = null;
                        let cloudbetOdds = null;
                        let fallbackOdds = null;

                        for (let r of rows) {
                            let isStruck = !!r.querySelector('.line-through, [class*="line-through"], del, s, .opacity-40');
                            if (isStruck) continue;

                            let text = clean(r.innerText).toLowerCase();
                            let bookieLink = r.querySelector('a[href*="/proxy/bookmakers/"], a[href*="/bookmakers/"]');
                            let href = bookieLink ? bookieLink.getAttribute('href').toLowerCase() : '';
                            
                            let isBet365 = text.includes('bet365') || href.includes('bet365');
                            let isCloudbet = text.includes('cloudbet') || href.includes('cloudbet');

                            let nums = [];
                            let matches = clean(r.innerText).match(/\b\d+\.\d{2}\b/g) || [];
                            for (let m of matches) {
                                let f = parseFloat(m);
                                if (f >= 1.01 && f <= 100.0) nums.push(f);
                            }

                            if (nums.length >= cnt) {
                                let slice = nums.slice(0, cnt);
                                if (isBet365 && !bet365Odds) bet365Odds = slice;
                                if (isCloudbet && !cloudbetOdds) cloudbetOdds = slice;
                                if (!fallbackOdds) fallbackOdds = slice;
                            }
                        }
                        return bet365Odds || cloudbetOdds || fallbackOdds;
                    }""", exp_count)
                    if odds: return odds
                    await page.wait_for_timeout(350)
                return None

            # Helper: Extract all Over/Under Goal Lines (0.5 to 5.5) cleanly from consensus table
            async def extract_all_ou_lines() -> Dict[str, List[float]]:
                for _ in range(3):
                    res = await page.evaluate(r"""() => {
                        let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                        let rows = Array.from(document.querySelectorAll('tr')).filter(el => {
                            let t = clean(el.innerText);
                            return t.startsWith('Over/Under +') && t.includes('%');
                        });
                        let result = {};
                        for (let r of rows) {
                            let txt = clean(r.innerText);
                            let m = txt.match(/Over\/Under\s*\+(\d+(?:\.\d+)?)\s+\d+\s+(\d+\.\d{2})\s+(\d+\.\d{2})/i);
                            if (m) {
                                result[m[1]] = [parseFloat(m[2]), parseFloat(m[3])];
                            }
                        }
                        return result;
                    }""")
                    if res:
                        return res
                    await page.wait_for_timeout(400)
                return {}

            # 1. 1X2 Outcome Lines (FT, 1H, 2H)
            await switch_market("1X2")
            await page.wait_for_timeout(500)
            await switch_sub("Full Time")
            await page.wait_for_timeout(500)
            ft_odds = await extract_active_odds(3)
            if ft_odds:
                row["FT_HomeOdds"], row["FT_DrawOdds"], row["FT_AwayOdds"] = ft_odds[:3]

            if await switch_sub("1st Half"):
                await page.wait_for_timeout(500)
                h1_odds = await extract_active_odds(3)
                if h1_odds:
                    row["1H_HomeOdds"], row["1H_DrawOdds"], row["1H_AwayOdds"] = h1_odds[:3]

            if await switch_sub("2nd Half"):
                await page.wait_for_timeout(500)
                h2_odds = await extract_active_odds(3)
                if h2_odds:
                    row["SH_HomeOdds"], row["SH_DrawOdds"], row["SH_AwayOdds"] = h2_odds[:3]

            # 2. Over/Under Splits Matrix (0.5 to 5.5 goals cleanly extracted from consensus table)
            if await switch_market("Over/Under"):
                await switch_sub("Full Time")
                await page.wait_for_timeout(800)
                ou_dict = await extract_all_ou_lines()
                target_lines = ["0.5", "1.5", "2.5", "3.5", "4.5", "5.5"]
                for line_str in target_lines:
                    if line_str in ou_dict:
                        pair = ou_dict[line_str]
                        key_prefix = f"OU{int(float(line_str) * 10):02d}"
                        row[f"{key_prefix}_Over"] = pair[0]
                        row[f"{key_prefix}_Under"] = pair[1]

            # 3. Both Teams to Score (BTTS: FT, 1H, 2H)
            if await switch_market("Both Teams to Score"):
                await page.wait_for_timeout(800)
                btts_ft = await extract_active_odds(2)
                if btts_ft:
                    row["BTTS_Yes"], row["BTTS_No"] = btts_ft[:2]

                if await switch_sub("1st Half"):
                    await page.wait_for_timeout(600)
                    btts_1h = await extract_active_odds(2)
                    if btts_1h:
                        row["BTTS_1H_Yes"], row["BTTS_1H_No"] = btts_1h[:2]

                if await switch_sub("2nd Half"):
                    await page.wait_for_timeout(600)
                    btts_2h = await extract_active_odds(2)
                    if btts_2h:
                        row["BTTS_2H_Yes"], row["BTTS_2H_No"] = btts_2h[:2]

            # 4. Double Chance (FT, 1H, 2H)
            if await switch_market("Double Chance"):
                await page.wait_for_timeout(800)
                dc_ft = await extract_active_odds(3)
                if dc_ft:
                    row["DC_FT_1X"], row["DC_FT_12"], row["DC_FT_X2"] = dc_ft[:3]

                if await switch_sub("1st Half"):
                    await page.wait_for_timeout(600)
                    dc_1h = await extract_active_odds(3)
                    if dc_1h:
                        row["DC_1H_1X"], row["DC_1H_12"], row["DC_1H_X2"] = dc_1h[:3]

                if await switch_sub("2nd Half"):
                    await page.wait_for_timeout(600)
                    dc_2h = await extract_active_odds(3)
                    if dc_2h:
                        row["DC_2H_1X"], row["DC_2H_12"], row["DC_2H_X2"] = dc_2h[:3]

            # 5. Draw No Bet (DNB)
            if await switch_market("Draw No Bet"):
                await page.wait_for_timeout(800)
                dnb_ft = await extract_active_odds(2)
                if dnb_ft:
                    row["DNB_Home"], row["DNB_Away"] = dnb_ft[:2]

            return row
        except Exception as e:
            log(f"Notice during deep market pass ({url}): {e}")
            return row
        finally:
            await page.close()

    async def scrape_single_match(self, match_url: str) -> pl.DataFrame:
        """Entrypoint for scraping a single target match URL directly."""
        log("=" * 80)
        log("SOCCER UPCOMING SINGLE-MATCH DEEP SCRAPER")
        log(f"Target URL: {match_url}")
        log(f"Output CSV: {self.output_csv}")
        log("=" * 80)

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
            self.setup_popunder_killer(context)

            row = {h: None for h in HEADERS}
            row.update({
                "Date": datetime.now().strftime("%d %b %Y"),
                "Match_Status": "Upcoming",
                "URL": match_url,
                "Is_Knockout": "No",
                "Went_To_ET": "No"
            })

            log("Extracting match metadata and comprehensive betting splits...")
            scraped_row = await self.scrape_match_deep_markets(context, row)
            await browser.close()

            schema = {
                h: pl.Utf8 if h in [
                    "Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam",
                    "Match_Status", "URL", "Match_Winner_Final", "Is_Knockout", "Went_To_ET"
                ] else pl.Float64 for h in HEADERS
            }
            df = pl.DataFrame([scraped_row], schema=schema)
            self.save_to_csv([scraped_row], preview=True)
            return df

    def save_to_csv(self, rows: List[Dict[str, Any]], preview: bool = True):
        if not rows:
            log("No matches to save.")
            return

        schema = {
            h: pl.Utf8 if h in [
                "Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam",
                "Match_Status", "URL", "Match_Winner_Final", "Is_Knockout", "Went_To_ET"
            ] else pl.Float64 for h in HEADERS
        }

        df = pl.DataFrame(rows, schema=schema)
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)

        saved = False
        import time
        for attempt in range(5):
            try:
                tmp_csv = str(self.output_csv) + ".tmp"
                df.write_csv(tmp_csv)
                os.replace(tmp_csv, self.output_csv)
                saved = True
                break
            except Exception:
                time.sleep(0.4)
        if not saved:
            try:
                df.write_csv(self.output_csv)
                saved = True
            except Exception:
                alt_path = self.output_csv.parent / f"{self.output_csv.stem}_live.csv"
                try:
                    df.write_csv(alt_path)
                    log(f"Notice: Main CSV is locked by another program. Checkpoint saved to: {alt_path}")
                except Exception as e:
                    log(f"Notice: Could not write CSV checkpoint: {e}")

        log(f"Checkpoint saved: {df.height} upcoming matches -> {self.output_csv}")

        if preview:
            print("\n" + "=" * 90)
            print("EXTRACTED UPCOMING MATCH SUMMARY")
            print("=" * 90)
            for r in rows:
                print(f"  Match:       {r.get('HomeTeam')} vs {r.get('AwayTeam')}")
                print(f"  Event:       {r.get('Country')} - {r.get('Competition')} ({r.get('Date')} {r.get('Time')})")
                print(f"  Status:      {r.get('Match_Status')}")
                print(f"  1X2 (FT):    Home={r.get('FT_HomeOdds')} | Draw={r.get('FT_DrawOdds')} | Away={r.get('FT_AwayOdds')}")
                print(f"  O/U Matrix:  0.5[{r.get('OU05_Over')}/{r.get('OU05_Under')}] 1.5[{r.get('OU15_Over')}/{r.get('OU15_Under')}] 2.5[{r.get('OU25_Over')}/{r.get('OU25_Under')}] 3.5[{r.get('OU35_Over')}/{r.get('OU35_Under')}] 4.5[{r.get('OU45_Over')}/{r.get('OU45_Under')}] 5.5[{r.get('OU55_Over')}/{r.get('OU55_Under')}]")
                print(f"  BTTS (FT):   Yes={r.get('BTTS_Yes')} | No={r.get('BTTS_No')}")
                print(f"  URL:         {r.get('URL')}")
                print("-" * 90)
            print("=" * 90 + "\n")

    async def run(self) -> pl.DataFrame:
        log("=" * 80)
        log("SOCCER UPCOMING FIXTURES & ODDS SCRAPER")
        log(f"Days to crawl: {self.days} | Deep market scrape: {self.deep_scrape} | Workers: {self.concurrency}")
        log(f"Output CSV: {self.output_csv}")
        log("=" * 80)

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
            self.setup_popunder_killer(context)

            page = await context.new_page()
            await Stealth().apply_stealth_async(page)
            await self.setup_nextgames_429_guard(page)

            base_url = "https://www.oddsportal.com/football/"
            log(f"Navigating to day 1 landing page: {base_url}...")
            
            loaded = False
            for attempt in range(3):
                try:
                    resp = await page.goto(base_url, wait_until="domcontentloaded", timeout=35000)
                    await page.wait_for_timeout(3000)
                    await self.accept_cookies(page)
                    loaded = True
                    break
                except Exception as e:
                    log(f"Attempt {attempt+1} navigation notice: {e}")
                    await asyncio.sleep(2)

            if not loaded:
                log("Failed to load initial page. Exiting.")
                await browser.close()
                return pl.DataFrame()

            all_harvested_rows: List[Dict[str, Any]] = []
            seen_urls: Set[str] = set()

            current_date_obj = datetime.now()

            # Dynamic date targets: Day 1: '/', Day 2: '/tomorrow/', Day 3+: '/YYYY-MM-DD/'
            day_urls = [
                (current_date_obj, "https://www.oddsportal.com/football/"),
                (current_date_obj + timedelta(days=1), "https://www.oddsportal.com/football/tomorrow/"),
            ]
            for d in range(2, self.days):
                d_obj = current_date_obj + timedelta(days=d)
                day_urls.append((d_obj, f"https://www.oddsportal.com/football/{d_obj.strftime('%Y-%m-%d')}/"))

            for day_idx, (target_date, target_url) in enumerate(day_urls):
                log(f"\n[Day {day_idx + 1}/{self.days}] Navigating to {target_url} ({target_date.strftime('%d %b %Y')})...")

                if day_idx > 0:
                    try:
                        await page.goto(target_url, wait_until="domcontentloaded", timeout=35000)
                        await page.wait_for_timeout(3000)
                        await self.accept_cookies(page)
                    except Exception as e:
                        log(f"Notice navigating to {target_url}: {e}")

                day_res = await self.extract_day_overview_matches(page, target_date)
                active_label = day_res["date_label"]
                new_day_rows = [r for r in day_res["rows"] if r["URL"] not in seen_urls]

                for r in new_day_rows:
                    seen_urls.add(r["URL"])
                all_harvested_rows.extend(new_day_rows)

                log(f"  -> Extracted {len(new_day_rows)} new upcoming matches (Label: '{active_label}'). Total so far: {len(all_harvested_rows)}")

                self.save_to_csv(all_harvested_rows, preview=False)

            await page.close()

            if self.deep_scrape and all_harvested_rows:
                total_to_deep = len(all_harvested_rows)
                log("\n" + "=" * 80)
                log(f"STARTING DEEP MARKET EXTRACTION FOR {total_to_deep} MATCHES (Concurrency={self.concurrency})")
                log("=" * 80)

                sem = asyncio.Semaphore(self.concurrency)
                completed_deep = 0

                async def deep_worker(idx: int, match_row: Dict[str, Any]):
                    nonlocal completed_deep
                    async with sem:
                        await asyncio.sleep(0.2)
                        await self.scrape_match_deep_markets(context, match_row)
                        completed_deep += 1
                        if completed_deep % 10 == 0 or completed_deep == total_to_deep:
                            log(f"  [{completed_deep}/{total_to_deep}] Deep market extraction progress... (Saved to CSV)")
                            self.save_to_csv(all_harvested_rows, preview=False)

                tasks = [asyncio.create_task(deep_worker(i, r)) for i, r in enumerate(all_harvested_rows)]
                await asyncio.gather(*tasks, return_exceptions=True)

            await browser.close()

            self.save_to_csv(all_harvested_rows, preview=True)
            schema = {
                h: pl.Utf8 if h in [
                    "Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam",
                    "Match_Status", "URL", "Match_Winner_Final", "Is_Knockout", "Went_To_ET"
                ] else pl.Float64 for h in HEADERS
            }
            return pl.DataFrame(all_harvested_rows, schema=schema) if all_harvested_rows else pl.DataFrame([], schema=schema)


def main():
    parser = argparse.ArgumentParser(description="OddsPortal Upcoming Soccer Scraper")
    parser.add_argument("--url", "-u", type=str, default=None, help="Target specific match URL to scrape directly")
    parser.add_argument("--days", "-d", type=int, default=3, help="Number of upcoming days to crawl (default: 3)")
    parser.add_argument("--output", "-o", type=str, default=None, help=f"Output CSV path (default: {DEFAULT_OUTPUT_CSV})")
    parser.add_argument("--no-deep", action="store_true", help="Disable deep match market crawling (overview only)")
    parser.add_argument("--concurrency", "-c", type=int, default=8, help="Concurrent workers for deep market scraping (default: 8)")
    parser.add_argument("--headed", action="store_true", help="Run browser in visible mode")

    args = parser.parse_args()

    scraper = SoccerUpcomingScraper(
        days=args.days,
        headless=not args.headed,
        deep_scrape=not args.no_deep,
        concurrency=args.concurrency,
        output_csv=Path(args.output) if args.output else None
    )

    if args.url:
        asyncio.run(scraper.scrape_single_match(args.url))
    else:
        asyncio.run(scraper.run())


if __name__ == "__main__":
    main()
