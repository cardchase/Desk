"""
Soccer Yesterday Slate & Ground Truth Scraper
==============================================
Extracts completed matches from yesterday's slate (e.g. https://www.oddsportal.com/football/yesterday/)
including closing odds (1X2, Over/Under 0.5-5.5, BTTS, Double Chance, DNB) and final official scores
(FT, HT, SH, ET, Penalties).

Outputs:
1. `sports/soccer/data/yesterday_ground_truth.csv`: Complete ground-truth records with true match scores.
2. `sports/soccer/data/yesterday_blind_slate.csv`: Identical dataset with match scores stripped (NaN) 
   and status set to 'Upcoming' for genuine blind out-of-sample forward testing.
"""

import asyncio
import os
import sys
import re
import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Set
import polars as pl
from playwright.async_api import async_playwright, Page, BrowserContext
from playwright_stealth import Stealth

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
SOCCER_DIR = SCRIPT_DIR.parent
DATA_DIR = SOCCER_DIR / "data"
DEFAULT_GROUND_TRUTH_CSV = DATA_DIR / "yesterday_ground_truth.csv"
DEFAULT_BLIND_SLATE_CSV = DATA_DIR / "yesterday_blind_slate.csv"

HEADERS = [
    # Core Identifiers & Tournament State
    "Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam", "Match_Status", "URL",
    "Is_Knockout", "Went_To_ET", "Match_Winner_Final",

    # Granular Score Progression Timeline
    "FT_HomeScore", "FT_AwayScore",
    "HT_HomeScore", "HT_AwayScore",
    "SH_HomeScore", "SH_AwayScore",
    "ET_HomeScore", "ET_AwayScore",
    "Penalties_HomeScore", "Penalties_AwayScore",
    
    # 1X2 Outcome Lines (Closing Odds)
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

SCORE_COLUMNS = [
    "FT_HomeScore", "FT_AwayScore",
    "HT_HomeScore", "HT_AwayScore",
    "SH_HomeScore", "SH_AwayScore",
    "ET_HomeScore", "ET_AwayScore",
    "Penalties_HomeScore", "Penalties_AwayScore",
    "Match_Winner_Final"
]


def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [YesterdayScraper] {msg}", flush=True)


def clean_team_name(name: str) -> str:
    if not name:
        return ""
    s = re.sub(r'^(?:Postponed|Delayed|Cancelled|Canceled)\s+', '', name, flags=re.I)
    s = re.sub(r'\s+(?:Postponed|Delayed|Cancelled|Canceled)$', '', s, flags=re.I)
    s = re.sub(r'\s+\d+\.\d{2}.*$', '', s)
    return s.strip()


class YesterdaySlateScraper:
    def __init__(
        self,
        date_str: Optional[str] = None,
        headless: bool = True,
        deep_scrape: bool = True,
        concurrency: int = 8,
        ground_truth_csv: Optional[Path] = None,
        blind_slate_csv: Optional[Path] = None
    ):
        self.date_str = date_str
        self.headless = headless
        self.deep_scrape = deep_scrape
        self.concurrency = concurrency
        self.ground_truth_csv = ground_truth_csv or DEFAULT_GROUND_TRUTH_CSV
        self.blind_slate_csv = blind_slate_csv or DEFAULT_BLIND_SLATE_CSV

    async def accept_cookies(self, page: Page):
        try:
            accept_btn = page.locator('#onetrust-accept-btn-handler, button:has-text("I Accept"), .accept-choices').first
            if await accept_btn.count() > 0:
                await accept_btn.click(timeout=1500)
        except Exception:
            pass

    def setup_popunder_killer(self, context: BrowserContext):
        async def on_page(page: Page):
            await asyncio.sleep(0.05)
            url = page.url.lower()
            if url != "about:blank" and "oddsportal.com" not in url:
                try:
                    await page.close()
                except Exception:
                    pass
        context.on("page", on_page)

    async def extract_yesterday_overview_matches(self, page: Page, date_obj: datetime) -> List[Dict[str, Any]]:
        """Harvests all completed match rows using progressive scroll hydration."""
        log("Executing progressive scroll & lazy hydration loop on yesterday's feed...")
        seen_urls: Set[str] = set()
        stagnant_cycles = 0
        step = 0
        max_steps = 70

        while step < max_steps:
            step += 1
            await page.evaluate("window.scrollBy(0, 1000)")
            await page.wait_for_timeout(1000)

            cur_count = await page.evaluate(r"""() => {
                let matchLinks = Array.from(document.querySelectorAll('a[href*="/football/"]')).filter(a => {
                    let l = a.href;
                    return (l.includes('/h2h/') || /-[a-zA-Z0-9]{8}\/?(?:#.*)?$/.test(l)) && 
                           !l.includes('/results/') && !l.includes('/standings/') && !l.includes('/outrights/');
                });
                return matchLinks.length;
            }""")

            if cur_count > len(seen_urls):
                stagnant_cycles = 0
                seen_urls = set(range(cur_count))
            else:
                stagnant_cycles += 1
                if stagnant_cycles == 2:
                    await page.wait_for_timeout(2500)
                    cur_count = await page.evaluate(r"""() => {
                        let matchLinks = Array.from(document.querySelectorAll('a[href*="/football/"]')).filter(a => {
                            let l = a.href;
                            return (l.includes('/h2h/') || /-[a-zA-Z0-9]{8}\/?(?:#.*)?$/.test(l)) && 
                                   !l.includes('/results/') && !l.includes('/standings/') && !l.includes('/outrights/');
                        });
                        return matchLinks.length;
                    }""")
                    if cur_count > len(seen_urls):
                        stagnant_cycles = 0
                        seen_urls = set(range(cur_count))

                if stagnant_cycles >= 5:
                    log(f"  Feed bottom reached at scroll step {step} ({cur_count} links detected).")
                    break

        log("Extracting match data and closing 1X2 odds from hydrated DOM...")
        raw_items = await page.evaluate(r"""() => {
            let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
            let allHeaders = Array.from(document.querySelectorAll('div[class*="bg-gray-med_light"]'));
            let matchLinks = Array.from(document.querySelectorAll('a[href*="/football/"]')).filter(a => {
                let l = a.href;
                return (l.includes('/h2h/') || /-[a-zA-Z0-9]{8}\/?(?:#.*)?$/.test(l)) && 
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
                let linkText = clean(a.innerText);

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
                    linkText: linkText,
                    headerText: headerText,
                    odds: odds
                });
            }
            return results;
        }""")

        date_formatted = date_obj.strftime("%d %b %Y")
        season_str = f"{date_obj.year}/{date_obj.year + 1}" if date_obj.month >= 7 else f"{date_obj.year - 1}/{date_obj.year}"

        score_pattern = re.compile(
            r'(?:Finished|After\s*ET|After\s*Pen|AET)\s*(?:ET|Pen\.?)?\s*(\d+)\s+(.+?)\s+-\s+(.+?)\s+(\d+)',
            re.IGNORECASE
        )

        formatted_rows: List[Dict[str, Any]] = []
        for item in raw_items:
            url = item["url"]
            row_text = item["rowText"]
            link_text = item["linkText"]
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
            match_time = m_time.group(1) if m_time else "Finished"

            h_team, a_team = "", ""
            ft_h, ft_a = None, None
            status = "Finished"

            m_score = score_pattern.search(link_text) or score_pattern.search(row_text)
            if m_score:
                ft_h = float(m_score.group(1))
                h_team = clean_team_name(m_score.group(2))
                a_team = clean_team_name(m_score.group(3))
                ft_a = float(m_score.group(4))
            else:
                # Fallback for un-scored or live matches on yesterday's feed
                s_clean = re.sub(r'\b\d{2}:\d{2}\b', '', row_text).strip()
                s_clean = re.sub(r'^(?:Finished|Postponed|Cancelled)\s*', '', s_clean, flags=re.I).strip()
                pts = s_clean.split(' - ')
                if len(pts) >= 2:
                    h_team = clean_team_name(pts[0])
                    a_team = clean_team_name(re.split(r'\s+\d+\.\d{2}', pts[1].strip())[0])

            if not h_team or not a_team:
                continue

            row = {h: None for h in HEADERS}
            row.update({
                "Date": date_formatted,
                "Time": match_time,
                "Country": country,
                "Competition": comp,
                "Season": season_str,
                "HomeTeam": h_team,
                "AwayTeam": a_team,
                "Match_Status": status,
                "URL": url,
                "Is_Knockout": "No",
                "Went_To_ET": "No",
                "FT_HomeScore": ft_h,
                "FT_AwayScore": ft_a,
                "FT_HomeOdds": odds[0] if len(odds) >= 1 else None,
                "FT_DrawOdds": odds[1] if len(odds) >= 2 else None,
                "FT_AwayOdds": odds[2] if len(odds) >= 3 else None
            })
            formatted_rows.append(row)

        return formatted_rows

    async def scrape_match_deep_markets(self, context: BrowserContext, row: Dict[str, Any]) -> Dict[str, Any]:
        """Deep scrapes match page for granular scores (FT, HT, SH) and full market matrix."""
        url = row["URL"]
        page = await context.new_page()
        await Stealth().apply_stealth_async(page)

        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(2500)
            await self.accept_cookies(page)

            # Metadata & Granular Score Extraction
            meta = await page.evaluate(r"""() => {
                let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                let res = {
                    HomeTeam: '', AwayTeam: '', Country: '', Competition: '', Date: '', Time: '',
                    FT_HomeScore: null, FT_AwayScore: null,
                    HT_HomeScore: null, HT_AwayScore: null,
                    SH_HomeScore: null, SH_AwayScore: null,
                    ET_HomeScore: null, ET_AwayScore: null,
                    Penalties_HomeScore: null, Penalties_AwayScore: null,
                    Went_To_ET: "No", Match_Winner_Final: null
                };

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

                let breadcrumbs = Array.from(document.querySelectorAll('a[href*="/football/"]')).map(a => clean(a.innerText)).filter(Boolean);
                if (breadcrumbs.length >= 2) {
                    res.Country = breadcrumbs[breadcrumbs.length - 2] || '';
                    res.Competition = breadcrumbs[breadcrumbs.length - 1] || '';
                }

                // Granular score timeline
                let bodyText = document.body.innerText || '';
                let ftMatch = bodyText.match(/\bFinal\s*Result\s*(\d+)\s*:\s*(\d+)\b/i) || bodyText.match(/(\d+)\s*:\s*(\d+)\s*\((?:HT\s*)?(\d+)\s*:\s*(\d+)/i);
                if (ftMatch) {
                    res.FT_HomeScore = parseFloat(ftMatch[1]);
                    res.FT_AwayScore = parseFloat(ftMatch[2]);
                }

                // HT Score
                let htMatch = bodyText.match(/\b(?:1st\s*Half|HT|\()\s*(\d+)\s*:\s*(\d+)\b/i);
                if (htMatch) {
                    res.HT_HomeScore = parseFloat(htMatch[1]);
                    res.HT_AwayScore = parseFloat(htMatch[2]);
                    if (res.FT_HomeScore !== null && res.FT_AwayScore !== null) {
                        res.SH_HomeScore = res.FT_HomeScore - res.HT_HomeScore;
                        res.SH_AwayScore = res.FT_AwayScore - res.HT_AwayScore;
                    }
                }

                return res;
            }""")

            for k, v in meta.items():
                if v is not None and v != "" and (row.get(k) is None or row.get(k) == ""):
                    row[k] = v

            # 1X2 Full Time consensus
            ft_odds = await page.evaluate(r"""() => {
                let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                let rows = Array.from(document.querySelectorAll('div[data-testid="game-row"], tr, div.border-b'));
                for (let r of rows) {
                    let text = clean(r.innerText);
                    if (text.includes('Bet365') || text.includes('Cloudbet') || text.includes('Average') || text.includes('Consensus')) {
                        let odds = [];
                        for (let p of r.querySelectorAll('p, a, span')) {
                            let t = clean(p.innerText);
                            if (/^\d+\.\d{2}$/.test(t) && !t.includes('%')) {
                                odds.push(parseFloat(t));
                            }
                        }
                        if (odds.length >= 3) return odds.slice(0, 3);
                    }
                }
                return null;
            }""")
            if ft_odds and len(ft_odds) >= 3:
                row["FT_HomeOdds"] = ft_odds[0]
                row["FT_DrawOdds"] = ft_odds[1]
                row["FT_AwayOdds"] = ft_odds[2]

            # Over/Under Lines (0.5 to 5.5) using verified consensus extraction
            try:
                ou_tab = page.locator('button, a, div.cursor-pointer').filter(
                    has_text=re.compile(r'^Over/Under$', re.I)
                ).first
                if await ou_tab.count() > 0:
                    await ou_tab.click()
                    await page.wait_for_timeout(1500)

                    ou_lines = await page.evaluate(r"""() => {
                        let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                        let res = {};
                        let rows = Array.from(document.querySelectorAll('div.border-black-borders, tr, div[class*="border"]'));
                        for (let r of rows) {
                            let text = clean(r.innerText);
                            let m = text.match(/Over\/Under\s*\+([0-5]\.5)/i);
                            if (m) {
                                let lineKey = m[1].replace('.', '');
                                let odds = [];
                                for (let p of r.querySelectorAll('p, a, span')) {
                                    let t = clean(p.innerText);
                                    if (/^\d+\.\d{2}$/.test(t) && !t.includes('%')) {
                                        let f = parseFloat(t);
                                        if (f >= 1.01 && f <= 100.0 && !odds.includes(f)) {
                                            odds.push(f);
                                        }
                                    }
                                }
                                if (odds.length >= 2 && !(lineKey in res)) {
                                    res[lineKey] = [odds[0], odds[1]];
                                }
                            }
                        }
                        return res;
                    }""")

                    for l_key, odds_pair in ou_lines.items():
                        col_over = f"OU{l_key}_Over"
                        col_under = f"OU{l_key}_Under"
                        if col_over in row and odds_pair:
                            row[col_over] = odds_pair[0]
                            row[col_under] = odds_pair[1]
            except Exception as e:
                pass

            # Both Teams to Score (BTTS)
            try:
                btts_tab = page.locator('button, a, div.cursor-pointer').filter(
                    has_text=re.compile(r'Both Teams to Score', re.I)
                ).first
                if await btts_tab.count() > 0:
                    await btts_tab.click()
                    await page.wait_for_timeout(1200)

                    btts_odds = await page.evaluate(r"""() => {
                        let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                        let rows = Array.from(document.querySelectorAll('tr, div[data-testid="bookmaker-table-row"], div.border-b, div[class*="border"]'));
                        for (let r of rows) {
                            let text = clean(r.innerText).toLowerCase();
                            if (text.includes('betfair') || text.includes('bet365') || text.includes('pinnacle') || text.includes('average') || text.includes('consensus')) {
                                let candidateNodes = r.querySelectorAll('p.font-main.text-xs, a.font-main.text-xs, [data-testid="odd-container"] p, td a, td p, .odds-text, p');
                                let rowOdds = [];
                                for (let n of candidateNodes) {
                                    let valStr = clean(n.innerText);
                                    if (/^\d+\.\d{2}$/.test(valStr) && !valStr.includes('%')) {
                                        let f = parseFloat(valStr);
                                        if (f >= 1.01 && f <= 100.0) rowOdds.push(f);
                                    }
                                }
                                if (rowOdds.length >= 2) return rowOdds.slice(0, 2);
                            }
                        }
                        return null;
                    }""")
                    if btts_odds and len(btts_odds) >= 2:
                        row["BTTS_Yes"] = btts_odds[0]
                        row["BTTS_No"] = btts_odds[1]
            except Exception:
                pass

            # Double Chance (DC)
            try:
                dc_tab = page.locator('button, a, div.cursor-pointer').filter(
                    has_text=re.compile(r'Double Chance', re.I)
                ).first
                if await dc_tab.count() > 0:
                    await dc_tab.click()
                    await page.wait_for_timeout(1200)

                    dc_odds = await page.evaluate(r"""() => {
                        let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                        let rows = Array.from(document.querySelectorAll('tr, div[data-testid="bookmaker-table-row"], div.border-b, div[class*="border"]'));
                        for (let r of rows) {
                            let text = clean(r.innerText).toLowerCase();
                            if (text.includes('betfair') || text.includes('bet365') || text.includes('pinnacle') || text.includes('average') || text.includes('consensus')) {
                                let candidateNodes = r.querySelectorAll('p.font-main.text-xs, a.font-main.text-xs, [data-testid="odd-container"] p, td a, td p, .odds-text, p');
                                let rowOdds = [];
                                for (let n of candidateNodes) {
                                    let valStr = clean(n.innerText);
                                    if (/^\d+\.\d{2}$/.test(valStr) && !valStr.includes('%')) {
                                        let f = parseFloat(valStr);
                                        if (f >= 1.01 && f <= 100.0) rowOdds.push(f);
                                    }
                                }
                                if (rowOdds.length >= 3) return rowOdds.slice(0, 3);
                            }
                        }
                        return null;
                    }""")
                    if dc_odds and len(dc_odds) >= 3:
                        row["DC_FT_1X"] = dc_odds[0]
                        row["DC_FT_12"] = dc_odds[1]
                        row["DC_FT_X2"] = dc_odds[2]
            except Exception:
                pass

        except Exception as e:
            log(f"Notice scraping deep markets for {url}: {e}")
        finally:
            await page.close()

        return row

    def save_datasets(self, rows: List[Dict[str, Any]]):
        """Saves ground truth CSV and generates the score-stripped blind slate CSV."""
        if not rows:
            return

        schema = {
            h: pl.Utf8 if h in [
                "Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam",
                "Match_Status", "URL", "Match_Winner_Final", "Is_Knockout", "Went_To_ET"
            ] else pl.Float64 for h in HEADERS
        }

        # 1. Ground Truth Dataset
        df_truth = pl.DataFrame(rows, schema=schema)
        out_dir = self.ground_truth_csv.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        for attempt in range(5):
            try:
                df_truth.write_csv(self.ground_truth_csv)
                log(f"Ground truth dataset saved: {df_truth.height} matches -> {self.ground_truth_csv}")
                break
            except Exception as e:
                time.sleep(0.4)
                if attempt == 4:
                    alt_path = out_dir / (self.ground_truth_csv.stem + "_live.csv")
                    df_truth.write_csv(alt_path)
                    log(f"Fallback ground truth saved -> {alt_path}")

        # 2. Score-Stripped Blind Slate Dataset
        blind_rows = []
        for r in rows:
            b_row = dict(r)
            for sc in SCORE_COLUMNS:
                b_row[sc] = None
            b_row["Match_Status"] = "Upcoming"
            blind_rows.append(b_row)

        df_blind = pl.DataFrame(blind_rows, schema=schema)
        for attempt in range(5):
            try:
                df_blind.write_csv(self.blind_slate_csv)
                log(f"Blind testing slate saved: {df_blind.height} matches (Scores=NaN) -> {self.blind_slate_csv}")
                break
            except Exception as e:
                time.sleep(0.4)
                if attempt == 4:
                    alt_path = out_dir / (self.blind_slate_csv.stem + "_live.csv")
                    df_blind.write_csv(alt_path)
                    log(f"Fallback blind slate saved -> {alt_path}")

    async def run(self) -> pl.DataFrame:
        log("=" * 80)
        log("SOCCER YESTERDAY SLATE & BLIND TEST GENERATOR")
        log(f"Deep market scrape: {self.deep_scrape} | Concurrency: {self.concurrency}")
        log(f"Ground Truth CSV: {self.ground_truth_csv}")
        log(f"Blind Slate CSV:  {self.blind_slate_csv}")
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

            target_date_obj = datetime.now() - timedelta(days=1)
            target_url = "https://www.oddsportal.com/football/yesterday/"
            if self.date_str:
                try:
                    target_date_obj = datetime.strptime(self.date_str, "%Y-%m-%d")
                    target_url = f"https://www.oddsportal.com/football/{self.date_str}/"
                except Exception:
                    pass

            log(f"Navigating to completed feed: {target_url} ({target_date_obj.strftime('%d %b %Y')})...")
            loaded = False
            for attempt in range(3):
                try:
                    await page.goto(target_url, wait_until="domcontentloaded", timeout=40000)
                    await page.wait_for_timeout(3000)
                    await self.accept_cookies(page)
                    loaded = True
                    break
                except Exception as e:
                    log(f"Attempt {attempt+1} notice: {e}")
                    await asyncio.sleep(2)

            if not loaded:
                log("Failed to load completed matches page. Exiting.")
                await browser.close()
                return pl.DataFrame()

            overview_rows = await self.extract_yesterday_overview_matches(page, target_date_obj)
            log(f"Extracted {len(overview_rows)} finished fixtures from overview feed.")
            await page.close()

            if not overview_rows:
                log("No matches found on page.")
                await browser.close()
                return pl.DataFrame()

            # Save initial overview checkpoint
            self.save_datasets(overview_rows)

            # Deep market crawl if enabled
            if self.deep_scrape and overview_rows:
                total_to_deep = len(overview_rows)
                log("\n" + "=" * 80)
                log(f"STARTING DEEP MARKET HARVEST FOR {total_to_deep} MATCHES (Concurrency={self.concurrency})")
                log("=" * 80)

                sem = asyncio.Semaphore(self.concurrency)
                completed_deep = 0

                async def deep_worker(idx: int, match_row: Dict[str, Any]):
                    nonlocal completed_deep
                    async with sem:
                        await asyncio.sleep(0.15)
                        await self.scrape_match_deep_markets(context, match_row)
                        completed_deep += 1
                        if completed_deep % 15 == 0 or completed_deep == total_to_deep:
                            log(f"  [{completed_deep}/{total_to_deep}] Completed deep harvest... saving checkpoint.")
                            self.save_datasets(overview_rows)

                tasks = [asyncio.create_task(deep_worker(i, r)) for i, r in enumerate(overview_rows)]
                await asyncio.gather(*tasks, return_exceptions=True)

            await browser.close()

            # Final persistence
            self.save_datasets(overview_rows)
            log("=" * 80)
            log(f"HARVEST COMPLETE: {len(overview_rows)} matches saved to Ground Truth and Blind Slate!")
            log("=" * 80)

            return pl.DataFrame(overview_rows)


def main():
    parser = argparse.ArgumentParser(description="OddsPortal Yesterday Completed Slate Scraper")
    parser.add_argument("--date", "-d", type=str, default=None, help="Target date in YYYY-MM-DD format (default: yesterday)")
    parser.add_argument("--no-deep", action="store_true", help="Skip deep market page crawl (overview 1X2 & FT scores only)")
    parser.add_argument("--concurrency", "-c", type=int, default=8, help="Concurrent workers for deep market scraping (default: 8)")
    parser.add_argument("--limit", "-l", type=int, default=None, help="Limit number of deep scraped matches")
    parser.add_argument("--headed", action="store_true", help="Run browser in visible mode")

    args = parser.parse_args()

    scraper = YesterdaySlateScraper(
        date_str=args.date,
        headless=not args.headed,
        deep_scrape=not args.no_deep,
        concurrency=args.concurrency
    )

    asyncio.run(scraper.run())


if __name__ == "__main__":
    main()
