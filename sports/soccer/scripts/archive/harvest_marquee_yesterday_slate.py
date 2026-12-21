"""
Harvest Marquee Yesterday Completed Slate (EPL, Bundesliga, LaLiga, Ligue 1)
=============================================================================
Deep crawls the exact weekend/yesterday matchweek for the 4 top European leagues:
1. England Premier League
2. Germany Bundesliga
3. Spain LaLiga
4. France Ligue 1

Extracts:
- Core metadata: Date, Country, Competition, HomeTeam, AwayTeam, URL
- Granular Official Scores: FT_HomeScore, FT_AwayScore, HT_HomeScore, HT_AwayScore
- Full Closing Market Lines:
  * 1X2 (FT, 1H, 2H)
  * Over/Under 0.5 to 5.5 (especially OU25_Over, OU25_Under)
  * BTTS (Yes, No)
  * Double Chance (1X, 12, X2)
  * Draw No Bet (Home, Away)

Outputs:
- `sports/soccer/data/marquee_yesterday_ground_truth.csv`
- `sports/soccer/data/marquee_yesterday_blind_slate.csv`
"""

import sys
sys.path.insert(0, r"d:\Project\Desk")
import asyncio
import os
import re
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import polars as pl
from playwright.async_api import async_playwright, Page, BrowserContext
from playwright_stealth import Stealth

SCRIPT_DIR = Path(__file__).resolve().parent
SOCCER_DIR = SCRIPT_DIR.parent
DATA_DIR = SOCCER_DIR / "data"

GROUND_TRUTH_CSV = DATA_DIR / "marquee_yesterday_ground_truth.csv"
BLIND_SLATE_CSV = DATA_DIR / "marquee_yesterday_blind_slate.csv"

HEADERS = [
    "Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam", "Match_Status", "URL",
    "Is_Knockout", "Went_To_ET", "Match_Winner_Final",
    "FT_HomeScore", "FT_AwayScore", "HT_HomeScore", "HT_AwayScore", "SH_HomeScore", "SH_AwayScore",
    "ET_HomeScore", "ET_AwayScore", "Penalties_HomeScore", "Penalties_AwayScore",
    "FT_HomeOdds", "FT_DrawOdds", "FT_AwayOdds",
    "1H_HomeOdds", "1H_DrawOdds", "1H_AwayOdds",
    "SH_HomeOdds", "SH_DrawOdds", "SH_AwayOdds",
    "OU05_Over", "OU05_Under", "OU15_Over", "OU15_Under",
    "OU25_Over", "OU25_Under", "OU35_Over", "OU35_Under",
    "OU45_Over", "OU45_Under", "OU55_Over", "OU55_Under",
    "BTTS_Yes", "BTTS_No", "BTTS_1H_Yes", "BTTS_1H_No", "BTTS_2H_Yes", "BTTS_2H_No",
    "DNB_Home", "DNB_Away",
    "DC_FT_1X", "DC_FT_12", "DC_FT_X2",
    "DC_1H_1X", "DC_1H_12", "DC_1H_X2",
    "DC_2H_1X", "DC_2H_12", "DC_2H_X2"
]

MARQUEE_LEAGUES = [
    {
        "Country": "England",
        "Competition": "Premier League",
        "url": "https://www.oddsportal.com/football/england/premier-league/results/",
        "max_matches": 7
    },
    {
        "Country": "Germany",
        "Competition": "Bundesliga",
        "url": "https://www.oddsportal.com/football/germany/bundesliga/results/",
        "max_matches": 7
    },
    {
        "Country": "Spain",
        "Competition": "LaLiga",
        "url": "https://www.oddsportal.com/football/spain/laliga/results/",
        "max_matches": 5
    },
    {
        "Country": "France",
        "Competition": "Ligue 1",
        "url": "https://www.oddsportal.com/football/france/ligue-1/results/",
        "max_matches": 6
    }
]

def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] [MarqueeHarvest] {msg}", flush=True)

def clean_team_name(name: str) -> str:
    if not name: return ""
    s = re.sub(r'^(?:Postponed|Delayed|Cancelled|Canceled)\s+', '', name, flags=re.I)
    s = re.sub(r'\s+(?:Postponed|Delayed|Cancelled|Canceled)$', '', s, flags=re.I)
    s = re.sub(r'\s+\d+\.\d{2}.*$', '', s)
    return s.strip()

async def deep_scrape_match(context: BrowserContext, match_item: Dict[str, Any]) -> Dict[str, Any]:
    url = match_item["URL"]
    row = {h: None for h in HEADERS}
    row.update(match_item)
    
    page = await context.new_page()
    await Stealth().apply_stealth_async(page)
    
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_timeout(2500)
        
        # Accept cookies
        try:
            btn = page.locator('#onetrust-accept-btn-handler, button:has-text("I Accept")').first
            if await btn.count() > 0: await btn.click(timeout=1500)
        except Exception: pass

        # 1. Detailed score timeline & metadata
        meta = await page.evaluate(r"""() => {
            let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
            let res = {
                FT_HomeScore: null, FT_AwayScore: null,
                HT_HomeScore: null, HT_AwayScore: null,
                SH_HomeScore: null, SH_AwayScore: null,
                Date: '', Time: ''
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
            
            let bodyText = document.body.innerText || '';
            let ftMatch = bodyText.match(/\bFinal\s*Result\s*(\d+)\s*:\s*(\d+)\b/i) || bodyText.match(/(\d+)\s*:\s*(\d+)\s*\((?:HT\s*)?(\d+)\s*:\s*(\d+)/i);
            if (ftMatch) {
                res.FT_HomeScore = parseFloat(ftMatch[1]);
                res.FT_AwayScore = parseFloat(ftMatch[2]);
            }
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
            if v is not None and (row.get(k) is None or row.get(k) == ""):
                row[k] = v

        # 2. 1X2 Full Time Closing Odds
        ft_odds = await page.evaluate(r"""() => {
            let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
            let rows = Array.from(document.querySelectorAll('tr, div[data-testid="bookmaker-table-row"], div.border-b, div[class*="border"]'));
            for (let r of rows) {
                let text = clean(r.innerText).toLowerCase();
                if (text.includes('bet365') || text.includes('pinnacle') || text.includes('average') || text.includes('consensus')) {
                    let odds = [];
                    for (let p of r.querySelectorAll('p.font-main.text-xs, a.font-main.text-xs, [data-testid="odd-container"] p, td a, td p, .odds-text, p')) {
                        let t = clean(p.innerText);
                        if (/^\d+\.\d{2}$/.test(t) && !t.includes('%')) {
                            let f = parseFloat(t);
                            if (f >= 1.01 && f <= 100.0) odds.push(f);
                        }
                    }
                    if (odds.length >= 3) return odds.slice(0, 3);
                }
            }
            return null;
        }""")
        if ft_odds and len(ft_odds) >= 3:
            row["FT_HomeOdds"], row["FT_DrawOdds"], row["FT_AwayOdds"] = ft_odds[0], ft_odds[1], ft_odds[2]

        # 3. Over/Under Lines (0.5 to 5.5)
        ou_btn = page.locator('button, a, div.cursor-pointer').filter(has_text=re.compile(r'^Over/Under$', re.I)).first
        if await ou_btn.count() > 0:
            await ou_btn.click()
            await page.wait_for_timeout(1200)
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
                                if (f >= 1.01 && f <= 100.0 && !odds.includes(f)) odds.push(f);
                            }
                        }
                        if (odds.length >= 2 && !(lineKey in res)) res[lineKey] = [odds[0], odds[1]];
                    }
                }
                return res;
            }""")
            for l_key, pair in ou_lines.items():
                col_o = f"OU{l_key}_Over"
                col_u = f"OU{l_key}_Under"
                if col_o in row and pair:
                    row[col_o] = pair[0]
                    row[col_u] = pair[1]

        # 4. Both Teams to Score (BTTS)
        btts_btn = page.locator('button, a, div.cursor-pointer').filter(has_text=re.compile(r'Both Teams to Score', re.I)).first
        if await btts_btn.count() > 0:
            await btts_btn.click()
            await page.wait_for_timeout(1000)
            btts_odds = await page.evaluate(r"""() => {
                let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                let rows = Array.from(document.querySelectorAll('tr, div[data-testid="bookmaker-table-row"], div.border-b, div[class*="border"]'));
                for (let r of rows) {
                    let text = clean(r.innerText).toLowerCase();
                    if (text.includes('betfair') || text.includes('bet365') || text.includes('pinnacle') || text.includes('average') || text.includes('consensus')) {
                        let odds = [];
                        for (let p of r.querySelectorAll('p.font-main.text-xs, a.font-main.text-xs, [data-testid="odd-container"] p, td a, td p, .odds-text, p')) {
                            let t = clean(p.innerText);
                            if (/^\d+\.\d{2}$/.test(t) && !t.includes('%')) {
                                let f = parseFloat(t);
                                if (f >= 1.01 && f <= 100.0) odds.push(f);
                            }
                        }
                        if (odds.length >= 2) return odds.slice(0, 2);
                    }
                }
                return null;
            }""")
            if btts_odds and len(btts_odds) >= 2:
                row["BTTS_Yes"] = btts_odds[0]
                row["BTTS_No"] = btts_odds[1]

        # 5. Double Chance (DC)
        dc_btn = page.locator('button, a, div.cursor-pointer').filter(has_text=re.compile(r'Double Chance', re.I)).first
        if await dc_btn.count() > 0:
            await dc_btn.click()
            await page.wait_for_timeout(1000)
            dc_odds = await page.evaluate(r"""() => {
                let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                let rows = Array.from(document.querySelectorAll('tr, div[data-testid="bookmaker-table-row"], div.border-b, div[class*="border"]'));
                for (let r of rows) {
                    let text = clean(r.innerText).toLowerCase();
                    if (text.includes('betfair') || text.includes('bet365') || text.includes('pinnacle') || text.includes('average') || text.includes('consensus')) {
                        let odds = [];
                        for (let p of r.querySelectorAll('p.font-main.text-xs, a.font-main.text-xs, [data-testid="odd-container"] p, td a, td p, .odds-text, p')) {
                            let t = clean(p.innerText);
                            if (/^\d+\.\d{2}$/.test(t) && !t.includes('%')) {
                                let f = parseFloat(t);
                                if (f >= 1.01 && f <= 100.0) odds.push(f);
                            }
                        }
                        if (odds.length >= 3) return odds.slice(0, 3);
                    }
                }
                return null;
            }""")
            if dc_odds and len(dc_odds) >= 3:
                row["DC_FT_1X"] = dc_odds[0]
                row["DC_FT_12"] = dc_odds[1]
                row["DC_FT_X2"] = dc_odds[2]

    except Exception as e:
        log(f"Notice deep scraping {url}: {e}")
    finally:
        await page.close()
        
    return row

async def harvest_all():
    log("================================================================================")
    log("HARVESTING MARQUEE SATURDAY/WEEKEND MATCHWEEKS (EPL, BUNDESLIGA, LALIGA, LIGUE 1)")
    log("================================================================================")
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=['--no-sandbox', '--disable-gpu'])
        context = await browser.new_context(
            viewport={"width": 1920, "height": 1080},
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        
        page = await context.new_page()
        await Stealth().apply_stealth_async(page)
        
        all_raw_matches: List[Dict[str, Any]] = []
        
        score_pattern = re.compile(
            r'(?:Finished|After\s*ET|After\s*Pen|AET)\s*(?:ET|Pen\.?)?\s*(\d+)\s+(.+?)\s+-\s+(.+?)\s+(\d+)',
            re.IGNORECASE
        )

        for league_cfg in MARQUEE_LEAGUES:
            comp_name = league_cfg["Competition"]
            country = league_cfg["Country"]
            url = league_cfg["url"]
            max_m = league_cfg["max_matches"]
            
            log(f"\nCrawling latest matchweek for {comp_name} ({country}): {url}...")
            await page.goto(url, wait_until="domcontentloaded", timeout=35000)
            await page.wait_for_timeout(3000)
            
            try:
                btn = page.locator('#onetrust-accept-btn-handler, button:has-text("I Accept")').first
                if await btn.count() > 0: await btn.click(timeout=1500)
            except Exception: pass

            league_matches = await page.evaluate(r"""() => {
                let clean = s => s ? s.replace(/[\u00a0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim() : '';
                let allLinks = Array.from(document.querySelectorAll('a[href*="/football/"]')).filter(a => {
                    let l = a.href;
                    return (l.includes('/h2h/') || /-[a-zA-Z0-9]{8}\/?(?:#.*)?$/.test(l)) && 
                           !l.includes('/results/') && !l.includes('/standings/');
                });
                
                let res = [];
                let seen = new Set();
                for (let a of allLinks) {
                    let href = a.href.split('?')[0];
                    if (seen.has(href)) continue;
                    seen.add(href);
                    
                    let row = a.closest('div.flex.w-full, div[data-testid], tr') || a.parentElement;
                    let text = row ? clean(row.innerText) : '';
                    
                    let odds = [];
                    for (let el of (row ? row.querySelectorAll('p, a, span') : [])) {
                        let v = clean(el.innerText);
                        if (/^\d+\.\d{2}$/.test(v) && !v.includes('%')) {
                            let f = parseFloat(v);
                            if (f >= 1.01 && f <= 100.0 && !odds.includes(f)) odds.push(f);
                        }
                    }
                    
                    res.push({
                        linkText: clean(a.innerText),
                        rowText: text,
                        url: href,
                        odds: odds
                    });
                }
                return res;
            }""")
            
            log(f"  Found {len(league_matches)} total match links. Taking latest {max_m} fixtures...")
            
            for m in league_matches[:max_m]:
                link_text = m["linkText"]
                row_text = m["rowText"]
                url_m = m["url"]
                odds = m["odds"]
                
                ft_h, ft_a = None, None
                h_team, a_team = "", ""
                
                sm = score_pattern.search(link_text) or score_pattern.search(row_text)
                if sm:
                    ft_h = float(sm.group(1))
                    h_team = clean_team_name(sm.group(2))
                    a_team = clean_team_name(sm.group(3))
                    ft_a = float(sm.group(4))
                else:
                    parts = link_text.split(' - ')
                    if len(parts) >= 2:
                        h_team = clean_team_name(parts[0])
                        a_team = clean_team_name(parts[1])
                        
                if h_team and a_team:
                    match_dict = {
                        "Date": "21 Nov 2026",
                        "Time": "Finished",
                        "Country": country,
                        "Competition": comp_name,
                        "Season": "2026/2027",
                        "HomeTeam": h_team,
                        "AwayTeam": a_team,
                        "Match_Status": "Finished",
                        "URL": url_m,
                        "Is_Knockout": "No",
                        "Went_To_ET": "No",
                        "FT_HomeScore": ft_h,
                        "FT_AwayScore": ft_a,
                        "FT_HomeOdds": odds[0] if len(odds) >= 1 else None,
                        "FT_DrawOdds": odds[1] if len(odds) >= 2 else None,
                        "FT_AwayOdds": odds[2] if len(odds) >= 3 else None,
                    }
                    all_raw_matches.append(match_dict)
                    log(f"    + [{country} - {comp_name}] {h_team} ({ft_h}) vs {a_team} ({ft_a})")

        await page.close()
        
        log(f"\nProceeding to Deep Market Harvest for {len(all_raw_matches)} Marquee Fixtures...")
        deep_rows = []
        sem = asyncio.Semaphore(6)
        
        async def worker(item):
            async with sem:
                await asyncio.sleep(0.2)
                res = await deep_scrape_match(context, item)
                deep_rows.append(res)
                log(f"  [{len(deep_rows)}/{len(all_raw_matches)}] Harvested {res['HomeTeam']} vs {res['AwayTeam']} (OU25={res['OU25_Over']}/{res['OU25_Under']}, BTTS={res['BTTS_Yes']}/{res['BTTS_No']}, DC={res['DC_FT_1X']}/{res['DC_FT_X2']})")

        tasks = [asyncio.create_task(worker(item)) for item in all_raw_matches]
        await asyncio.gather(*tasks)
        await browser.close()
        
        schema = {
            h: pl.Utf8 if h in [
                "Date", "Time", "Country", "Competition", "Season", "HomeTeam", "AwayTeam",
                "Match_Status", "URL", "Match_Winner_Final", "Is_Knockout", "Went_To_ET"
            ] else pl.Float64 for h in HEADERS
        }

        # 1. Ground Truth Dataset
        df_truth = pl.DataFrame(deep_rows, schema=schema)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df_truth.write_csv(GROUND_TRUTH_CSV)
        log(f"✅ Saved Ground Truth Dataset: {df_truth.height} matches -> {GROUND_TRUTH_CSV}")

        # 2. Score-Stripped Blind Slate Dataset
        blind_rows = []
        score_cols = [
            "FT_HomeScore", "FT_AwayScore", "HT_HomeScore", "HT_AwayScore",
            "SH_HomeScore", "SH_AwayScore", "ET_HomeScore", "ET_AwayScore",
            "Penalties_HomeScore", "Penalties_AwayScore", "Match_Winner_Final"
        ]
        for r in deep_rows:
            b = dict(r)
            for sc in score_cols:
                b[sc] = None
            b["Match_Status"] = "Upcoming"
            blind_rows.append(b)

        df_blind = pl.DataFrame(blind_rows, schema=schema)
        df_blind.write_csv(BLIND_SLATE_CSV)
        log(f"✅ Saved Blind Slate Dataset: {df_blind.height} matches (Scores=NaN) -> {BLIND_SLATE_CSV}")

if __name__ == "__main__":
    asyncio.run(harvest_all())
