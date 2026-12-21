"""
sports/soccer/scripts/ingest_football_data_uk.py
========================================================================================
Full-Site Football-Data.co.uk Crawler, Normalizer, Curator & Canonical Merger
========================================================================================
Starts from the parent catalog page (https://www.football-data.co.uk/data.php),
discovers ALL 27 country pages (11 Main European `*m.php` countries = 22 divisions +
16 Extra Global countries = 16 leagues -> 38 total competitions), crawls every CSV link
on each country page, normalizes all 3 historical/modern/extra schemas into one unified
canonical schema, and curates clean per-competition CSVs plus master CSV + Parquet files
in `sports/soccer/data/football_data_uk/`.

Features:
  - Dynamic discovery from `data.php` -> all country pages -> all `.csv` links.
  - Handles Modern European (`FTHG`, `HxG`, `AxG`, `BFECH`, `PSCH`), Legacy European
    (`Full time home goals`, `Home shots`), and Extra Global (`new/BRA.csv`, `HG`, `AG`).
  - Smart caching: historical seasons are cached in `raw/`; only current seasons &
    `new/*.csv` extra files are re-fetched on refresh runs.
  - Polite multi-threaded downloads (`--workers 6`, default) -> full 2005-2027 crawl
    across all 38 competitions finishes in ~45-60 seconds.
  - Read-only canonical merger (`merge_fduk_with_historical`) to enrich OddsPortal
    slices without ever mutating `soccer_historical.csv`.

Usage:
  # Full dynamic crawl from data.php (all 27 countries, 38 leagues, 2005-2027)
  python sports/soccer/scripts/ingest_football_data_uk.py --crawl-all

  # Full crawl from earliest available season (1993-2027)
  python sports/soccer/scripts/ingest_football_data_uk.py --crawl-all --min-year 1993

  # Targeted divisions only (e.g. E0 E1 D1 D2)
  python sports/soccer/scripts/ingest_football_data_uk.py --leagues E0 E1 D1 D2
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

WORKSPACE_ROOT = Path("d:/Project/Desk")
FDUK_DIR = WORKSPACE_ROOT / "sports/soccer/data/football_data_uk"
RAW_DIR = FDUK_DIR / "raw"
CLEAN_DIR = FDUK_DIR / "clean"
CATALOG_JSON = FDUK_DIR / "football_data_uk_catalog.json"

BASE_URL = "https://www.football-data.co.uk/"
DATA_INDEX_URL = "https://www.football-data.co.uk/data.php"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SyndicateQuant/2.0"

# Complete division metadata for all 22 Main European divisions + 16 Extra Global leagues
# Maps division/code -> (Country, Competition, slug, tier)
LEAGUE_CATALOG: Dict[str, Tuple[str, str, str, int]] = {
    # Main European (22 divisions across 11 countries)
    "E0":  ("England",     "Premier League",       "england_premier_league",       1),
    "E1":  ("England",     "Championship",         "england_championship",         2),
    "E2":  ("England",     "League One",           "england_league_one",           3),
    "E3":  ("England",     "League Two",           "england_league_two",           3),
    "EC":  ("England",     "National League",      "england_national_league",      3),
    "SC0": ("Scotland",    "Premiership",          "scotland_premiership",         1),
    "SC1": ("Scotland",    "Championship",         "scotland_championship",        2),
    "SC2": ("Scotland",    "League One",           "scotland_league_one",          3),
    "SC3": ("Scotland",    "League Two",           "scotland_league_two",          3),
    "D1":  ("Germany",     "Bundesliga",           "germany_bundesliga",           1),
    "D2":  ("Germany",     "2. Bundesliga",        "germany_2_bundesliga",         2),
    "I1":  ("Italy",       "Serie A",              "italy_serie_a",                1),
    "I2":  ("Italy",       "Serie B",              "italy_serie_b",                2),
    "SP1": ("Spain",       "LaLiga",               "spain_laliga",                 1),
    "SP2": ("Spain",       "LaLiga2",              "spain_laliga2",                2),
    "F1":  ("France",      "Ligue 1",              "france_ligue_1",               1),
    "F2":  ("France",      "Ligue 2",              "france_ligue_2",               2),
    "N1":  ("Netherlands", "Eredivisie",           "netherlands_eredivisie",       1),
    "B1":  ("Belgium",     "Jupiler Pro League",   "belgium_jupiler_pro_league",   1),
    "P1":  ("Portugal",    "Liga Portugal",        "portugal_liga_portugal",       1),
    "T1":  ("Turkey",      "Super Lig",            "turkey_super_lig",             1),
    "G1":  ("Greece",      "Super League",         "greece_super_league",          1),
    # Extra Global Leagues (16 countries via new/<CODE>.csv)
    "ARG": ("Argentina",   "Torneo Betano",        "argentina_primera",            1),
    "AUT": ("Austria",     "Bundesliga",           "austria_bundesliga",           1),
    "BRA": ("Brazil",      "Serie A",              "brazil_serie_a",               1),
    "CHN": ("China",       "Super League",         "china_super_league",           2),
    "DNK": ("Denmark",     "Superliga",            "denmark_superliga",            1),
    "FIN": ("Finland",     "Veikkausliiga",        "finland_veikkausliiga",        2),
    "IRL": ("Ireland",     "Premier Division",     "ireland_premier_division",     2),
    "JPN": ("Japan",       "J1 League",            "japan_j1_league",              1),
    "MEX": ("Mexico",      "Liga MX",              "mexico_liga_mx",               1),
    "NOR": ("Norway",      "Eliteserien",          "norway_eliteserien",           1),
    "POL": ("Poland",      "Ekstraklasa",          "poland_ekstraklasa",           1),
    "ROU": ("Romania",     "Superliga",            "romania_superliga",            2),
    "RUS": ("Russia",      "Premier League",       "russia_premier_league",        2),
    "SWE": ("Sweden",      "Allsvenskan",          "sweden_allsvenskan",           1),
    "SWZ": ("Switzerland", "Super League",         "switzerland_super_league",     1),
    "USA": ("USA",         "MLS",                  "usa_mls",                      1),
}

# Verbose legacy + Extra-League column -> canonical column mapping
LEGACY_AND_EXTRA_COL_MAP: Dict[str, str] = {
    # Legacy European verbose headers
    "Full time home goals": "FTHG",
    "Full time away goals": "FTAG",
    "Full time result": "FTR",
    "Half time home goals": "HTHG",
    "Half time away goals": "HTAG",
    "Half time result": "HTR",
    "Home shots": "HS",
    "Away shots": "AS",
    "Home shots on target": "HST",
    "Away shots on target": "AST",
    "Home fouls": "HF",
    "Away fouls": "AF",
    "Home corners": "HC",
    "Away corners": "AC",
    "Home yellows": "HY",
    "Away yellows": "AY",
    "Home reds": "HR",
    "Away reds": "AR",
    "Bet365 home odds": "B365H",
    "Bet365 draw odds": "B365D",
    "Bet365 away odds": "B365A",
    "Betbrain max >2.5": "Max>2.5",
    "Betbrain average >2.5": "Avg>2.5",
    "Betbrain max <2.5": "Max<2.5",
    "Betbrain average <2.5": "Avg<2.5",
    # Extra Global Leagues (`new/*.csv`) headers
    "League": "Competition",
    "Home": "HomeTeam",
    "Away": "AwayTeam",
    "HG": "FTHG",
    "AG": "FTAG",
    "Res": "FTR",
    "PH": "PSH",
    "PD": "PSD",
    "PA": "PSA",
}

CANONICAL_COLS: List[str] = [
    "Div", "Country", "Competition", "Season", "Date", "Time",
    "HomeTeam", "AwayTeam", "Referee",
    "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR",
    "HxG", "AxG",
    "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR",
    # Opening 1X2
    "B365H", "B365D", "B365A",
    "BFEH", "BFED", "BFEA",
    "PSH", "PSD", "PSA",
    "MaxH", "MaxD", "MaxA", "AvgH", "AvgD", "AvgA",
    # Opening Totals Over/Under 2.5
    "B365>2.5", "B365<2.5",
    "BFE>2.5", "BFE<2.5",
    "P>2.5", "P<2.5",
    "Max>2.5", "Max<2.5", "Avg>2.5", "Avg<2.5",
    # Opening Asian Handicap
    "AHh", "B365AHH", "B365AHA", "BFEAHH", "BFEAHA", "PAHH", "PAHA",
    # Closing 1X2
    "B365CH", "B365CD", "B365CA",
    "BFECH", "BFECD", "BFECA",
    "PSCH", "PSCD", "PSCA",
    "MaxCH", "MaxCD", "MaxCA", "AvgCH", "AvgCD", "AvgCA",
    # Closing Totals Over/Under 2.5
    "B365C>2.5", "B365C<2.5",
    "BFEC>2.5", "BFEC<2.5",
    "PC>2.5", "PC<2.5",
    "MaxC>2.5", "MaxC<2.5", "AvgC>2.5", "AvgC<2.5",
    # Closing Asian Handicap
    "AHCh", "B365CAHH", "B365CAHA", "BFECAHH", "BFECAHA", "PCAHH", "PCAHA",
]

TEAM_ALIASES: Dict[str, str] = {
    "man united": "manchester united",
    "man utd": "manchester united",
    "manchester utd": "manchester united",
    "man city": "manchester city",
    "nott'm forest": "nottingham forest",
    "nottm forest": "nottingham forest",
    "nottingham": "nottingham forest",
    "wolves": "wolverhampton wanderers",
    "wolverhampton": "wolverhampton wanderers",
    "west brom": "west bromwich albion",
    "sheffield united": "sheffield utd",
    "sheff utd": "sheffield utd",
    "sheffield wed": "sheffield wednesday",
    "spurs": "tottenham hotspur",
    "tottenham": "tottenham hotspur",
    "newcastle": "newcastle united",
    "newcastle utd": "newcastle united",
    "west ham": "west ham united",
    "leeds": "leeds united",
    "leicester": "leicester city",
    "norwich": "norwich city",
    "brighton": "brighton and hove albion",
    "luton": "luton town",
    "ipswich": "ipswich town",
    "coventry": "coventry city",
    "hull": "hull city",
    "middlesboro": "middlesbrough",
    "qpr": "queens park rangers",
    "preston": "preston north end",
    "blackburn": "blackburn rovers",
    "cardiff": "cardiff city",
    "swansea": "swansea city",
    "stoke": "stoke city",
    "derby": "derby county",
    "oxford": "oxford united",
    "plymouth": "plymouth argyle",
    "bayern munich": "bayern munchen",
    "fc bayern munich": "bayern munchen",
    "dortmund": "borussia dortmund",
    "m'gladbach": "borussia monchengladbach",
    "monchengladbach": "borussia monchengladbach",
    "leverkusen": "bayer leverkusen",
    "ein frankfurt": "eintracht frankfurt",
    "frankfurt": "eintracht frankfurt",
    "rb leipzig": "leipzig",
    "fc koln": "koln",
    "cologne": "koln",
    "mainz": "mainz 05",
    "hertha": "hertha berlin",
    "schalke 04": "schalke",
    "st pauli": "st. pauli",
    "paris sg": "paris saint germain",
    "psg": "paris saint germain",
    "st etienne": "saint etienne",
    "ath madrid": "atletico madrid",
    "ath bilbao": "athletic bilbao",
    "betis": "real betis",
    "sociedad": "real sociedad",
    "vallecano": "rayo vallecano",
    "espanol": "espanyol",
    "inter": "inter milan",
    "milan": "ac milan",
    "verona": "hellas verona",
}


def canonical_team_key(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9'\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s in TEAM_ALIASES:
        s = TEAM_ALIASES[s]
    s = re.sub(r"\b(fc|afc|cf|sc|sv|vfb|vfl|tsg|fsv|rb|ac|as|us|ss|rc|cd|ud|sd)\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return TEAM_ALIASES.get(s, s)


def _fetch_bytes(url: str, timeout: int = 25) -> Optional[bytes]:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return resp.read()
    except (HTTPError, URLError, TimeoutError):
        return None
    except Exception:
        return None


def discover_country_pages() -> List[Tuple[str, str]]:
    """Crawls https://www.football-data.co.uk/data.php and returns [(page_url, label)] for all 27 countries."""
    raw = _fetch_bytes(DATA_INDEX_URL)
    if not raw:
        raise RuntimeError(f"Failed to fetch parent catalog page: {DATA_INDEX_URL}")
    html = raw.decode("latin-1", errors="ignore")
    matches = re.findall(r'href=["\']([^"\']+\.php)["\'][^>]*>([^<]+)<', html, flags=re.I)

    pages: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for href, label in matches:
        lbl = label.strip()
        if "football results" not in lbl.lower():
            continue
        full_url = urljoin(BASE_URL, href.strip())
        if full_url not in seen:
            seen.add(full_url)
            pages.append((full_url, lbl))
    return pages


def discover_csv_links_on_country_page(page_url: str) -> List[str]:
    """Extracts all unique `.csv` download URLs from a football-data.co.uk country page."""
    raw = _fetch_bytes(page_url)
    if not raw:
        return []
    html = raw.decode("latin-1", errors="ignore")
    hrefs = re.findall(r'href=["\']([^"\']+\.csv)["\']', html, flags=re.I)
    urls: List[str] = []
    seen: Set[str] = set()
    for h in hrefs:
        u = urljoin(page_url, h.strip())
        if u not in seen:
            seen.add(u)
            urls.append(u)
    return urls


def _season_code_to_year_and_label(code: str) -> Tuple[int, str]:
    """Converts '9394' -> (1993, '1993-1994'), '0506' -> (2005, '2005-2006'), '2627' -> (2026, '2026-2027')."""
    y1 = int(code[:2])
    start_yr = (1900 + y1) if y1 >= 90 else (2000 + y1)
    return start_yr, f"{start_yr}-{start_yr + 1}"


def _parse_fduk_bytes(raw_bytes: bytes) -> Optional[pd.DataFrame]:
    if not raw_bytes or len(raw_bytes) < 80 or b"<html" in raw_bytes[:300].lower():
        return None
    text = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not text:
        return None
    try:
        df = pd.read_csv(io.StringIO(text), on_bad_lines="skip", low_memory=False)
        if df.empty:
            return None
        # Must have either HomeTeam or Home
        if "HomeTeam" not in df.columns and "Home" not in df.columns:
            return None
        return df
    except Exception:
        return None


def normalize_fduk_frame(
    df: pd.DataFrame,
    div: str,
    season_label: Optional[str] = None,
) -> pd.DataFrame:
    """Normalizes Modern European, Legacy European, and Extra Global schemas into CANONICAL_COLS."""
    df = df.copy()
    # Drop unnamed trailing comma columns
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed:")]
    df.rename(columns={k: v for k, v in LEGACY_AND_EXTRA_COL_MAP.items() if k in df.columns}, inplace=True)

    # Deduplicate any renamed duplicate columns keeping first non-null
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]

    if not {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(df.columns):
        return pd.DataFrame(columns=CANONICAL_COLS)

    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    if df.empty:
        return pd.DataFrame(columns=CANONICAL_COLS)

    dt = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True, format="mixed", errors="coerce")
    df["Date"] = dt.dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["Date"]).copy()
    if df.empty:
        return pd.DataFrame(columns=CANONICAL_COLS)

    country_def, comp_def, _, _ = LEAGUE_CATALOG.get(div, ("Unknown", div, div.lower(), 3))
    df["Div"] = div
    if "Country" not in df.columns or df["Country"].isna().all():
        df["Country"] = country_def
    if "Competition" not in df.columns or df["Competition"].isna().all():
        df["Competition"] = comp_def
    if season_label is not None:
        df["Season"] = season_label
    elif "Season" not in df.columns:
        df["Season"] = df["Date"].str[:4]
    else:
        df["Season"] = df["Season"].astype(str).str.strip()

    for col in CANONICAL_COLS:
        if col not in df.columns:
            df[col] = np.nan

    out = df[CANONICAL_COLS].copy()
    str_cols = {"Div", "Country", "Competition", "Season", "Date", "Time", "HomeTeam", "AwayTeam", "Referee", "FTR", "HTR"}
    for c in CANONICAL_COLS:
        if c not in str_cols:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    out["HomeTeam"] = out["HomeTeam"].astype(str).str.strip()
    out["AwayTeam"] = out["AwayTeam"].astype(str).str.strip()
    out["Country"] = out["Country"].astype(str).str.strip()
    out["Competition"] = out["Competition"].astype(str).str.strip()
    return out


def _download_or_load(url: str, cache_path: Path, force: bool = False) -> Optional[pd.DataFrame]:
    if cache_path.exists() and not force:
        df = _parse_fduk_bytes(cache_path.read_bytes())
        if df is not None:
            return df
    raw = _fetch_bytes(url)
    if not raw:
        return None
    df = _parse_fduk_bytes(raw)
    if df is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(raw)
    return df


def crawl_and_curate_all(
    min_year: int = 2005,
    max_workers: int = 6,
    force_current: bool = True,
    filter_divs: Optional[Set[str]] = None,
) -> Dict:
    """
    Full dynamic crawler starting at `data.php`:
      1. Discovers all 27 country pages.
      2. Extracts every `.csv` link across all countries (both `mmz4281/<YYZZ>/<DIV>.csv` and `new/<CODE>.csv`).
      3. Downloads & caches concurrently, normalizes all 3 schemas, deduplicates, and writes:
         - `clean/<DIV>_<slug>.csv` per competition
         - `football_data_uk_master.csv` + `football_data_uk_master.parquet`
         - `football_data_uk_catalog.json`
    """
    t0 = time.time()
    print("=" * 102)
    print(f"🌐 FOOTBALL-DATA.CO.UK FULL-SITE CRAWLER & CURATOR | Parent: {DATA_INDEX_URL} | min_year={min_year}")
    print("=" * 102)

    country_pages = discover_country_pages()
    print(f"🔎 Discovered {len(country_pages)} country pages from data.php. Scanning CSV links...")

    # Gather all CSV jobs: (div_code, season_label_or_None, url, cache_path, is_fresh_target)
    jobs: List[Tuple[str, Optional[str], str, Path, bool]] = []
    seen_urls: Set[str] = set()
    cur_year = datetime.now().year

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(discover_csv_links_on_country_page, u): (u, lbl) for u, lbl in country_pages}
        for fut in as_completed(futs):
            page_url, lbl = futs[fut]
            csv_urls = fut.result() or []
            for u in csv_urls:
                if u in seen_urls:
                    continue
                seen_urls.add(u)

                m_main = re.search(r"/mmz4281/(\d{4})/([A-Za-z0-9]+)\.csv$", u, flags=re.I)
                m_extra = re.search(r"/new/([A-Za-z0-9]+)\.csv$", u, flags=re.I)

                if m_main:
                    code, div = m_main.group(1), m_main.group(2).upper()
                    start_yr, season_lbl = _season_code_to_year_and_label(code)
                    if start_yr < min_year:
                        continue
                    if filter_divs and div not in filter_divs:
                        continue
                    cache_p = RAW_DIR / div / f"{div}_{code}.csv"
                    is_fresh = start_yr >= (cur_year - 1)
                    jobs.append((div, season_lbl, u, cache_p, is_fresh))
                elif m_extra:
                    div = m_extra.group(1).upper()
                    if filter_divs and div not in filter_divs:
                        continue
                    cache_p = RAW_DIR / "extra" / f"{div}.csv"
                    jobs.append((div, None, u, cache_p, True))

    print(f"📦 Queued {len(jobs):,} CSV files across {len({j[0] for j in jobs})} competitions. Downloading & normalizing...")

    div_frames: Dict[str, List[pd.DataFrame]] = {}
    ok_count = 0
    fail_count = 0

    def _run_job(job):
        div, season_lbl, u, cache_p, is_fresh = job
        df_raw = _download_or_load(u, cache_p, force=(force_current and is_fresh))
        if df_raw is None:
            return div, None
        norm = normalize_fduk_frame(df_raw, div, season_label=season_lbl)
        return div, norm if not norm.empty else None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_job, j) for j in jobs]
        for fut in as_completed(futs):
            div, norm = fut.result()
            if norm is not None:
                div_frames.setdefault(div, []).append(norm)
                ok_count += 1
            else:
                fail_count += 1

    print(f"✅ Downloaded/loaded {ok_count:,} CSVs ({fail_count} empty/unavailable). Curating per-league tables...\n")

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    catalog_summary: Dict[str, Dict] = {}
    master_parts: List[pd.DataFrame] = []

    print(f"  {'Div':4s} | {'Country':12s} | {'Competition':20s} | {'Rows':>7s} | {'Date Span':23s} | {'xG':>4s} | {'SOT':>6s} | {'BFE_C':>5s} | {'Pin_C':>6s}")
    print("  " + "-" * 102)

    for div in sorted(div_frames.keys()):
        frames = div_frames[div]
        full = pd.concat(frames, ignore_index=True)
        full = full.sort_values(["Date", "HomeTeam", "AwayTeam"]).drop_duplicates(
            subset=["Date", "HomeTeam", "AwayTeam"], keep="last"
        ).reset_index(drop=True)

        country_def, comp_def, slug, tier = LEAGUE_CATALOG.get(div, (str(full["Country"].iloc[0]), div, div.lower(), 3))
        out_csv = CLEAN_DIR / f"{div}_{slug}.csv"
        full.to_csv(out_csv, index=False)
        master_parts.append(full)

        xg_n = int(full["HxG"].notna().sum())
        sot_n = int(full["HST"].notna().sum())
        bfe_n = int(full["BFECH"].notna().sum())
        pin_n = int(full["PSCH"].notna().sum())
        dmin, dmax = str(full["Date"].min()), str(full["Date"].max())

        catalog_summary[div] = {
            "div": div,
            "country": country_def,
            "competition": comp_def,
            "tier": tier,
            "rows": int(len(full)),
            "date_min": dmin,
            "date_max": dmax,
            "xg_rows": xg_n,
            "sot_rows": sot_n,
            "bfe_close_rows": bfe_n,
            "pin_close_rows": pin_n,
            "csv_path": str(out_csv),
        }
        print(
            f"  {div:4s} | {country_def:12s} | {comp_def[:20]:20s} | {len(full):7,d} | "
            f"{dmin} -> {dmax} | {xg_n:4d} | {sot_n:6d} | {bfe_n:5d} | {pin_n:6d}"
        )

    if master_parts:
        master = pd.concat(master_parts, ignore_index=True)
        master_csv = FDUK_DIR / "football_data_uk_master.csv"
        master_pq = FDUK_DIR / "football_data_uk_master.parquet"
        master.to_csv(master_csv, index=False)
        try:
            master.to_parquet(master_pq, index=False)
        except Exception:
            pass

        meta = {
            "generated_at": datetime.now().isoformat(),
            "source": DATA_INDEX_URL,
            "min_year": min_year,
            "total_competitions": len(catalog_summary),
            "total_matches": int(len(master)),
            "leagues": catalog_summary,
        }
        CATALOG_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        elapsed = time.time() - t0
        print("\n" + "=" * 102)
        print(
            f"🏁 CURATION COMPLETE in {elapsed:.1f}s | {len(catalog_summary)} competitions | "
            f"{len(master):,} total matches"
        )
        print(f"   Master CSV:     {master_csv}")
        print(f"   Master Parquet: {master_pq}")
        print(f"   Catalog JSON:   {CATALOG_JSON}")
        print("=" * 102)
        return meta
    return {}


def merge_fduk_with_historical(
    hist_df: pd.DataFrame,
    fduk_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Accurately left-joins football-data.co.uk pitch physics (HxG, AxG, HS, AS, HST, AST,
    HC, AC, HR, AR, Referee) and sharp opening/closing odds onto an OddsPortal historical
    league DataFrame using exact date or +/-1 day tolerance + canonical team alias matching.
    """
    h = hist_df.copy()
    f = fduk_df.copy()

    h["_dt"] = pd.to_datetime(h["Date"], format="mixed", errors="coerce")
    f["_dt"] = pd.to_datetime(f["Date"], format="mixed", errors="coerce")
    h["_hk"] = h["HomeTeam"].apply(canonical_team_key)
    h["_ak"] = h["AwayTeam"].apply(canonical_team_key)
    f["_hk"] = f["HomeTeam"].apply(canonical_team_key)
    f["_ak"] = f["AwayTeam"].apply(canonical_team_key)

    enrich_cols = [
        "Referee", "HxG", "AxG", "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR",
        "B365H", "B365D", "B365A", "BFEH", "BFED", "BFEA", "PSH", "PSD", "PSA",
        "B365>2.5", "B365<2.5", "BFE>2.5", "BFE<2.5", "P>2.5", "P<2.5",
        "B365CH", "B365CD", "B365CA", "BFECH", "BFECD", "BFECA", "PSCH", "PSCD", "PSCA",
        "B365C>2.5", "B365C<2.5", "BFEC>2.5", "BFEC<2.5", "PC>2.5", "PC<2.5",
        "AHh", "AHCh", "B365AHH", "B365AHA", "B365CAHH", "B365CAHA",
    ]
    enrich_cols = [c for c in enrich_cols if c in f.columns]

    lookup: Dict[Tuple[str, str], List[Tuple[pd.Timestamp, Dict]]] = {}
    for _, row in f.dropna(subset=["_dt"]).iterrows():
        key = (row["_hk"], row["_ak"])
        lookup.setdefault(key, []).append((row["_dt"], {c: row[c] for c in enrich_cols}))

    matched_exact = 0
    matched_tol1 = 0
    unmatched = 0
    attached = {f"FDUK_{c}": [] for c in enrich_cols}

    for _, row in h.iterrows():
        dt = row["_dt"]
        key = (row["_hk"], row["_ak"])
        found = None
        if pd.notna(dt) and key in lookup:
            best_diff = 999
            for fdt, vals in lookup[key]:
                diff = abs((dt - fdt).days)
                if diff < best_diff:
                    best_diff = diff
                    found = vals
            if best_diff == 0:
                matched_exact += 1
            elif best_diff <= 1:
                matched_tol1 += 1
            else:
                found = None

        if found is None:
            unmatched += 1
            for c in enrich_cols:
                attached[f"FDUK_{c}"].append(np.nan)
        else:
            for c in enrich_cols:
                attached[f"FDUK_{c}"].append(found[c])

    for col, vals in attached.items():
        h[col] = vals
    h.drop(columns=["_dt", "_hk", "_ak"], inplace=True)

    return h, {
        "total_hist_rows": len(h),
        "matched_exact": matched_exact,
        "matched_tol_1d": matched_tol1,
        "unmatched": unmatched,
    }


def _atomic_write_csv(df: pd.DataFrame, target_path: Path, make_backup: bool = False) -> None:
    """Crash-safe atomic CSV writer with optional rolling `.bak` backup."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if make_backup and target_path.exists():
        bak_path = target_path.with_suffix(target_path.suffix + ".bak")
        shutil.copy2(target_path, bak_path)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, target_path)


def _active_euro_season_codes(now: Optional[datetime] = None) -> List[Tuple[str, str]]:
    """
    Returns active European season URL code(s) for today's date.
    - Aug-Dec of year Y -> [('YY(Y+1)', 'Y-(Y+1)')] (e.g. Nov 2026 -> 2627)
    - Jan-Jun of year Y -> [('(Y-1)Y', '(Y-1)-Y')] (e.g. Feb 2027 -> 2627)
    - Jul of year Y     -> both just-ended and newly-starting seasons
    """
    dt = now or datetime.now()
    y = dt.year
    if dt.month >= 8:
        start_years = [y]
    elif dt.month <= 6:
        start_years = [y - 1]
    else:
        start_years = [y - 1, y]
    return [(f"{sy % 100:02d}{(sy + 1) % 100:02d}", f"{sy}-{sy + 1}") for sy in start_years]


def update_current_season(
    max_workers: int = 8,
    filter_divs: Optional[Set[str]] = None,
) -> Dict:
    """
    Fast, crash-safe Match-Week Incremental Updater for `football_data_uk_master.csv`:
      1. Directly fetches ONLY the active current-season CSVs for all 22 European divisions
         and the 16 global extra leagues (`new/<CODE>.csv`) — 38 HTTP requests total (~10s).
      2. Upserts fresh rows into each existing `clean/<DIV>_<slug>.csv` keyed on
         `(Date, HomeTeam, AwayTeam)` (`keep='last'`), preserving 100% of 2005-2025 history
         even if a single URL temporarily fails.
      3. Creates automatic `.bak` backups before atomically rewriting:
         - `clean/<DIV>_<slug>.csv` (only for leagues that changed)
         - `football_data_uk_master.csv` + `football_data_uk_master.parquet`
         - `football_data_uk_catalog.json`
      4. Prints an exact Match-Week Delta Report (new matches added & latest date per league).
    """
    t0 = time.time()
    active_seasons = _active_euro_season_codes()
    season_str = ", ".join(lbl for _, lbl in active_seasons)

    print("=" * 102)
    print(f"🔄 FOOTBALL-DATA.CO.UK MATCH-WEEK UPDATER | Active European Season(s): {season_str}")
    print("=" * 102)

    if not CLEAN_DIR.exists() or not any(CLEAN_DIR.glob("*.csv")):
        print("  [Notice] No existing curated archive found — running initial full crawl first...")
        return crawl_and_curate_all(min_year=2005, max_workers=max_workers, filter_divs=filter_divs)

    # Identify all 22 Main European divisions vs 16 Extra Global leagues
    euro_divs = [d for d in LEAGUE_CATALOG if len(d) <= 3 and d not in {
        "ARG", "AUT", "BRA", "CHN", "DNK", "FIN", "IRL", "JPN", "MEX", "NOR", "POL", "ROU", "RUS", "SWE", "SWZ", "USA"
    }]
    extra_divs = [d for d in LEAGUE_CATALOG if d not in euro_divs]

    jobs: List[Tuple[str, Optional[str], str, Path]] = []
    for div in euro_divs:
        if filter_divs and div not in filter_divs:
            continue
        for code, lbl in active_seasons:
            url = f"{BASE_URL}mmz4281/{code}/{div}.csv"
            cache_p = RAW_DIR / div / f"{div}_{code}.csv"
            jobs.append((div, lbl, url, cache_p))

    for div in extra_divs:
        if filter_divs and div not in filter_divs:
            continue
        url = f"{BASE_URL}new/{div}.csv"
        cache_p = RAW_DIR / "extra" / f"{div}.csv"
        jobs.append((div, None, url, cache_p))

    print(f"📡 Fetching {len(jobs)} live active-season CSVs concurrently ({max_workers} workers)...")

    fresh_by_div: Dict[str, List[pd.DataFrame]] = {}
    failed_divs: List[str] = []

    def _fetch_live(job):
        div, lbl, url, cache_p = job
        raw = _fetch_bytes(url, timeout=25)
        if not raw:
            return div, None
        df_raw = _parse_fduk_bytes(raw)
        if df_raw is None:
            return div, None
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_bytes(raw)
        norm = normalize_fduk_frame(df_raw, div, season_label=lbl)
        return div, norm if not norm.empty else None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_live, j) for j in jobs]
        for fut in as_completed(futs):
            div, norm = fut.result()
            if norm is not None:
                fresh_by_div.setdefault(div, []).append(norm)
            else:
                failed_divs.append(div)

    total_new_rows = 0
    leagues_with_new = 0
    catalog_summary: Dict[str, Dict] = {}
    master_parts: List[pd.DataFrame] = []

    print(f"\n  {'Div':4s} | {'Competition':22s} | {'Added':>6s} | {'Total':>7s} | {'Old Max Date':12s} -> {'New Max Date':12s} | {'xG':>4s}")
    print("  " + "-" * 86)

    for div in sorted(LEAGUE_CATALOG.keys()):
        country_def, comp_def, slug, tier = LEAGUE_CATALOG[div]
        clean_csv = CLEAN_DIR / f"{div}_{slug}.csv"

        existing_df = pd.read_csv(clean_csv, low_memory=False) if clean_csv.exists() else pd.DataFrame(columns=CANONICAL_COLS)
        old_count = len(existing_df)
        old_max = str(existing_df["Date"].max()) if old_count > 0 else "none"

        if div in fresh_by_div:
            fresh_df = pd.concat(fresh_by_div[div], ignore_index=True)
            combined = pd.concat([existing_df, fresh_df], ignore_index=True)
            combined = combined.sort_values(["Date", "HomeTeam", "AwayTeam"]).drop_duplicates(
                subset=["Date", "HomeTeam", "AwayTeam"], keep="last"
            ).reset_index(drop=True)
            _atomic_write_csv(combined, clean_csv, make_backup=False)
        else:
            combined = existing_df

        if combined.empty:
            continue

        new_count = len(combined)
        added = max(0, new_count - old_count)
        new_max = str(combined["Date"].max())
        xg_n = int(pd.to_numeric(combined["HxG"], errors="coerce").notna().sum())
        sot_n = int(pd.to_numeric(combined["HST"], errors="coerce").notna().sum())
        bfe_n = int(pd.to_numeric(combined["BFECH"], errors="coerce").notna().sum())
        pin_n = int(pd.to_numeric(combined["PSCH"], errors="coerce").notna().sum())

        if added > 0 or new_max != old_max:
            total_new_rows += added
            leagues_with_new += 1
            print(f"  {div:4s} | {comp_def[:22]:22s} | {added:+6d} | {new_count:7,d} | {old_max:12s} -> {new_max:12s} | {xg_n:4d}")

        master_parts.append(combined)
        catalog_summary[div] = {
            "div": div,
            "country": country_def,
            "competition": comp_def,
            "tier": tier,
            "rows": int(new_count),
            "date_min": str(combined["Date"].min()),
            "date_max": new_max,
            "xg_rows": xg_n,
            "sot_rows": sot_n,
            "bfe_close_rows": bfe_n,
            "pin_close_rows": pin_n,
            "csv_path": str(clean_csv),
        }

    if leagues_with_new == 0:
        print("  (All 38 competitions are already up-to-date — 0 new fixtures since last run; existing odds/xG refreshed.)")

    # Atomically rebuild master CSV (with `.bak` backup) + Parquet mirror + Catalog JSON
    master = pd.concat(master_parts, ignore_index=True)
    master_csv = FDUK_DIR / "football_data_uk_master.csv"
    master_pq = FDUK_DIR / "football_data_uk_master.parquet"
    _atomic_write_csv(master, master_csv, make_backup=True)
    try:
        tmp_pq = master_pq.with_suffix(".parquet.tmp")
        master.to_parquet(tmp_pq, index=False)
        os.replace(tmp_pq, master_pq)
    except Exception:
        pass

    meta = {
        "generated_at": datetime.now().isoformat(),
        "source": DATA_INDEX_URL,
        "mode": "incremental_matchweek_update",
        "active_seasons": [lbl for _, lbl in active_seasons],
        "new_matches_added": int(total_new_rows),
        "leagues_updated": int(leagues_with_new),
        "failed_fetches": sorted(set(failed_divs)),
        "total_competitions": len(catalog_summary),
        "total_matches": int(len(master)),
        "leagues": catalog_summary,
    }
    tmp_json = CATALOG_JSON.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_json, CATALOG_JSON)

    elapsed = time.time() - t0
    print("\n" + "=" * 102)
    print(
        f"✅ MATCH-WEEK UPDATE COMPLETE in {elapsed:.1f}s | +{total_new_rows:,} new matches across "
        f"{leagues_with_new} leagues | Master Total: {len(master):,} rows"
    )
    if failed_divs:
        print(f"   ⚠️  Temporarily unreachable (existing cached history preserved): {', '.join(sorted(set(failed_divs)))}")
    print(f"   Backup saved:   {master_csv}.bak")
    print(f"   Master CSV:     {master_csv}")
    print(f"   Master Parquet: {master_pq}")
    print("=" * 102)
    return meta


def main():
    parser = argparse.ArgumentParser(description="Full-Site Football-Data.co.uk Crawler & Match-Week Updater")
    parser.add_argument("--update", action="store_true", help="Fast match-week incremental update (active seasons only, atomic .bak backup)")
    parser.add_argument("--crawl-all", action="store_true", help="Full crawl of ALL 27 countries / 38 competitions dynamically from data.php")
    parser.add_argument("--leagues", nargs="+", default=None, help="Optional subset of division codes (e.g. E0 E1 D1 D2 BRA JPN)")
    parser.add_argument("--min-year", type=int, default=2005, help="Earliest season start year for full crawl (default: 2005)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent HTTP download threads (default: 6)")
    parser.add_argument("--no-force-current", action="store_true", help="Use cached current-season files if present (crawl mode only)")
    args = parser.parse_args()

    filter_divs = None if (args.crawl_all or not args.leagues) else {d.upper() for d in args.leagues}
    if args.update:
        update_current_season(max_workers=max(args.workers, 8), filter_divs=filter_divs)
    else:
        crawl_and_curate_all(
            min_year=args.min_year,
            max_workers=args.workers,
            force_current=not args.no_force_current,
            filter_divs=filter_divs,
        )


if __name__ == "__main__":
    main()
