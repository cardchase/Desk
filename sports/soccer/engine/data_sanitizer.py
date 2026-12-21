"""
sports/soccer/engine/data_sanitizer.py
========================================================================================
Institutional FDUK-Free Dataset Hygiene, `/h2h/` Bleed Purger & Odds Integrity Sanitizer
========================================================================================
Operates 100% autonomously from the Central Historical Database (`soccer_historical.csv`
and its auto-synced fast Zstd mirror `soccer_historical.parquet`). ZERO external FDUK
dependency anywhere in this module.

Enforces:
  1. Exact 54-Competition Green Tier matching (`competition_registry.py`) — recovers
     season-suffixed rows (`Serie A 2020/2021`, `Bundesliga 2025/2026`, `Ligue 1 2025/2026`)
     while blocking 100% of Youth/Women/Reserve/Non-League bleed (`Premier League 2`,
     `Southern Premier League`, `Serie A Women`, etc.).
  2. Global Team-Alias Canonicalization BEFORE deduplication and roster pruning.
  3. Mathematical Odds Integrity (`sanitize_odds_dataframe`) — enforces realistic retail
     overrounds (`[2.0%, 18.0%]` 2-way; `[1.5%, 22.0%]` 3-way), eliminates `1.0%–1.99%`
     legacy collapsed-accordion synthetic arbitrage, blocks `BTTS == DNB/1X2`, `OU25 == 1X2`,
     and `BTTS > 6.50`. Corrupt cells become `NaN` (`PASS` — strict Zero-Imputation).
  4. `±2`-Day Timezone Duplicate Collapser (`AEST UTC+11` vs `GMT/CET` midnight shifts),
     preserving canonical competition URLs and richest valid odds rows.
  5. FDUK-Free Graph-Core Roster & Round-Robin `/h2h/` Bleed Purger:
     - Strips Extra-Time, Knockout, and July off-season friendly bleed.
     - Identifies each season's true member clubs via two-pass core-opponent connectivity
       (eliminating promoted clubs' prior-season Championship / Serie B / Eerste Divisie /
       J2 `/h2h/` cliques without dropping sparse relegated clubs).
     - Enforces round-robin ordered-pair meeting caps (`max_ordered_meetings = 1` in double
       round-robin leagues) scored by matchday cohort synchrony, stripping domestic cup,
       Supercup, and UEFA midweek collisions between fellow top-flight clubs.
  6. Cross-Competition Metabolic Rest Shadow Index (`build_metabolic_rest_index`): extracts
     all competitive match dates (incl. Cups & UEFA) per club from `soccer_historical` so
     fatigue/rest trackers reflect true 3-day midweek turnarounds without polluting league
     training targets.
========================================================================================
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import polars as pl

from sports.soccer.engine.competition_registry import (
    CompetitionSpec,
    SPECS_BY_ID,
    get_competition_spec,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
MASTER_CSV_PATH = WORKSPACE_ROOT / "sports/soccer/data/soccer_historical.csv"
MASTER_PARQUET_PATH = WORKSPACE_ROOT / "sports/soccer/data/soccer_historical.parquet"
MASTER_PARQUET_META = WORKSPACE_ROOT / "sports/soccer/data/.soccer_historical_parquet.meta"

NUMERIC_SCHEMA_COLS: List[str] = [
    "FT_HomeScore", "FT_AwayScore", "HT_HomeScore", "HT_AwayScore",
    "SH_HomeScore", "SH_AwayScore", "ET_HomeScore", "ET_AwayScore",
    "Penalties_HomeScore", "Penalties_AwayScore",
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
    "DC_2H_1X", "DC_2H_12", "DC_2H_X2",
]

# Global canonical team-alias dictionary (lowercase key -> canonical display name)
GLOBAL_TEAM_ALIASES: Dict[str, str] = {
    # England
    "man city": "Manchester City", "manchester city": "Manchester City",
    "man united": "Manchester Utd", "manchester united": "Manchester Utd", "man utd": "Manchester Utd", "manchester utd": "Manchester Utd",
    "newcastle": "Newcastle", "newcastle utd": "Newcastle", "newcastle united": "Newcastle",
    "nott'm forest": "Nottingham", "nottingham forest": "Nottingham", "nottingham": "Nottingham",
    "sheffield united": "Sheffield Utd", "sheffield utd": "Sheffield Utd",
    "sheffield wed": "Sheffield Wed", "sheffield wednesday": "Sheffield Wed",
    "tottenham": "Tottenham", "tottenham hotspur": "Tottenham", "spurs": "Tottenham",
    "west ham": "West Ham", "west ham united": "West Ham", "west ham utd": "West Ham",
    "west brom": "West Brom", "west bromwich": "West Brom", "west bromwich albion": "West Brom",
    "wolves": "Wolves", "wolverhampton": "Wolves", "wolverhampton wanderers": "Wolves",
    "brighton": "Brighton", "brighton & hove albion": "Brighton", "brighton and hove albion": "Brighton",
    "leicester": "Leicester", "leicester city": "Leicester",
    "leeds": "Leeds", "leeds united": "Leeds", "leeds utd": "Leeds",
    "norwich": "Norwich", "norwich city": "Norwich",
    "ipswich": "Ipswich", "ipswich town": "Ipswich",
    "luton": "Luton", "luton town": "Luton",
    "cardiff": "Cardiff", "cardiff city": "Cardiff",
    "swansea": "Swansea", "swansea city": "Swansea",
    "stoke": "Stoke", "stoke city": "Stoke",
    "hull": "Hull", "hull city": "Hull",
    "qpr": "QPR", "queens park rangers": "QPR",
    "blackburn": "Blackburn", "blackburn rovers": "Blackburn",
    "bolton": "Bolton", "bolton wanderers": "Bolton",
    "wigan": "Wigan", "wigan athletic": "Wigan",
    "birmingham": "Birmingham", "birmingham city": "Birmingham",
    "huddersfield": "Huddersfield", "huddersfield town": "Huddersfield",
    "charlton": "Charlton", "charlton athletic": "Charlton",
    "derby": "Derby", "derby county": "Derby",
    "bournemouth": "Bournemouth", "afc bournemouth": "Bournemouth",
    "coventry": "Coventry", "coventry city": "Coventry",
    "middlesbrough": "Middlesbrough", "preston": "Preston", "preston north end": "Preston",
    # Italy
    "inter": "Inter", "internazionale": "Inter", "inter milan": "Inter",
    "milan": "AC Milan", "ac milan": "AC Milan",
    "roma": "AS Roma", "as roma": "AS Roma",
    "verona": "Verona", "hellas verona": "Verona",
    "spal": "SPAL", "spal 2013": "SPAL",
    "entella": "Virtus Entella", "virtus entella": "Virtus Entella",
    "l.r. vicenza": "Vicenza", "lr vicenza": "Vicenza", "vicenza": "Vicenza", "vicenza virtus": "Vicenza",
    # Germany
    "bayern": "Bayern Munich", "bayern munich": "Bayern Munich", "bayern munchen": "Bayern Munich",
    "dortmund": "Dortmund", "borussia dortmund": "Dortmund",
    "leverkusen": "Bayer Leverkusen", "bayer leverkusen": "Bayer Leverkusen",
    "m'gladbach": "B. Monchengladbach", "monchengladbach": "B. Monchengladbach", "b. monchengladbach": "B. Monchengladbach", "borussia monchengladbach": "B. Monchengladbach",
    "rb leipzig": "RB Leipzig", "leipzig": "RB Leipzig",
    "ein frankfurt": "Eintracht Frankfurt", "eintracht frankfurt": "Eintracht Frankfurt", "frankfurt": "Eintracht Frankfurt",
    "mainz": "Mainz", "mainz 05": "Mainz", "fsv mainz 05": "Mainz",
    "koln": "FC Koln", "fc koln": "FC Koln",
    "st. pauli": "St. Pauli", "fc st. pauli": "St. Pauli",
    # France
    "psg": "PSG", "paris sg": "PSG", "paris saint-germain": "PSG", "paris saint germain": "PSG",
    "marseille": "Marseille", "olympique marseille": "Marseille",
    "lyon": "Lyon", "olympique lyonnais": "Lyon",
    "st etienne": "Saint-Etienne", "saint-etienne": "Saint-Etienne", "saint etienne": "Saint-Etienne",
    # Spain
    "ath bilbao": "Athletic Club", "athletic bilbao": "Athletic Club", "athletic club": "Athletic Club",
    "ath madrid": "Atletico Madrid", "atletico madrid": "Atletico Madrid", "atl. madrid": "Atletico Madrid",
    "betis": "Real Betis", "real betis": "Real Betis",
    "sociedad": "Real Sociedad", "real sociedad": "Real Sociedad",
    "celta": "Celta Vigo", "celta vigo": "Celta Vigo",
    "espanol": "Espanyol", "espanyol": "Espanyol",
    # Netherlands
    "psv": "PSV", "psv eindhoven": "PSV",
    "az": "AZ Alkmaar", "az alkmaar": "AZ Alkmaar",
    "twente": "Twente", "fc twente": "Twente",
    "utrecht": "Utrecht", "fc utrecht": "Utrecht",
    "groningen": "Groningen", "fc groningen": "Groningen",
    "nijmegen": "NEC Nijmegen", "nec": "NEC Nijmegen", "nec nijmegen": "NEC Nijmegen",
    "zwolle": "PEC Zwolle", "pec zwolle": "PEC Zwolle",
    "sparta": "Sparta Rotterdam", "sparta rotterdam": "Sparta Rotterdam",
    "sittard": "Fortuna Sittard", "fortuna sittard": "Fortuna Sittard",
    "waalwijk": "RKC Waalwijk", "rkc waalwijk": "RKC Waalwijk",
    "almelo": "Heracles", "heracles": "Heracles", "heracles almelo": "Heracles",
    "breda": "NAC Breda", "nac breda": "NAC Breda",
    "tilburg": "Willem II", "willem ii": "Willem II",
    # Japan
    "shimizu s": "Shimizu S-Pulse", "shimizu s-pulse": "Shimizu S-Pulse",
    "v": "V-Varen Nagasaki", "v-varen nagasaki": "V-Varen Nagasaki",
    "yokohama f. marinos": "Yokohama F. Marinos", "yokohama marinos": "Yokohama F. Marinos",
    "kawasaki": "Kawasaki Frontale", "kawasaki frontale": "Kawasaki Frontale",
    "kashima": "Kashima Antlers", "kashima antlers": "Kashima Antlers",
    "urawa": "Urawa Reds", "urawa red diamonds": "Urawa Reds",
    "gamba": "Gamba Osaka", "gamba osaka": "Gamba Osaka",
    "cerezo": "Cerezo Osaka", "cerezo osaka": "Cerezo Osaka",
    "sanfrecce": "Sanfrecce Hiroshima", "sanfrecce hiroshima": "Sanfrecce Hiroshima",
    "nagoya": "Nagoya Grampus", "nagoya grampus": "Nagoya Grampus",
    # Norway
    "bodo/glimt": "Bodo/Glimt", "bodø/glimt": "Bodo/Glimt",
    "valerenga": "Valerenga", "vålerenga": "Valerenga",
    "stromsgodset": "Stromsgodset", "strømsgodset": "Stromsgodset",
    "lillestrom": "Lillestrom", "lillestrøm": "Lillestrom",
    "tromso": "Tromso", "tromsø": "Tromso",
}

# Legacy backward-compatibility rules dict
COMPETITION_RULES = {
    k: {"allowed_comps": [s.display_name.lower()], "min_year": s.min_year}
    for k, s in SPECS_BY_ID.items()
}


def canonicalize_team_name(name: str) -> str:
    """Normalizes club name spelling cleanly across OddsPortal `/h2h/` and `/results/` variants."""
    raw = re.sub(r"\s+", " ", str(name or "").strip())
    low = raw.lower()
    if low in GLOBAL_TEAM_ALIASES:
        return GLOBAL_TEAM_ALIASES[low]
    return raw


def load_master_historical_parquet(
    csv_path: Path = MASTER_CSV_PATH,
    parquet_path: Path = MASTER_PARQUET_PATH,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """
    Loads `soccer_historical.parquet` in ~0.15s, automatically and atomically refreshing
    it from `soccer_historical.csv` (read-only!) whenever the CSV file size or mtime changes.
    """
    csv_stat = csv_path.stat()
    sig = f"{csv_stat.st_size}:{csv_stat.st_mtime_ns}"
    needs_build = force_refresh or (not parquet_path.exists())
    if not needs_build and MASTER_PARQUET_META.exists():
        if MASTER_PARQUET_META.read_text(encoding="utf-8").strip() != sig:
            needs_build = True
    elif not needs_build and parquet_path.stat().st_mtime_ns < csv_stat.st_mtime_ns:
        needs_build = True

    if needs_build:
        df_pl = pl.read_csv(csv_path, infer_schema_length=0, ignore_errors=True)
        casts = [pl.col(c).cast(pl.Float64, strict=False) for c in NUMERIC_SCHEMA_COLS if c in df_pl.columns]
        df_pl = df_pl.with_columns(casts)
        tmp_pq = parquet_path.with_suffix(".parquet.tmp")
        df_pl.write_parquet(tmp_pq, compression="zstd")
        tmp_pq.replace(parquet_path)
        MASTER_PARQUET_META.write_text(sig, encoding="utf-8")
        return df_pl

    return pl.read_parquet(parquet_path)


def sanitize_odds_dataframe(
    df: pd.DataFrame,
    min_2way_overround: float = 1.02,
    max_2way_overround: float = 1.18,
    min_3way_overround: float = 1.015,
    max_3way_overround: float = 1.22,
) -> tuple[pd.DataFrame, dict]:
    """
    Vectorized mathematical odds sanitizer. Nulls out corrupted or legacy synthetic-arb
    cells (`< 2.0%` 2-way vig) strictly in place on a copy of `df`. Zero Imputation.
    """
    out = df.copy()
    stats = {
        "ou25_nulled": 0, "ou15_nulled": 0, "ou35_nulled": 0,
        "btts_nulled": 0, "1x2_nulled": 0, "dc_nulled": 0, "dnb_nulled": 0,
    }

    odds_cols = [
        "FT_HomeOdds", "FT_DrawOdds", "FT_AwayOdds",
        "1H_HomeOdds", "1H_DrawOdds", "1H_AwayOdds",
        "SH_HomeOdds", "SH_DrawOdds", "SH_AwayOdds",
        "OU05_Over", "OU05_Under", "OU15_Over", "OU15_Under",
        "OU25_Over", "OU25_Under", "OU35_Over", "OU35_Under", "OU45_Over", "OU45_Under",
        "BTTS_Yes", "BTTS_No", "BTTS_1H_Yes", "BTTS_1H_No", "BTTS_2H_Yes", "BTTS_2H_No",
        "DNB_Home", "DNB_Away",
        "DC_FT_1X", "DC_FT_12", "DC_FT_X2",
    ]
    for c in odds_cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    # 1. 1X2 check (FT, 1H, SH): overround in [1.5%, 22.0%]
    for prefix, key in [("FT", "1x2_nulled"), ("1H", None), ("SH", None)]:
        c1, cx, c2 = f"{prefix}_HomeOdds", f"{prefix}_DrawOdds", f"{prefix}_AwayOdds"
        if {c1, cx, c2}.issubset(out.columns):
            o1, ox, o2 = out[c1], out[cx], out[c2]
            present = o1.notna() | ox.notna() | o2.notna()
            inv = (1.0 / o1) + (1.0 / ox) + (1.0 / o2)
            bad = present & (
                o1.isna() | ox.isna() | o2.isna()
                | (o1 <= 1.01) | (ox <= 1.01) | (o2 <= 1.01)
                | (inv < min_3way_overround) | (inv > max_3way_overround)
            )
            if key:
                stats[key] = int(bad.sum())
            out.loc[bad, [c1, cx, c2]] = np.nan

    # 2. Totals ladder check (OU0.5..OU4.5): overround in [2.0%, 18.0%/20.0%], no 1X2 bleed, monotonicity
    for line, skey, max_ov in [
        ("05", None, max(1.20, max_2way_overround)),
        ("15", "ou15_nulled", max_2way_overround),
        ("25", "ou25_nulled", max_2way_overround),
        ("35", "ou35_nulled", max_2way_overround),
        ("45", None, max(1.20, max_2way_overround)),
    ]:
        co, cu = f"OU{line}_Over", f"OU{line}_Under"
        if {co, cu}.issubset(out.columns):
            oo, ou = out[co], out[cu]
            present = oo.notna() | ou.notna()
            inv = (1.0 / oo) + (1.0 / ou)
            bleed = (
                (oo == out["FT_HomeOdds"]) & (ou == out["FT_DrawOdds"])
                if {"FT_HomeOdds", "FT_DrawOdds"}.issubset(out.columns)
                else pd.Series(False, index=out.index)
            )
            bad = present & (
                oo.isna() | ou.isna() | (oo <= 1.005) | (ou <= 1.01)
                | (inv < min_2way_overround) | (inv > max_ov) | bleed
            )
            if skey:
                stats[skey] = int(bad.sum())
            out.loc[bad, [co, cu]] = np.nan

    # Enforce strict Totals monotonicity (OU0.5 < OU1.5 < OU2.5 < OU3.5 < OU4.5 Over odds)
    if {"OU05_Over", "OU15_Over"}.issubset(out.columns):
        bad_m0 = out["OU05_Over"].notna() & out["OU15_Over"].notna() & (out["OU05_Over"] >= out["OU15_Over"])
        out.loc[bad_m0, ["OU05_Over", "OU05_Under"]] = np.nan
    if {"OU15_Over", "OU25_Over"}.issubset(out.columns):
        bad_m1 = out["OU15_Over"].notna() & out["OU25_Over"].notna() & (out["OU15_Over"] >= out["OU25_Over"])
        out.loc[bad_m1, ["OU15_Over", "OU15_Under"]] = np.nan
    if {"OU25_Over", "OU35_Over"}.issubset(out.columns):
        bad_m2 = out["OU25_Over"].notna() & out["OU35_Over"].notna() & (out["OU25_Over"] >= out["OU35_Over"])
        out.loc[bad_m2, ["OU35_Over", "OU35_Under"]] = np.nan
    if {"OU35_Over", "OU45_Over"}.issubset(out.columns):
        bad_m3 = out["OU35_Over"].notna() & out["OU45_Over"].notna() & (out["OU35_Over"] >= out["OU45_Over"])
        out.loc[bad_m3, ["OU45_Over", "OU45_Under"]] = np.nan

    # 3. DNB check: overround in [2.0%, 18.0%]
    if {"DNB_Home", "DNB_Away"}.issubset(out.columns):
        dh, da = out["DNB_Home"], out["DNB_Away"]
        present = dh.notna() | da.notna()
        inv = (1.0 / dh) + (1.0 / da)
        bad = present & (
            dh.isna() | da.isna() | (dh <= 1.01) | (da <= 1.01)
            | (inv < min_2way_overround) | (inv > max_2way_overround)
        )
        stats["dnb_nulled"] = int(bad.sum())
        out.loc[bad, ["DNB_Home", "DNB_Away"]] = np.nan

    # 4. BTTS check (FT, 1H, 2H): overround in [2.0%, 18.0%/20.0%], no DNB/1X2 bleed
    if {"BTTS_Yes", "BTTS_No"}.issubset(out.columns):
        by, bn = out["BTTS_Yes"], out["BTTS_No"]
        present = by.notna() | bn.notna()
        inv = (1.0 / by) + (1.0 / bn)
        bleed_dnb = (
            (by == out["DNB_Home"]) & (bn == out["DNB_Away"])
            if {"DNB_Home", "DNB_Away"}.issubset(out.columns)
            else pd.Series(False, index=out.index)
        )
        bleed_1x2 = (
            (by == out["FT_HomeOdds"]) & (bn == out["FT_DrawOdds"])
            if {"FT_HomeOdds", "FT_DrawOdds"}.issubset(out.columns)
            else pd.Series(False, index=out.index)
        )
        bad = present & (
            by.isna() | bn.isna() | (by <= 1.01) | (bn <= 1.01)
            | (inv < min_2way_overround) | (inv > max_2way_overround)
            | (by > 6.50) | (bn > 6.50) | bleed_dnb | bleed_1x2
        )
        stats["btts_nulled"] = int(bad.sum())
        out.loc[bad, ["BTTS_Yes", "BTTS_No"]] = np.nan

    for hp in ("1H", "2H"):
        cy, cn = f"BTTS_{hp}_Yes", f"BTTS_{hp}_No"
        if {cy, cn}.issubset(out.columns):
            hy, hn = out[cy], out[cn]
            present = hy.notna() | hn.notna()
            inv = (1.0 / hy) + (1.0 / hn)
            bad_h = present & (
                hy.isna() | hn.isna() | (hy <= 1.05) | (hn <= 1.01)
                | (inv < min_2way_overround) | (inv > max(1.20, max_2way_overround))
                | (hy > 12.0) | (hn > 4.50)
            )
            if "BTTS_Yes" in out.columns:
                bad_h = bad_h | (hy.notna() & out["BTTS_Yes"].notna() & (hy <= out["BTTS_Yes"]))
            out.loc[bad_h, [cy, cn]] = np.nan

    # 5. Double Chance check: sum(1/odds) in [2.02, 2.38]
    if {"DC_FT_1X", "DC_FT_12", "DC_FT_X2"}.issubset(out.columns):
        d1x, d12, dx2 = out["DC_FT_1X"], out["DC_FT_12"], out["DC_FT_X2"]
        present = d1x.notna() | d12.notna() | dx2.notna()
        inv = (1.0 / d1x) + (1.0 / d12) + (1.0 / dx2)
        bad = present & (
            d1x.isna() | d12.isna() | dx2.isna()
            | (d1x <= 1.01) | (d12 <= 1.01) | (dx2 <= 1.01)
            | (inv < 2.02) | (inv > 2.38)
        )
        stats["dc_nulled"] = int(bad.sum())
        out.loc[bad, ["DC_FT_1X", "DC_FT_12", "DC_FT_X2"]] = np.nan

    return out, stats


def assign_season_bucket(dates: pd.Series, calendar_type: str) -> pd.Series:
    """Assigns integer season start year accurately (incl. COVID June-July 2020 extension)."""
    if calendar_type == "calendar_year":
        return dates.dt.year
    yr = dates.dt.year
    mo = dates.dt.month
    s = np.where(mo >= 8, yr, yr - 1)
    covid_ext = (yr == 2020) & ((mo <= 7) | ((mo == 8) & (dates.dt.day <= 10)))
    s = np.where(covid_ext, 2019, s)
    return pd.Series(s, index=dates.index)


def _collapse_timezone_duplicates(df: pd.DataFrame, max_day_gap: int = 2) -> Tuple[pd.DataFrame, int]:
    """
    Collapses `±2d` timezone-shifted duplicate rows of the exact same fixture
    `(HomeTeam, AwayTeam, FT_HomeScore, FT_AwayScore)` keeping the richest valid odds row.
    """
    if df.empty:
        return df, 0
    out = df.copy()
    qual = np.zeros(len(out), dtype=int)
    for col, w in [("FT_HomeOdds", 2), ("OU25_Over", 3), ("BTTS_Yes", 3), ("DC_FT_1X", 1), ("HT_HomeScore", 1)]:
        if col in out.columns:
            qual += out[col].notna().astype(int).values * w
    if "URL" in out.columns:
        qual += (~out["URL"].astype(str).str.contains("/h2h/", na=False)).astype(int).values * 4
    out["_qual"] = qual
    out = out.sort_values(["HomeTeam", "AwayTeam", "FT_HomeScore", "FT_AwayScore", "Date_Clean", "_qual"]).reset_index(drop=True)

    keep = np.ones(len(out), dtype=bool)
    for _, grp in out.groupby(["HomeTeam", "AwayTeam", "FT_HomeScore", "FT_AwayScore"], sort=False):
        if len(grp) <= 1:
            continue
        idxs = grp.index.to_numpy()
        dts = out.loc[idxs, "Date_Clean"].values
        quals = out.loc[idxs, "_qual"].values
        i = 0
        while i < len(idxs):
            j = i + 1
            cluster = [i]
            while j < len(idxs) and (pd.Timestamp(dts[j]) - pd.Timestamp(dts[cluster[-1]])).days <= max_day_gap:
                cluster.append(j)
                j += 1
            if len(cluster) > 1:
                best_k = max(cluster, key=lambda k: (quals[k], k))
                for k in cluster:
                    if k != best_k:
                        keep[idxs[k]] = False
            i = j

    dropped = int((~keep).sum())
    out = out[keep].drop(columns=["_qual"]).reset_index(drop=True)
    return out, dropped


def purge_domestic_h2h_bleed(
    df: pd.DataFrame,
    calendar_type: str = "europe_winter",
    expected_teams: Optional[int] = None,
    max_ordered_meetings: int = 1,
    allow_shootout_regulation: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """
    100% FDUK-Free Graph-Core Roster & Round-Robin Bleed Purger for domestic leagues.
    Strips lower-division `/h2h/` cliques, domestic cups, Supercups, UEFA midweek clashes,
    and off-season friendlies purely from network topology and round-robin invariants.
    """
    if df.empty or calendar_type == "continental":
        return df, {"et_or_offseason_dropped": 0, "roster_bleed_dropped": 0, "round_robin_cup_dropped": 0, "shootout_90m_restored": 0}

    out = df.copy()
    shootout_restored = 0

    # Restore 90-minute regulation draws when league uses post-90m tiebreak shootouts (e.g. J1/J2 2026)
    if allow_shootout_regulation and {"Penalties_HomeScore", "Penalties_AwayScore"}.issubset(out.columns):
        pk_h = pd.to_numeric(out["Penalties_HomeScore"], errors="coerce")
        pk_a = pd.to_numeric(out["Penalties_AwayScore"], errors="coerce")
        has_pk = pk_h.notna() & pk_a.notna() & ((out["FT_HomeScore"] - out["FT_AwayScore"]).abs() == 1)
        if has_pk.any():
            min_sc = np.minimum(out.loc[has_pk, "FT_HomeScore"], out.loc[has_pk, "FT_AwayScore"])
            out.loc[has_pk, "FT_HomeScore"] = min_sc
            out.loc[has_pk, "FT_AwayScore"] = min_sc
            shootout_restored = int(has_pk.sum())

    # 1. Drop Extra-Time / Knockout / July off-season friendly rows
    et_mask = pd.Series(False, index=out.index)
    if "Went_To_ET" in out.columns:
        et_mask |= out["Went_To_ET"].astype(str).str.lower().isin(["true", "1", "yes"])
    if "ET_HomeScore" in out.columns:
        et_mask |= pd.to_numeric(out["ET_HomeScore"], errors="coerce").notna()
    if not allow_shootout_regulation and "Penalties_HomeScore" in out.columns:
        et_mask |= pd.to_numeric(out["Penalties_HomeScore"], errors="coerce").notna()
    if calendar_type == "europe_winter":
        et_mask |= (out["Date_Clean"].dt.month == 7) & (out["Date_Clean"].dt.year != 2020)

    n_et = int(et_mask.sum())
    out = out[~et_mask].copy().reset_index(drop=True)
    if out.empty:
        return out, {"et_or_offseason_dropped": n_et, "roster_bleed_dropped": 0, "round_robin_cup_dropped": 0, "shootout_90m_restored": shootout_restored}

    qual = np.zeros(len(out), dtype=int)
    for col, w in [("FT_HomeOdds", 2), ("OU25_Over", 3), ("BTTS_Yes", 3), ("DC_FT_1X", 1), ("HT_HomeScore", 1)]:
        if col in out.columns:
            qual += out[col].notna().astype(int).values * w
    if "URL" in out.columns:
        qual += (~out["URL"].astype(str).str.contains("/h2h/", na=False)).astype(int).values * 5
    out["_qual"] = qual
    out["_season"] = assign_season_bucket(out["Date_Clean"], calendar_type)

    keep_mask = np.zeros(len(out), dtype=bool)
    n_roster_bleed = 0
    n_rr_bleed = 0

    for _, s_df in out.groupby("_season", sort=False):
        vc = pd.concat([s_df["HomeTeam"], s_df["AwayTeam"]]).value_counts()
        if len(vc) == 0:
            continue
        if expected_teams and len(vc) >= max(8, expected_teams // 2):
            ref_games = float(vc.iloc[min(len(vc) - 1, expected_teams // 2)])
        else:
            ref_games = float(np.percentile(vc.values, 75))

        # Pass 1: broad core filter (>= 32% of reference games keeps sparse relegated clubs!)
        core_1 = set(vc[vc >= max(2.0, 0.32 * ref_games)].index)
        sub_1 = s_df[s_df["HomeTeam"].isin(core_1) & s_df["AwayTeam"].isin(core_1)]
        if len(sub_1) > 0:
            vc2 = pd.concat([sub_1["HomeTeam"], sub_1["AwayTeam"]]).value_counts()
            opp_map: Dict[str, Set[str]] = {}
            for h_t, a_t in zip(sub_1["HomeTeam"], sub_1["AwayTeam"]):
                opp_map.setdefault(h_t, set()).add(a_t)
                opp_map.setdefault(a_t, set()).add(h_t)
            opp_s = pd.Series({k: len(v) for k, v in opp_map.items()})
            if expected_teams and len(vc2) > expected_teams:
                sc_df = pd.DataFrame({"g": vc2, "opp": opp_s}).fillna(0)
                sc_df["rk"] = sc_df["opp"] * 100 + sc_df["g"]
                core_clubs = set(sc_df.sort_values("rk", ascending=False).head(expected_teams).index)
            else:
                ref_opp = float(np.percentile(opp_s.values, 75)) if len(opp_s) else 1.0
                # True division club faces >= 38% of distinct core opponents; lower-tier /h2h/ bleed clique faces <= 3-4!
                core_clubs = {
                    t for t in vc2.index
                    if vc2[t] >= max(2.0, 0.32 * ref_games) and opp_s.get(t, 0) >= max(1.0, 0.38 * ref_opp)
                }
        else:
            core_clubs = core_1

        in_roster = s_df["HomeTeam"].isin(core_clubs) & s_df["AwayTeam"].isin(core_clubs)
        n_roster_bleed += int((~in_roster).sum())
        pure_s = s_df[in_roster].copy()
        if pure_s.empty:
            continue

        # Round-Robin Ordered Pair Cap scored by matchday cohort density & weekend alignment
        dts_s = pure_s["Date_Clean"].dt.floor("D")
        day_cnt = dts_s.value_counts()
        cohort = dts_s.map(
            lambda d: day_cnt.get(d, 0) + day_cnt.get(d - pd.Timedelta(days=1), 0) + day_cnt.get(d + pd.Timedelta(days=1), 0)
        )
        is_wknd = pure_s["Date_Clean"].dt.dayofweek.isin([4, 5, 6]).astype(int)
        pure_s["_rr_sc"] = pure_s["_qual"] * 10 + cohort * 3 + is_wknd * 4
        kept = pure_s.sort_values("_rr_sc", ascending=False).groupby(["HomeTeam", "AwayTeam"], sort=False).head(max_ordered_meetings)
        n_rr_bleed += len(pure_s) - len(kept)
        keep_mask[kept.index.to_numpy()] = True

    out = out[keep_mask].drop(columns=["_qual", "_season"]).reset_index(drop=True)
    return out, {
        "et_or_offseason_dropped": n_et,
        "roster_bleed_dropped": n_roster_bleed,
        "round_robin_cup_dropped": n_rr_bleed,
        "shootout_90m_restored": shootout_restored,
    }


def sanitize_league_dataset(
    df: pd.DataFrame,
    league_key: str,
    purge_h2h_bleed: bool = True,
    min_year_override: Optional[int] = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Full institutional FDUK-free sanitation pipeline for a single league DataFrame:
      1. Robust Date_Clean parsing & score validation.
      2. Exact 54-Green-Tier competition regex purity & minimum year filter.
      3. Team-alias canonicalization (`Man Utd` -> `Manchester Utd`, `Entella` -> `Virtus Entella`).
      4. Mathematical odds integrity enforcement (`[2.0%, 18.0%]` 2-way; `[1.5%, 22.0%]` 3-way).
      5. `±2`-day timezone duplicate collapsing.
      6. Graph-core roster & round-robin `/h2h/` bleed purging (domestic leagues).
      7. Strict chronological sorting.
    """
    out = df.copy()
    initial_n = len(out)
    spec: Optional[CompetitionSpec] = SPECS_BY_ID.get(str(league_key).strip().lower())

    if "Date_Clean" in out.columns and out["Date_Clean"].notna().sum() > 0.9 * max(1, len(out)):
        out["Date_Clean"] = pd.to_datetime(out["Date_Clean"], format="mixed", errors="coerce")
    elif "Date_Parsed" in out.columns and out["Date_Parsed"].notna().sum() > 0.9 * max(1, len(out)):
        out["Date_Clean"] = pd.to_datetime(out["Date_Parsed"], format="mixed", errors="coerce")
    else:
        out["Date_Clean"] = pd.to_datetime(out["Date"], format="mixed", errors="coerce")

    out["HomeTeam"] = out["HomeTeam"].map(canonicalize_team_name)
    out["AwayTeam"] = out["AwayTeam"].map(canonicalize_team_name)
    out["FT_HomeScore"] = pd.to_numeric(out["FT_HomeScore"], errors="coerce")
    out["FT_AwayScore"] = pd.to_numeric(out["FT_AwayScore"], errors="coerce")
    out = out.dropna(subset=["Date_Clean", "FT_HomeScore", "FT_AwayScore"]).copy()
    out = out[out["HomeTeam"] != out["AwayTeam"]].copy()
    out["FT_HomeScore"] = out["FT_HomeScore"].astype(int)
    out["FT_AwayScore"] = out["FT_AwayScore"].astype(int)

    comp_dropped = 0
    year_dropped = 0
    if spec is not None:
        if "Country" in out.columns:
            c_ok = out["Country"].fillna("").astype(str).str.strip().str.lower() == spec.country.lower()
            comp_dropped += int((~c_ok).sum())
            out = out[c_ok].copy()
        if "Competition" in out.columns and len(out) > 0:
            comp_norm = out["Competition"].fillna("").astype(str).str.strip().str.lower()
            keep_comp = pd.Series(False, index=out.index)
            for pat in spec.allowed_comp_regexes:
                keep_comp = keep_comp | comp_norm.str.match(pat, case=False, na=False)
            comp_dropped += int((~keep_comp).sum())
            out = out[keep_comp].copy()

        min_yr = min_year_override if min_year_override is not None else spec.min_year
        if spec.calendar_type == "europe_winter":
            keep_yr = out["Date_Clean"] >= pd.Timestamp(f"{min_yr}-07-15")
        else:
            keep_yr = out["Date_Clean"].dt.year >= min_yr
        year_dropped = int((~keep_yr).sum())
        out = out[keep_yr].copy()

    # Sanitize odds mathematically BEFORE deduplication so richest clean row wins
    out, odds_stats = sanitize_odds_dataframe(out)

    # Collapse +-2d timezone duplicates (includes exact same-day duplicates)
    out, tz_dups = _collapse_timezone_duplicates(out, max_day_gap=2)

    # Purge /h2h/ cross-competition bleed without FDUK
    bleed_stats = {"et_or_offseason_dropped": 0, "roster_bleed_dropped": 0, "round_robin_cup_dropped": 0, "shootout_90m_restored": 0}
    if purge_h2h_bleed and spec is not None and spec.calendar_type != "continental":
        out, bleed_stats = purge_domestic_h2h_bleed(
            out,
            calendar_type=spec.calendar_type,
            expected_teams=spec.expected_teams,
            max_ordered_meetings=spec.max_ordered_meetings,
            allow_shootout_regulation=spec.allow_shootout_regulation,
        )

    # Strict chronological sort
    sort_cols = ["Date_Clean"]
    if "Time" in out.columns:
        out["_t_sort"] = out["Time"].fillna("15:00").astype(str)
        sort_cols.append("_t_sort")
    sort_cols.extend(["HomeTeam", "AwayTeam"])
    out = out.sort_values(sort_cols).reset_index(drop=True)
    if "_t_sort" in out.columns:
        out = out.drop(columns=["_t_sort"])

    if spec is not None:
        out["Competition"] = spec.display_name

    report = {
        "league": league_key,
        "initial_rows": initial_n,
        "final_rows": len(out),
        "comp_dropped": comp_dropped,
        "year_dropped": year_dropped,
        "dups_dropped": tz_dups,
        **bleed_stats,
        **odds_stats,
    }
    return out, report


def extract_clean_competition_from_ssot(
    league_key_or_country: str,
    competition: Optional[str] = None,
    min_year_override: Optional[int] = None,
) -> Tuple[CompetitionSpec, pd.DataFrame, dict]:
    """
    One-call FDUK-free extractor from `soccer_historical.parquet` -> sanitized, bleed-free
    chronological DataFrame ready for Law 1 3-way partitioning.
    """
    spec = get_competition_spec(league_key_or_country, competition)
    df_pl = load_master_historical_parquet()
    c_target = spec.country.lower()
    sub_pl = df_pl.filter(pl.col("Country").str.strip_chars().str.to_lowercase() == c_target)
    raw_pd = sub_pl.to_pandas()
    clean_df, report = sanitize_league_dataset(raw_pd, spec.league_key, purge_h2h_bleed=True, min_year_override=min_year_override)
    return spec, clean_df, report


def build_metabolic_rest_index(teams: Set[str], min_year: int = 2012) -> Dict[str, List[pd.Timestamp]]:
    """
    Extracts all official competitive match dates (including Domestic Cups & UEFA) per club
    from `soccer_historical.parquet` so rest/fatigue features capture true 3-day midweek turnarounds.
    """
    if not teams:
        return {}
    df_pl = load_master_historical_parquet()
    sub = df_pl.select(["Date", "HomeTeam", "AwayTeam"]).to_pandas()
    sub["dt"] = pd.to_datetime(sub["Date"], format="mixed", errors="coerce")
    sub = sub.dropna(subset=["dt"])
    sub = sub[sub["dt"].dt.year >= min_year]
    sub["h"] = sub["HomeTeam"].map(canonicalize_team_name)
    sub["a"] = sub["AwayTeam"].map(canonicalize_team_name)
    rel = sub[sub["h"].isin(teams) | sub["a"].isin(teams)]

    cal: Dict[str, Set[pd.Timestamp]] = {t: set() for t in teams}
    for h_t, a_t, dt in zip(rel["h"], rel["a"], rel["dt"]):
        d_floor = pd.Timestamp(dt).floor("D")
        if h_t in cal:
            cal[h_t].add(d_floor)
        if a_t in cal:
            cal[a_t].add(d_floor)
    return {t: sorted(dts) for t, dts in cal.items()}
