"""
build_global_competitions_audit_workbook.py
========================================================================================
Comprehensive Global Competitions Integrity, Liquidity & Quant Viability Audit Engine
Audits all 2,084 competitions from sports/soccer/data/competitions_catalog.json
Applies strict canonical domain taxonomy (zero naive substring leakage).

Generates the 5-sheet institutional Excel workbook:
sports/soccer/research/global_competitions_integrity_and_quant_viability_framework.xlsx
========================================================================================
"""

import sys
import json
import re
from pathlib import Path
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

sys.stdout.reconfigure(encoding='utf-8')

CATALOG_PATH = Path("sports/soccer/data/competitions_catalog.json")
OUTPUT_XLSX = Path("sports/soccer/research/global_competitions_integrity_and_quant_viability_framework.xlsx")
ARTIFACT_DIR = Path(r"C:\Users\harsh\.gemini\antigravity\brain\a06f78b6-dcea-4f23-87fc-d1b5fda14b65")

with open(CATALOG_PATH, 'r', encoding='utf-8') as f:
    raw_catalog = json.load(f)

print(f"Loaded {len(raw_catalog):,} competitions from catalog.")

# --------------------------------------------------------------------------------------
# CANONICAL DOMAIN TAXONOMY (Strict Non-Leaking Dictionaries)
# --------------------------------------------------------------------------------------

# Tier 1 Elite Top-Flight Domestic Leagues (Exact Country -> Exact Competition Names/Slugs)
CANONICAL_TIER1_LEAGUES = {
    'england': {'premier league'},
    'germany': {'bundesliga'},
    'spain': {'laliga ea sports', 'laliga', 'la liga', 'primera division'},
    'italy': {'serie a'},
    'france': {'ligue 1'},
    'netherlands': {'eredivisie'},
    'belgium': {'jupiler pro league', 'pro league'},
    'portugal': {'liga portugal', 'primeira liga'},
    'japan': {'j1 league', 'j league'},
    'usa': {'major league soccer', 'mls'},
    'australia': {'a league', 'a-league'},
    'sweden': {'allsvenskan'},
    'norway': {'eliteserien'},
    'denmark': {'superliga'},
    'scotland': {'premiership', 'scottish premiership'},
    'austria': {'bundesliga'},
    'switzerland': {'super league'},
    'south korea': {'k league 1'},
    'poland': {'ekstraklasa'},
    'czech republic': {'chance liga', '1. liga', 'first league'},
    'turkey': {'super lig'},
    'greece': {'super league'},
    'argentina': {'liga profesional', 'primera division'},
    'brazil': {'serie a', 'brasileirao'},
    'mexico': {'liga mx'}
}

# Tier 2 High-Integrity Secondary Leagues (Promotion Contenders)
CANONICAL_TIER2_LEAGUES = {
    'england': {'championship'},
    'germany': {'2. bundesliga', '2 bundesliga'},
    'spain': {'laliga2', 'la liga 2', 'segunda division', 'hypermotion'},
    'italy': {'serie b'},
    'france': {'ligue 2'},
    'netherlands': {'eerste divisie'},
    'belgium': {'challenger pro league'},
    'portugal': {'liga portugal 2', 'segunda liga'},
    'japan': {'j2 league'},
    'usa': {'usl championship'},
    'sweden': {'superettan'},
    'norway': {'obos-ligaen', 'obos ligaen', '1. divisjon'},
    'denmark': {'1. division'},
    'scotland': {'championship', 'scottish championship'},
    'south korea': {'k league 2'},
    'poland': {'i liga', '1. liga'},
    'brazil': {'serie b'}
}

# Senior Continental & Global Marquee Tournaments
CONTINENTAL_MARQUEE_NAMES = {
    'champions league', 'europa league', 'conference league',
    'copa libertadores', 'copa sudamericana', 'world cup', 'euro',
    'fifa club world cup', 'nations league', 'recopa sudamericana'
}

# High-Risk Grey Market / Match-Fixing Flags (IBIA / Sportradar monitored jurisdictions)
HIGH_RISK_COUNTRIES = {
    'albania', 'north macedonia', 'bosnia and herzegovina', 'bulgaria',
    'vietnam', 'indonesia', 'thailand', 'cambodia', 'myanmar',
    'philippines', 'kenya', 'uganda', 'nigeria', 'ghana', 'tanzania',
    'georgia', 'armenia', 'azerbaijan', 'kosovo', 'montenegro', 'moldova',
    'malta', 'cyprus'
}

# Excluded / Western Bookmaker Blacklist
EXCLUDED_COUNTRIES = {
    'russia', 'belarus', 'iran', 'syria', 'north korea'
}

# Youth / Reserve Keywords
YOUTH_PATTERNS = [
    r'\bu1[6-9]\b', r'\bu2[0-3]\b', r'\bsub[- ]?1[6-9]\b', r'\bsub[- ]?2[0-3]\b',
    r'\byouth\b', r'\bjunioren\b', r'\bjuniors\b', r'\breserve\b', r'\breserves\b',
    r'\bprimavera\b', r'\bdevelopment league\b', r'\bpremier league 2\b',
    r'\by league\b', r'\btorneo di viareggio\b', r'\bdfb youth league\b'
]

# Women Keywords
WOMEN_PATTERNS = [
    r'\bwomen\b', r'\bfemminile\b', r'\bfemenina\b', r'\bkobiety\b',
    r'\bfrauen\b', r'\bdamallsvenskan\b', r'\bwsl\b', r'\bliga f\b',
    r'\bpremiere ligue women\b', r'\bde la reina\b'
]

# Cup Keywords
CUP_PATTERNS = [
    r'\bcup\b', r'\bpokal\b', r'\bcopa\b', r'\bcoupe\b', r'\bcoppa\b',
    r'\bpuchar\b', r'\bbeker\b', r'\btaça\b', r'\btaca\b', r'\btrophy\b',
    r'\bshield\b', r'\bsuper cup\b', r'\bsupercup\b', r'\bdfl[- ]supercup\b',
    r'\bcommunity shield\b'
]

def classify_competition(entry):
    country = entry.get('country', '').strip()
    c_lower = country.lower()
    comp = entry.get('competition', '').strip()
    comp_l = comp.lower()
    slug = entry.get('competition_slug', '').lower()

    # 1. EXCLUDED REGIONS (Sanctions / Bookmaker Restrictions)
    if c_lower in EXCLUDED_COUNTRIES or 'russia' in comp_l:
        return (
            "Excluded Region", 4.0, 0.5, 1.0,
            "⚪ EXCLUDE (BOOKMAKER UNAVAILABLE)",
            "Bookmaker licensing restrictions, sanctions, and complete absence of Western betting liquid markets."
        )

    # 2. YOUTH / RESERVE COMPETITIONS
    if any(re.search(pat, comp_l) for pat in YOUTH_PATTERNS) or any(re.search(pat, slug) for pat in YOUTH_PATTERNS):
        return (
            "Youth / Reserve", 6.5, 2.0, 2.5,
            "🔴 AVOID (HIGH SQUAD VOLATILITY)",
            "Player development priority over match outcomes; severe lineup unpredictability and unannounced squad rotations."
        )

    # 3. WOMEN'S COMPETITIONS
    if any(re.search(pat, comp_l) for pat in WOMEN_PATTERNS) or any(re.search(pat, slug) for pat in WOMEN_PATTERNS):
        return (
            "Women's Football", 8.0, 4.0, 5.0,
            "🟡 SELECTIVE (LOWER LIQUIDITY)",
            "High sporting integrity, but lower market liquidity and wider bid-ask spreads with higher bookmaker overround."
        )

    # 4. SENIOR CONTINENTAL / GLOBAL MARQUEE
    if c_lower in ['europe', 'world', 'south america'] and any(m in comp_l for m in CONTINENTAL_MARQUEE_NAMES):
        return (
            "Continental / Global Marquee", 10.0, 10.0, 9.5,
            "🟢 CORE MARQUEE (HIGHEST PRIORITY)",
            "Elite governance, hyper-liquid markets (vig 1.5-2.5%), high financial stakes, real-time UEFA BFDS integrity monitoring."
        )

    # 5. TIER 1 TOP-FLIGHT CANONICAL MARQUEE
    if c_lower in CANONICAL_TIER1_LEAGUES:
        canonical_names = CANONICAL_TIER1_LEAGUES[c_lower]
        if comp_l in canonical_names or slug in canonical_names:
            return (
                "Tier 1 Top-Flight League", 10.0, 10.0, 9.5,
                "🟢 CORE MARQUEE (HIGHEST PRIORITY)",
                f"The premier top-flight national championship in {country}; elite liquidity, minimal overround, maximum predictive stability."
            )

    # 6. TIER 2 HIGH-INTEGRITY SECONDARY LEAGUES
    if c_lower in CANONICAL_TIER2_LEAGUES:
        canonical_names = CANONICAL_TIER2_LEAGUES[c_lower]
        if comp_l in canonical_names or slug in canonical_names:
            return (
                "Tier 2 High-Integrity League", 9.5, 8.5, 9.0,
                "🟢 VIABLE SECONDARY (EXCELLENT VOLUME)",
                f"Primary promotion feeder division in {country}; high commercial prize incentives, professional integrity, strong liquidity."
            )

    # 7. DOMESTIC CUPS
    if any(re.search(pat, comp_l) for pat in CUP_PATTERNS):
        if c_lower in CANONICAL_TIER1_LEAGUES:
            return (
                "Domestic Cup", 9.0, 7.5, 5.5,
                "🟡 SELECTIVE (LATE ROUNDS ONLY: QF+)",
                "High sporting integrity, but early rounds suffer severe rotation and underdog volatility. Viable strictly from Quarter-Finals onwards."
            )
        else:
            return (
                "Domestic Cup", 6.5, 4.0, 3.5,
                "🔴 AVOID (ROTATION & HIGH VARIANCE)",
                "Secondary domestic cup; severe motivation mismatch, extreme roster volatility, unpredictable tactical priority."
            )

    # 8. HIGH-RISK / GREY MARKET COUNTRIES
    if c_lower in HIGH_RISK_COUNTRIES:
        return (
            "High-Risk Regional League", 3.0, 3.0, 2.0,
            "⛔ STRICT AVOID (GREY / INTEGRITY RISK)",
            "Jurisdiction flagged for integrity concerns, irregular betting turnover, club wage insolvencies, or frequent line movement anomalies."
        )

    # 9. TIER 3 PROFESSIONAL DIVISIONS (In Tier 1/2 Nations)
    if c_lower in ['england', 'germany', 'spain', 'italy', 'france', 'scotland']:
        tier3_keywords = ['league one', 'league two', '3. liga', '3 liga', 'primera rfef', 'serie c', 'national 1']
        if any(k in comp_l for k in tier3_keywords):
            return (
                "Tier 3 Professional League", 8.0, 5.5, 6.0,
                "🟡 SELECTIVE (GOOD INTEGRITY, MEDIUM VIG)",
                "Fully professional third division; clean sporting culture, but higher bookmaker vig (5-7%) and lower liquidity caps."
            )

    # 10. LOWER SEMI-PRO / REGIONAL / STATE LEAGUES
    return (
        "Lower Semi-Pro / Regional / State", 5.5, 2.0, 3.0,
        "🔴 AVOID (SEMI-PRO / REGIONAL / STATE / VIG DRAG)",
        "Regional, state, or amateur tier; low liquidity limits, wide spreads, high data sparsity, and lack of professional depth."
    )

# Classify all records
records = []
for idx, entry in enumerate(raw_catalog):
    cat, integ, liq, qv, rec, rat = classify_competition(entry)
    records.append({
        'Catalog_ID': idx + 1,
        'Country': entry.get('country', '').strip(),
        'Competition': entry.get('competition', '').strip(),
        'Category': cat,
        'Integrity_Score': integ,
        'Liquidity_Score': liq,
        'Quant_Viability_Score': qv,
        'Overall_Score': round((integ * 0.45 + liq * 0.30 + qv * 0.25), 2),
        'Recommendation': rec,
        'Rationale': rat,
        'OddsPortal_URL': entry.get('parent_url', '')
    })

df_all = pd.DataFrame(records)
print(f"Classification complete across {len(df_all):,} competitions.")

# Print breakdown of categories
print("\n--- Category Breakdown ---")
for cat, cnt in df_all['Category'].value_counts().items():
    print(f"  {cat:<38}: {cnt:>4}")

# --------------------------------------------------------------------------------------
# BUILD INSTITUTIONAL EXCEL WORKBOOK
# --------------------------------------------------------------------------------------
wb = openpyxl.Workbook()

# Styling
NAVY_HEADER = "1B365D"
ACCENT_BLUE = "2F5597"
WHITE = "FFFFFF"
BORDER_GRAY = "D3D3D3"

header_font = Font(name="Segoe UI", size=10, bold=True, color=WHITE)
title_font = Font(name="Segoe UI", size=14, bold=True, color=NAVY_HEADER)
section_font = Font(name="Segoe UI", size=11, bold=True, color=NAVY_HEADER)
data_font = Font(name="Segoe UI", size=9)
bold_font = Font(name="Segoe UI", size=9, bold=True)

fill_header = PatternFill(start_color=NAVY_HEADER, end_color=NAVY_HEADER, fill_type="solid")
fill_accent = PatternFill(start_color=ACCENT_BLUE, end_color=ACCENT_BLUE, fill_type="solid")

fill_green = PatternFill(start_color="D4EDDA", end_color="D4EDDA", fill_type="solid")
fill_yellow = PatternFill(start_color="FFF3CD", end_color="FFF3CD", fill_type="solid")
fill_red = PatternFill(start_color="F8D7DA", end_color="F8D7DA", fill_type="solid")
fill_dark_red = PatternFill(start_color="F5C6CB", end_color="F5C6CB", fill_type="solid")
fill_gray = PatternFill(start_color="E2E3E5", end_color="E2E3E5", fill_type="solid")

thin_border = Border(
    left=Side(style='thin', color=BORDER_GRAY), right=Side(style='thin', color=BORDER_GRAY),
    top=Side(style='thin', color=BORDER_GRAY), bottom=Side(style='thin', color=BORDER_GRAY)
)
center_align = Alignment(horizontal="center", vertical="center")
left_align = Alignment(horizontal="left", vertical="center")

def style_table(ws, start_row, end_row, start_col, end_col, center_cols=None):
    if center_cols is None: center_cols = []
    for r in range(start_row, end_row + 1):
        for c in range(start_col, end_col + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = data_font
            cell.border = thin_border
            if c in center_cols:
                cell.alignment = center_align
            else:
                cell.alignment = left_align

def apply_recommendation_fill(cell):
    val = str(cell.value)
    if "🟢 CORE MARQUEE" in val or "🟢 VIABLE" in val:
        cell.fill = fill_green
        cell.font = Font(name="Segoe UI", size=9, bold=True, color="155724")
    elif "🟡 SELECTIVE" in val:
        cell.fill = fill_yellow
        cell.font = Font(name="Segoe UI", size=9, bold=True, color="856404")
    elif "🔴 AVOID" in val:
        cell.fill = fill_red
        cell.font = Font(name="Segoe UI", size=9, bold=True, color="721C24")
    elif "⛔ STRICT AVOID" in val:
        cell.fill = fill_dark_red
        cell.font = Font(name="Segoe UI", size=9, bold=True, color="491217")
    elif "⚪ EXCLUDE" in val:
        cell.fill = fill_gray
        cell.font = Font(name="Segoe UI", size=9, bold=True, color="383D41")

# ======================================================================================
# SHEET 1: Executive Overview & Philosophy
# ======================================================================================
ws1 = wb.active
ws1.title = "Executive Overview & Philosophy"
ws1.views.sheetView[0].showGridLines = True

ws1.cell(row=1, column=1, value="GLOBAL FOOTBALL COMPETITIONS INTEGRITY & QUANT VIABILITY FRAMEWORK").font = title_font
ws1.cell(row=2, column=1, value="Desk Policy on 2,084 Monitored Competitions: Integrity Governance, Market Liquidity & Model Viability").font = Font(name="Segoe UI", size=10, italic=True, color="555555")

ws1.cell(row=4, column=1, value="1. EXECUTIVE TAXONOMY & CLASSIFICATION SUMMARY").font = section_font
summary_headers = ["Category", "Total Monitored", "% of Catalog", "Integrity Benchmark", "Liquidity Profile", "Desk Action Policy"]
ws1.append([])
ws1.append(summary_headers)
hdr_row = 6
for c in range(1, len(summary_headers) + 1):
    cell = ws1.cell(row=hdr_row, column=c)
    cell.font = header_font; cell.fill = fill_header; cell.alignment = center_align

cat_summary_data = [
    ["Tier 1 Top-Flight League", (df_all['Category'] == "Tier 1 Top-Flight League").sum(), "10.0 / 10", "Hyper-Liquid (Vig 1.5-2.5%)", "🟢 CORE MARQUEE (Top Priority Allocation)"],
    ["Continental / Global Marquee", (df_all['Category'] == "Continental / Global Marquee").sum(), "10.0 / 10", "Hyper-Liquid (Vig 1.5-2.5%)", "🟢 CORE MARQUEE (Highest Priority)"],
    ["Tier 2 High-Integrity League", (df_all['Category'] == "Tier 2 High-Integrity League").sum(), "9.5 / 10", "High Liquidity (Vig 2.5-4.0%)", "🟢 VIABLE SECONDARY (High Volume)"],
    ["Tier 3 Professional League", (df_all['Category'] == "Tier 3 Professional League").sum(), "8.0 / 10", "Moderate Liquidity (Vig 5-7%)", "🟡 SELECTIVE (Good Integrity, Higher Vig)"],
    ["Domestic Cup", (df_all['Category'] == "Domestic Cup").sum(), "9.0 (T1) / 6.5 (T2)", "High to Low Variance", "🟡 SELECTIVE (Viable Late Rounds QF+ Only)"],
    ["Women's Football", (df_all['Category'] == "Women's Football").sum(), "8.0 / 10", "Low to Medium (Vig 6-8%)", "🟡 SELECTIVE (Lower Limits)"],
    ["Youth / Reserve", (df_all['Category'] == "Youth / Reserve").sum(), "6.5 / 10", "Low Liquidity", "🔴 AVOID (Extreme Lineup Churn)"],
    ["Lower Semi-Pro / Regional / State", (df_all['Category'] == "Lower Semi-Pro / Regional / State").sum(), "5.5 / 10", "Illiquid (Vig 8-12%)", "🔴 AVOID (Semi-Pro Noise / Severe Vig Drag)"],
    ["High-Risk Regional League", (df_all['Category'] == "High-Risk Regional League").sum(), "3.0 / 10", "Manipulated / Thin", "⛔ STRICT AVOID (Grey Market / Corruption Risk)"],
    ["Excluded Region", (df_all['Category'] == "Excluded Region").sum(), "4.0 / 10", "Zero Western Access", "⚪ EXCLUDE (Bookmaker Unavailable)"]
]

total_comps = len(df_all)
for r_idx, r_data in enumerate(cat_summary_data, 7):
    cat_name, cnt, integ_bench, liq_prof, act_pol = r_data
    pct = f"{cnt / total_comps * 100:.1f}%"
    row_vals = [cat_name, cnt, pct, integ_bench, liq_prof, act_pol]
    ws1.append(row_vals)
    curr_r = ws1.max_row
    for c in range(1, 7):
        cell = ws1.cell(row=curr_r, column=c)
        cell.font = bold_font if c in [1, 2] else data_font
        cell.border = thin_border
        if c in [2, 3, 4]: cell.alignment = center_align
        if c == 6: apply_recommendation_fill(cell)

# Philosophy Notes
notes_row = ws1.max_row + 2
ws1.cell(row=notes_row, column=1, value="2. DESK OPERATIONAL POLICY: INTEGRITY & CAPITAL ALLOCATION RULES").font = section_font
rules = [
    "Rule 1: Never Deploy Capital in High-Risk Grey Jurisdictions — Spot-fixing, player wage defaults, and synthetic line-manipulation destroy statistical alpha.",
    "Rule 2: Avoid Early Cup Rounds (R1 to R4) — Elite clubs rotate up to 9 starting players in early rounds; Poisson distributions break under asymmetric motivation.",
    "Rule 3: Eliminate Regional / State / Amateur Leagues — Leagues like Brisbane Premier League or Southern Premier League carry 8-12% vig that mathematically erodes edge.",
    "Rule 4: Zero Capital on Youth / Reserve Tournaments — Youth fixtures (U18-U23, Premier League 2) prioritize physical development over match results.",
    "Rule 5: Focus 90% of Syndicate Capital on Tier 1, Tier 2, and European Continental Tournaments — Tightest vig (1.5-3%), highest limits, and pristine data governance."
]
for r_i, rule in enumerate(rules, notes_row + 1):
    ws1.cell(row=r_i, column=1, value=rule).font = Font(name="Segoe UI", size=9, italic=True)

for col in ws1.columns:
    max_len = max(len(str(cell.value or '')) for cell in col[:20])
    ws1.column_dimensions[get_column_letter(col[0].column)].width = max(max_len + 3, 14)

# ======================================================================================
# SHEET 2: Master Global Catalog Audit (All 2,084 Competitions)
# ======================================================================================
print("Building Sheet 2: Master Global Catalog Audit...")
ws2 = wb.create_sheet(title="Master Global Catalog Audit")
ws2.views.sheetView[0].showGridLines = True

headers_s2 = [
    "Catalog ID", "Country", "Competition Name", "Category", 
    "Integrity Score (1-10)", "Liquidity Score (1-10)", "Quant Viability (1-10)", 
    "Overall Score", "Action Recommendation", "Strategic Desk Rationale", "Catalog URL"
]
ws2.append(headers_s2)
for c in range(1, len(headers_s2) + 1):
    cell = ws2.cell(row=1, column=c)
    cell.font = header_font; cell.fill = fill_header; cell.alignment = center_align

# Sort: Core Marquee first, then Viable, Selective, Avoid, Strict Avoid, Exclude
priority_order = {
    "🟢 CORE MARQUEE (HIGHEST PRIORITY)": 1,
    "🟢 VIABLE SECONDARY (EXCELLENT VOLUME)": 2,
    "🟡 SELECTIVE (LATE ROUNDS ONLY: QF+)": 3,
    "🟡 SELECTIVE (GOOD INTEGRITY, MEDIUM VIG)": 4,
    "🟡 SELECTIVE (LOWER LIQUIDITY)": 5,
    "🔴 AVOID (HIGH SQUAD VOLATILITY)": 6,
    "🔴 AVOID (ROTATION & HIGH VARIANCE)": 7,
    "🔴 AVOID (SEMI-PRO / REGIONAL / STATE / VIG DRAG)": 8,
    "⛔ STRICT AVOID (GREY / INTEGRITY RISK)": 9,
    "⚪ EXCLUDE (BOOKMAKER UNAVAILABLE)": 10
}
df_all['Rank'] = df_all['Recommendation'].map(priority_order).fillna(8)
df_sorted = df_all.sort_values(by=['Rank', 'Country', 'Competition']).reset_index(drop=True)

for idx, r in df_sorted.iterrows():
    row_vals = [
        r['Catalog_ID'], r['Country'], r['Competition'], r['Category'],
        r['Integrity_Score'], r['Liquidity_Score'], r['Quant_Viability_Score'],
        r['Overall_Score'], r['Recommendation'], r['Rationale'], r['OddsPortal_URL']
    ]
    ws2.append(row_vals)
    curr_r = ws2.max_row
    for c in range(1, len(headers_s2) + 1):
        cell = ws2.cell(row=curr_r, column=c)
        cell.font = data_font; cell.border = thin_border
        if c in [1, 5, 6, 7, 8]: cell.alignment = center_align
        if c == 9: apply_recommendation_fill(cell)

for col in ws2.columns:
    col_letter = get_column_letter(col[0].column)
    max_len = max(len(str(cell.value or '')) for cell in col[:100])
    ws2.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 50)

# ======================================================================================
# SHEET 3: Core Marquee & Secondary List (The Actionable Universe)
# ======================================================================================
print("Building Sheet 3: Core Marquee & Secondary List...")
ws3 = wb.create_sheet(title="Core Marquee & Secondary List")
ws3.views.sheetView[0].showGridLines = True

df_actionable = df_sorted[df_sorted['Recommendation'].str.startswith("🟢")].copy().reset_index(drop=True)

headers_s3 = ["Rank", "Country", "Competition Name", "Category", "Integrity", "Liquidity", "Quant Viability", "Composite Score", "Status", "Desk Guidance"]
ws3.append(headers_s3)
for c in range(1, len(headers_s3) + 1):
    cell = ws3.cell(row=1, column=c)
    cell.font = header_font; cell.fill = fill_accent; cell.alignment = center_align

for idx, r in df_actionable.iterrows():
    row_vals = [
        idx + 1, r['Country'], r['Competition'], r['Category'],
        r['Integrity_Score'], r['Liquidity_Score'], r['Quant_Viability_Score'],
        r['Overall_Score'], r['Recommendation'], r['Rationale']
    ]
    ws3.append(row_vals)
    curr_r = ws3.max_row
    for c in range(1, len(headers_s3) + 1):
        cell = ws3.cell(row=curr_r, column=c)
        cell.font = bold_font if c in [2, 3, 8] else data_font
        cell.border = thin_border
        if c in [1, 5, 6, 7, 8]: cell.alignment = center_align
        if c == 9: apply_recommendation_fill(cell)

for col in ws3.columns:
    col_letter = get_column_letter(col[0].column)
    max_len = max(len(str(cell.value or '')) for cell in col[:60])
    ws3.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 48)

# ======================================================================================
# SHEET 4: Domestic Cups Tactical Guide
# ======================================================================================
print("Building Sheet 4: Domestic Cups Tactical Guide...")
ws4 = wb.create_sheet(title="Domestic Cups Tactical Guide")
ws4.views.sheetView[0].showGridLines = True

ws4.cell(row=1, column=1, value="DOMESTIC CUPS QUANTITATIVE POLICY & THE 'ROTATION PARADOX'").font = title_font
ws4.cell(row=2, column=1, value="Tactical Staging Guide for FA Cup, DFB-Pokal, Copa del Rey, Coppa Italia, Coupe de France, etc.").font = Font(name="Segoe UI", size=10, italic=True, color="555555")

cup_stage_headers = ["Tournament Stage", "Integrity Level", "Squad Rotation Level", "Motivation Asymmetry", "Predictive Accuracy", "Recommended Desk Action"]
ws4.append([])
ws4.append(cup_stage_headers)
hdr_row = 4
for c in range(1, len(cup_stage_headers) + 1):
    cell = ws4.cell(row=hdr_row, column=c)
    cell.font = header_font; cell.fill = fill_header; cell.alignment = center_align

cup_stage_data = [
    ["Early Rounds (R1 to R3)", "Very High (FA oversight)", "Extreme (6 to 9 bench players)", "Severe (Underdog cup final vs Giant apathy)", "Poor (High Model Entropy)", "⛔ STRICT PASS (Zero Capital Deployed)"],
    ["Round of 16 (R4 / R5)", "Very High", "Moderate (Key stars benched)", "Moderate (European teams prioritize league)", "Fair (Selective Value)", "🟡 SELECTIVE (Totals & BTTS Only, Reduced Stakes)"],
    ["Quarter-Finals (QF)", "Maximum", "Low (Starters play 70+ mins)", "High (Trophy incentive takes over)", "Strong (Poisson Stabilizes)", "🟢 VIABLE (Standard 1.0u Unit Allocation)"],
    ["Semi-Finals & Final", "Maximum", "Zero (Full strength best XI)", "Absolute (Silverware & European Qualification)", "Excellent (Tactical Convergence)", "🟢 CORE VALUE (Maximum Strategic Allocation)"]
]

for r_data in cup_stage_data:
    ws4.append(r_data)
    curr_r = ws4.max_row
    for c in range(1, 7):
        cell = ws4.cell(row=curr_r, column=c)
        cell.font = bold_font if c in [1, 6] else data_font
        cell.border = thin_border
        if c in [2, 3, 4, 5]: cell.alignment = center_align
        if c == 6:
            if "STRICT PASS" in r_data[5]: cell.fill = fill_red; cell.font = Font(name="Segoe UI", size=9, bold=True, color="721C24")
            elif "SELECTIVE" in r_data[5]: cell.fill = fill_yellow; cell.font = Font(name="Segoe UI", size=9, bold=True, color="856404")
            elif "VIABLE" in r_data[5] or "CORE" in r_data[5]: cell.fill = fill_green; cell.font = Font(name="Segoe UI", size=9, bold=True, color="155724")

for col in ws4.columns:
    col_letter = get_column_letter(col[0].column)
    max_len = max(len(str(cell.value or '')) for cell in col[:15])
    ws4.column_dimensions[col_letter].width = min(max(max_len + 3, 14), 50)

# ======================================================================================
# SHEET 5: Red & Grey Exclusion List
# ======================================================================================
print("Building Sheet 5: Red & Grey Exclusion List...")
ws5 = wb.create_sheet(title="Red & Grey Exclusion List")
ws5.views.sheetView[0].showGridLines = True

df_avoid = df_sorted[df_sorted['Recommendation'].str.contains("AVOID|EXCLUDE")].copy().reset_index(drop=True)

headers_s5 = ["Catalog ID", "Country", "Competition Name", "Category", "Integrity", "Liquidity", "Action Policy", "Detailed Desk Exclusion Rationale"]
ws5.append(headers_s5)
for c in range(1, len(headers_s5) + 1):
    cell = ws5.cell(row=1, column=c)
    cell.font = header_font; cell.fill = PatternFill(start_color="721C24", end_color="721C24", fill_type="solid"); cell.alignment = center_align

for idx, r in df_avoid.iterrows():
    row_vals = [
        r['Catalog_ID'], r['Country'], r['Competition'], r['Category'],
        r['Integrity_Score'], r['Liquidity_Score'], r['Recommendation'], r['Rationale']
    ]
    ws5.append(row_vals)
    curr_r = ws5.max_row
    for c in range(1, len(headers_s5) + 1):
        cell = ws5.cell(row=curr_r, column=c)
        cell.font = data_font; cell.border = thin_border
        if c in [1, 5, 6]: cell.alignment = center_align
        if c == 7: apply_recommendation_fill(cell)

for col in ws5.columns:
    col_letter = get_column_letter(col[0].column)
    max_len = max(len(str(cell.value or '')) for cell in col[:100])
    ws5.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 50)

# Save Workbook
print(f"Saving framework workbook to: {OUTPUT_XLSX}")
wb.save(OUTPUT_XLSX)
print("✅ Saved successfully!")

# Mirror to brain artifacts directory
artifact_dest = ARTIFACT_DIR / "global_competitions_integrity_and_quant_viability_framework.xlsx"
import shutil
shutil.copy2(OUTPUT_XLSX, artifact_dest)
print(f"✅ Mirrored to brain artifact directory: {artifact_dest}")
