import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))

# 1. Gatekeeper Check
gk = pd.read_excel(
    "sports/soccer/research/global_competitions_integrity_and_quant_viability_framework.xlsx",
    sheet_name="Core Marquee & Secondary List",
)
j2_gk = gk[gk.apply(lambda r: "japan" in str(r.values).lower() and "j2" in str(r.values).lower(), axis=1)]
print("=== 1. GATEKEEPER CHECK ===")
print(j2_gk.to_string(index=False))

# 2. Load Central SSOT (read-only)
df = pd.read_csv("sports/soccer/data/soccer_historical.csv", low_memory=False)
df["_row_num"] = np.arange(1, len(df) + 1)
print(f"\nCentral DB total rows: {len(df):,}")

jp = df[df["Country"].astype(str).str.strip().str.lower() == "japan"]
print("\nJapan competitions in DB:")
print(jp["Competition"].value_counts().head(15).to_string())

j2 = jp[jp["Competition"].astype(str).str.strip().str.lower() == "j2 league"].copy()
print("\n=== 2. JAPAN J2 LEAGUE RAW AUDIT ===")
post_cut = int((j2["_row_num"] > 580395).sum())
pre_cut = int((j2["_row_num"] <= 580395).sum())
print(f"Total rows: {len(j2)} | Post-cutoff (>580395): {post_cut} | Pre-cutoff (<=580395): {pre_cut}")
print(f"Date range: {j2['Date'].min()} -> {j2['Date'].max()}")
if "Season" in j2.columns:
    print("Seasons:", j2["Season"].value_counts().sort_index().to_dict())

# Duplicates
dup_key = int(j2.duplicated(subset=["Date", "HomeTeam", "AwayTeam"], keep=False).sum())
dup_url = int(j2.duplicated(subset=["MatchURL"], keep=False).sum()) if "MatchURL" in j2.columns else 0
print(f"Duplicate (Date, HomeTeam, AwayTeam) rows: {dup_key} | Duplicate MatchURL rows: {dup_url}")

# Knockout / Penalty rows
print("\n=== 3. KNOCKOUT & PENALTY-SHOOTOUT CHECK ===")
for col in ["Is_Knockout", "Penalties_HomeScore", "Penalties_AwayScore", "ExtraTime_HomeScore", "ExtraTime_AwayScore"]:
    if col in j2.columns:
        non_null = j2[col].notna().sum()
        print(f"  {col}: non-null={non_null} | top={j2[col].value_counts(dropna=False).head(5).to_dict()}")

# Check rows where Penalties_HomeScore is notna OR Is_Knockout == 'Yes'
pen_mask = pd.Series(False, index=j2.index)
if "Penalties_HomeScore" in j2.columns:
    pen_mask |= j2["Penalties_HomeScore"].notna()
if "Is_Knockout" in j2.columns:
    pen_mask |= j2["Is_Knockout"].astype(str).str.strip().str.lower().isin(["yes", "true", "1"])

pen_rows = j2[pen_mask].copy()
print(f"Total Knockout/Penalty rows: {len(pen_rows)}")
if len(pen_rows) > 0:
    pen_rows["FT_H"] = pd.to_numeric(pen_rows["FT_HomeScore"], errors="coerce")
    pen_rows["FT_A"] = pd.to_numeric(pen_rows["FT_AwayScore"], errors="coerce")
    pen_rows["diff"] = (pen_rows["FT_H"] - pen_rows["FT_A"]).abs()
    print("Knockout/Penalty |FT_H - FT_A| distribution:", pen_rows["diff"].value_counts().to_dict())
    print("Knockout/Penalty by Year:", pd.to_datetime(pen_rows["Date"], errors="coerce").dt.year.value_counts().sort_index().to_dict())
    cols_show = [c for c in ["Date", "Season", "HomeTeam", "AwayTeam", "FT_HomeScore", "FT_AwayScore", "Penalties_HomeScore", "Penalties_AwayScore", "Is_Knockout"] if c in pen_rows.columns]
    print(pen_rows[cols_show].tail(20).to_string(index=False))

# Check yearly Draw% and O2.5% to catch any 2026 transition-season distortion!
j2["dt"] = pd.to_datetime(j2["Date"], errors="coerce")
j2["Year"] = j2["dt"].dt.year
j2["FT_H"] = pd.to_numeric(j2["FT_HomeScore"], errors="coerce")
j2["FT_A"] = pd.to_numeric(j2["FT_AwayScore"], errors="coerce")
print("\n=== 4. YEARLY SCORE REGIME CHECK (RAW) ===")
for yr, g in j2.groupby("Year"):
    valid = g.dropna(subset=["FT_H", "FT_A"])
    if len(valid) == 0:
        continue
    draw_pct = (valid["FT_H"] == valid["FT_A"]).mean() * 100
    o25_pct = ((valid["FT_H"] + valid["FT_A"]) >= 3).mean() * 100
    btts_pct = ((valid["FT_H"] >= 1) & (valid["FT_A"] >= 1)).mean() * 100
    avg_g = (valid["FT_H"] + valid["FT_A"]).mean()
    print(f"  {int(yr)}: N={len(valid):4d} | AvgG={avg_g:.2f} | Draw={draw_pct:5.1f}% | O2.5={o25_pct:5.1f}% | BTTS={btts_pct:5.1f}%")

# 5. Odds Integrity Audit
print("\n=== 5. ODDS INTEGRITY AUDIT ===")
def check_overround(df_in, cols, label, lo=1.01, hi=1.18):
    if not all(c in df_in.columns for c in cols):
        print(f"  {label:12s}: missing cols {[c for c in cols if c not in df_in.columns]}")
        return
    vals = df_in[cols].apply(pd.to_numeric, errors="coerce")
    present = vals.notna().all(axis=1) & (vals > 1.0).all(axis=1)
    inv_sum = (1.0 / vals[present]).sum(axis=1)
    bad_lo = int((inv_sum < lo).sum())
    bad_hi = int((inv_sum > hi).sum())
    missing = int((~present).sum())
    print(f"  {label:12s}: present={present.sum():4d}/{len(df_in)} (missing={missing:3d}) | overround<{lo:.2f}: {bad_lo:3d} | overround>{hi:.2f}: {bad_hi:3d} | med_ov={(inv_sum.median()-1)*100:.2f}%")

check_overround(j2, ["FT_HomeOdds", "FT_DrawOdds", "FT_AwayOdds"], "1X2", 1.01, 1.18)
check_overround(j2, ["OU25_Over", "OU25_Under"], "OU25", 1.01, 1.18)
check_overround(j2, ["BTTS_Yes", "BTTS_No"], "BTTS", 1.01, 1.18)
check_overround(j2, ["DNB_Home", "DNB_Away"], "DNB", 1.01, 1.18)

# Check BTTS == DNB or BTTS > 6.50
by = pd.to_numeric(j2["BTTS_Yes"], errors="coerce")
bn = pd.to_numeric(j2["BTTS_No"], errors="coerce")
dh = pd.to_numeric(j2["DNB_Home"], errors="coerce")
da = pd.to_numeric(j2["DNB_Away"], errors="coerce")
btts_eq_dnb = int(((by == dh) & (bn == da) & by.notna()).sum())
btts_gt_65 = int(((by > 6.5) | (bn > 6.5)).sum())
print(f"  BTTS == DNB: {btts_eq_dnb} | BTTS > 6.50: {btts_gt_65}")

if "Odds_Source" in j2.columns:
    print("  Odds_Source:", j2["Odds_Source"].value_counts(dropna=False).to_dict())

# 6. Team Names Audit (hunt hyphen-truncated or split aliases!)
print("\n=== 6. TEAM NAMES AUDIT (ALPHABETICAL) ===")
teams = pd.concat([j2["HomeTeam"], j2["AwayTeam"]]).value_counts()
print(f"Total unique teams: {len(teams)}")
for t, cnt in sorted(teams.items()):
    # Flag short names or potential prefixes
    flag = "  <-- CHECK!" if (len(str(t)) <= 5 or any(str(other).startswith(str(t) + "-") or str(other).startswith(str(t) + " ") for other in teams.index if other != t)) else ""
    print(f"  {str(t):35s} : {cnt:4d}{flag}")
