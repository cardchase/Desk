import sys
import polars as pl
import numpy as np

# Load clean dataset
df = pl.read_csv("sports/soccer/leagues/france/ligue_1/data/ligue_1_clean.csv", infer_schema_length=10000)

# Cast numeric columns cleanly
df = df.with_columns([
    pl.col("FT_HomeScore").cast(pl.Float64, strict=False).cast(pl.Int32, strict=False),
    pl.col("FT_AwayScore").cast(pl.Float64, strict=False).cast(pl.Int32, strict=False),
    pl.col("BTTS_Yes").cast(pl.Float64, strict=False),
    pl.col("BTTS_No").cast(pl.Float64, strict=False),
    pl.col("FT_HomeOdds").cast(pl.Float64, strict=False),
    pl.col("FT_DrawOdds").cast(pl.Float64, strict=False),
    pl.col("FT_AwayOdds").cast(pl.Float64, strict=False),
    pl.col("OU25_Over").cast(pl.Float64, strict=False),
    pl.col("OU25_Under").cast(pl.Float64, strict=False),
])

# Ensure required columns
df = df.filter(pl.col("FT_HomeScore").is_not_null() & pl.col("FT_AwayScore").is_not_null())

# Add BTTS actual outcome: 1 if both scored > 0, else 0
df = df.with_columns([
    ((pl.col("FT_HomeScore") > 0) & (pl.col("FT_AwayScore") > 0)).cast(pl.Int32).alias("BTTS_Actual_Yes"),
    ((pl.col("FT_HomeScore") == 0) | (pl.col("FT_AwayScore") == 0)).cast(pl.Int32).alias("BTTS_Actual_No")
])

print("=" * 80)
print("🇫🇷 FRANCE LIGUE 1: EMPIRICAL BTTS FREQUENCY AUDIT")
print("=" * 80)

total_matches = len(df)
btts_yes_count = df["BTTS_Actual_Yes"].sum()
btts_no_count = df["BTTS_Actual_No"].sum()
pct_yes = btts_yes_count / total_matches * 100
pct_no = btts_no_count / total_matches * 100

print(f"Total Completed Matches Analyzed: {total_matches:,}")
print(f"BTTS Yes Count: {btts_yes_count:,} ({pct_yes:.2f}%)")
print(f"BTTS No Count:  {btts_no_count:,} ({pct_no:.2f}%)")
print(f"Historical Ratio: No / Yes = {btts_no_count / btts_yes_count:.3f}")

print("\n" + "-" * 80)
print("TEMPORAL / SEASON BREAKDOWN (Last 10 Seasons)")
print("-" * 80)

# Filter to seasons with >= 100 matches to avoid fragments
season_stats = []
for s in df["Season"].unique().to_list():
    s_df = df.filter(pl.col("Season") == s)
    if len(s_df) >= 50:
        tot = len(s_df)
        n_no = s_df["BTTS_Actual_No"].sum()
        n_yes = s_df["BTTS_Actual_Yes"].sum()
        no_pct = n_no / tot * 100
        yes_pct = n_yes / tot * 100
        
        # Check odds if available
        odds_df = s_df.filter(pl.col("BTTS_No").is_not_null())
        avg_no_odds = odds_df["BTTS_No"].mean() if len(odds_df) > 0 else None
        
        # Blind 1.0u PnL on BTTS No
        blind_pnl = None
        blind_roi = None
        if len(odds_df) > 0:
            pnl = (odds_df["BTTS_Actual_No"] * odds_df["BTTS_No"] - 1.0).sum()
            blind_pnl = pnl
            blind_roi = pnl / len(odds_df) * 100
            
        season_stats.append({
            "Season": s,
            "Matches": tot,
            "BTTS_No_Count": n_no,
            "BTTS_No_%": no_pct,
            "BTTS_Yes_%": yes_pct,
            "Priced_Matches": len(odds_df),
            "Avg_No_Odds": avg_no_odds,
            "Blind_No_PnL": blind_pnl,
            "Blind_No_ROI_%": blind_roi
        })

season_df = pl.DataFrame(season_stats).sort("Season", descending=True)
for r in season_df.head(10).iter_rows(named=True):
    pnl_str = f"{r['Blind_No_PnL']:+6.2f}u" if r['Blind_No_PnL'] is not None else "   N/A"
    roi_str = f"{r['Blind_No_ROI_%']:+6.2f}%" if r['Blind_No_ROI_%'] is not None else "   N/A"
    avg_o = f"{r['Avg_No_Odds']:.2f}" if r['Avg_No_Odds'] is not None else "N/A"
    print(f"Season {r['Season']:<10} | Tot: {r['Matches']:3d} | BTTS No: {r['BTTS_No_%']:5.1f}% | BTTS Yes: {r['BTTS_Yes_%']:5.1f}% | Priced: {r['Priced_Matches']:3d} | Avg Odds: {avg_o} | Blind PnL: {pnl_str} | Blind ROI: {roi_str}")

# AUDIT PRICED MATCHES
print("\n" + "=" * 80)
print("💰 BOOKMAKER PRICING, VIG & BLIND FLAT BETTING BENCHMARK")
print("=" * 80)

priced = df.filter(pl.col("BTTS_Yes").is_not_null() & pl.col("BTTS_No").is_not_null())
print(f"Total Matches with complete BTTS Odds: {len(priced):,}")

# Devig & Implied Probabilities
priced = priced.with_columns([
    (1.0 / pl.col("BTTS_Yes")).alias("Raw_Imp_Yes"),
    (1.0 / pl.col("BTTS_No")).alias("Raw_Imp_No")
]).with_columns([
    (pl.col("Raw_Imp_Yes") + pl.col("Raw_Imp_No")).alias("Vig_Sum")
]).with_columns([
    (pl.col("Raw_Imp_No") / pl.col("Vig_Sum")).alias("Devig_Imp_No"),
    (pl.col("Raw_Imp_Yes") / pl.col("Vig_Sum")).alias("Devig_Imp_Yes"),
    ((pl.col("Vig_Sum") - 1.0) * 100).alias("Vig_Margin_%")
])

avg_vig = priced["Vig_Margin_%"].mean()
avg_imp_no = priced["Raw_Imp_No"].mean() * 100
avg_devig_no = priced["Devig_Imp_No"].mean() * 100
actual_no_rate = priced["BTTS_Actual_No"].mean() * 100
avg_odds_no = priced["BTTS_No"].mean()
median_odds_no = priced["BTTS_No"].median()

print(f"Average Bookmaker Vig on BTTS:    {avg_vig:.2f}%")
print(f"Average Closing Odds (BTTS No):   {avg_odds_no:.3f} (Median: {median_odds_no:.2f})")
print(f"Raw Implied Probability (No):     {avg_imp_no:.2f}%")
print(f"Fair Devigged Probability (No):   {avg_devig_no:.2f}%")
print(f"Empirical Occurrence Rate (No):   {actual_no_rate:.2f}%")
print(f"Market Mispricing Gap (Actual - Devigged): {actual_no_rate - avg_devig_no:+.2f}%")

# Entire Dataset Blind Staking
blind_no_pnl = (priced["BTTS_Actual_No"] * priced["BTTS_No"] - 1.0).sum()
blind_no_roi = blind_no_pnl / len(priced) * 100
blind_yes_pnl = (priced["BTTS_Actual_Yes"] * priced["BTTS_Yes"] - 1.0).sum()
blind_yes_roi = blind_yes_pnl / len(priced) * 100

print(f"\nBlind 1.0u Staking on ALL Priced Matches (N = {len(priced):,}):")
print(f"  • Blind BTTS No:  {blind_no_pnl:+7.2f} units | Strike Rate: {actual_no_rate:.2f}% | ROI: {blind_no_roi:+.2f}%")
print(f"  • Blind BTTS Yes: {blind_yes_pnl:+7.2f} units | Strike Rate: {100 - actual_no_rate:.2f}% | ROI: {blind_yes_roi:+.2f}%")

# PAST 2-3 YEARS RECENT SLATE
print("\n" + "-" * 80)
print("RECENT ERA AUDIT (2023/2024 to 2025/2026)")
print("-" * 80)
recent = priced.filter(pl.col("Season").is_in(["2023/2024", "2024/2025", "2025/2026"]))
rec_no_pnl = (recent["BTTS_Actual_No"] * recent["BTTS_No"] - 1.0).sum()
rec_no_roi = rec_no_pnl / len(recent) * 100
rec_yes_pnl = (recent["BTTS_Actual_Yes"] * recent["BTTS_Yes"] - 1.0).sum()
rec_yes_roi = rec_yes_pnl / len(recent) * 100
rec_no_rate = recent["BTTS_Actual_No"].mean() * 100

print(f"Recent Slate (N = {len(recent):,} matches):")
print(f"  • Empirical BTTS No Rate: {rec_no_rate:.2f}%")
print(f"  • Blind BTTS No:          {rec_no_pnl:+7.2f} units | ROI: {rec_no_roi:+.2f}%")
print(f"  • Blind BTTS Yes:         {rec_yes_pnl:+7.2f} units | ROI: {rec_yes_roi:+.2f}%")
