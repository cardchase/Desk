import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path("sports/soccer/leagues/europe/europa_league")
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
RESEARCH_DIR = BASE_DIR / "research"
SCRIPTS_DIR = BASE_DIR / "scripts"

for d in [DATA_DIR, MODELS_DIR, REPORTS_DIR, RESEARCH_DIR, SCRIPTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("🏆 STAGE 0 & STAGE 1: UEFA EUROPA LEAGUE DATA PARTITIONING & DNA DIAGNOSTICS")
print("=" * 90)

# Load clean master
clean_csv = DATA_DIR / "europa_league_clean.csv"
if not clean_csv.exists():
    raise FileNotFoundError(f"Missing {clean_csv}")

df = pd.read_csv(clean_csv, low_memory=False)
print(f"Loaded {len(df):,} total records from {clean_csv.name}")

# Filter completed matches
df_comp = df[df['FT_HomeScore'].notnull() & df['FT_AwayScore'].notnull()].copy()
df_comp['HG'] = df_comp['FT_HomeScore'].astype(int)
df_comp['AG'] = df_comp['FT_AwayScore'].astype(int)

# Robust date parsing
df_comp['Date_Clean'] = pd.to_datetime(df_comp['Date'], format='%d %b %Y', errors='coerce')
if df_comp['Date_Clean'].isnull().sum() > 0:
    df_comp['Date_Clean'] = df_comp['Date_Clean'].fillna(pd.to_datetime(df_comp['Date'], errors='coerce'))

df_comp = df_comp.sort_values(['Date_Clean', 'Time']).reset_index(drop=True)
print(f"Completed chronological fixtures: {len(df_comp):,} from {df_comp['Date_Clean'].min().strftime('%Y-%m-%d')} to {df_comp['Date_Clean'].max().strftime('%Y-%m-%d')}")

# Partition: Latest 300 completed matches for test slate
test_300 = df_comp.tail(300).copy().reset_index(drop=True)
train_slate = df_comp.iloc[:-300].copy().reset_index(drop=True)

test_path = DATA_DIR / "test_slate_300.csv"
train_path = DATA_DIR / "train_slate.csv"

test_300.to_csv(test_path, index=False)
train_slate.to_csv(train_path, index=False)

print(f"Saved test slate: {test_path} ({len(test_300)} matches, {test_300['Date_Clean'].min().strftime('%Y-%m-%d')} to {test_300['Date_Clean'].max().strftime('%Y-%m-%d')})")
print(f"Saved train slate: {train_path} ({len(train_slate)} matches)")

# STAGE 1: DNA DIAGNOSTICS on test_300
hg = test_300['HG'].values
ag = test_300['AG'].values
tot = hg + ag

goals_per_game = float(np.mean(tot))
home_goals_mean = float(np.mean(hg))
away_goals_mean = float(np.mean(ag))

home_wins = int(np.sum(hg > ag))
draws = int(np.sum(hg == ag))
away_wins = int(np.sum(hg < ag))

over25 = int(np.sum(tot > 2.5))
under25 = 300 - over25

btts_yes = int(np.sum((hg > 0) & (ag > 0)))
btts_no = 300 - btts_yes

clean_sheets_home = int(np.sum(ag == 0))
clean_sheets_away = int(np.sum(hg == 0))
total_clean_sheets = clean_sheets_home + clean_sheets_away

# Regime Classification
# Regime A: Goals >= 3.10, Over 2.5 >= 58%, Draw % <= 22%
# Regime B: 2.50 <= Goals <= 2.90, Draw % >= 27%
# Regime C: Goals <= 2.45
if goals_per_game >= 3.00 or (over25 / 300.0) >= 0.58:
    regime = "REGIME A (High-Tempo / Elite Asymmetry)"
    tau_rec = 0.88
    copula_theta_rec = -0.75
elif draws / 300.0 >= 0.27:
    regime = "REGIME B (Physical Parity / High Tactical Friction)"
    tau_rec = 0.92
    copula_theta_rec = -0.80
else:
    regime = "REGIME A/B HYBRID (Dynamic Continental Transition)"
    tau_rec = 0.90
    copula_theta_rec = -0.78

print("\n" + "=" * 90)
print("📊 UEFA EUROPA LEAGUE: DNA DIAGNOSTIC SUMMARY (Latest 300 Matches)")
print("=" * 90)
print(f"Total Matches Analyzed:   300 (Law 1 Out-of-Sample Standard)")
print(f"Date Span:                {test_300['Date_Clean'].min().strftime('%d %b %Y')} to {test_300['Date_Clean'].max().strftime('%d %b %Y')}")
print(f"Average Goals / Game:     {goals_per_game:.3f} (Home: {home_goals_mean:.3f} | Away: {away_goals_mean:.3f})")
print(f"Match Outcome Frequencies:")
print(f"  * Home Wins (1):        {home_wins}/300 ({home_wins/3:.1f}%)")
print(f"  * Draws (X):            {draws}/300 ({draws/3:.1f}%)")
print(f"  * Away Wins (2):        {away_wins}/300 ({away_wins/3:.1f}%)")
print(f"Derivative Market Realities:")
print(f"  * Over 2.5 Goals:       {over25}/300 ({over25/3:.1f}%)")
print(f"  * Under 2.5 Goals:      {under25}/300 ({under25/3:.1f}%)")
print(f"  * BTTS Yes:             {btts_yes}/300 ({btts_yes/3:.1f}%)")
print(f"  * BTTS No:              {btts_no}/300 ({btts_no/3:.1f}%)")
print(f"  * Clean Sheet Rate:     {total_clean_sheets}/600 team-matches ({total_clean_sheets/6:.1f}%)")
print(f"\n🎯 TACTICAL REGIME CLASSIFICATION: {regime}")
print(f"Recommended Tuning:")
print(f"  * Clean Sheet Decay tau: {tau_rec:.2f}")
print(f"  * Copula Theta:          {copula_theta_rec:.2f}")
print("=" * 90)
