# 🚀 Master Turnkey Prompt: Onboarding a New Soccer League
### The Plug-and-Play Prompt to Launch the End-to-End Quantitative Pipeline in Any New Chat Window
**Location**: `sports/soccer/research/reference/NEW_LEAGUE_ONBOARDING_PROMPT.md`  
**Master SSOT Operating System**: [`sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md`](file:///d:/Project/Desk/sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md)

---

## 📋 The Copy-and-Paste Master Prompt

> Copy everything inside the block below and paste it into the chat window when starting a new discussion for a new league:

```text
Let's launch the Universal Soccer Quantitative Operating System on a new league:
Target Competition: [Insert League Name, e.g. "UEFA Conference League" / "Spanish La Liga" / "Italian Serie A"]
Country / Region: [Insert Region, e.g. "europe" or "spain" or "italy"]

Please follow the complete end-to-end SOP established in:
sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md

Use our core production library sports/soccer/engine/ (scoreline_harmonizer, probability_gates, visualizer_builder, universal_tracker, workbook_standardizer).
Standardize all deliverables against our Master Excel Template: sports/soccer/templates/template_league_season_audit_300_matches.xlsx.

Execute the 8-Stage Turnkey Pipeline:
1. Stage -1 & 0: Data Extraction & Odds Healing:
   - Verify Green Tier integrity in sports/soccer/research/global_competitions_integrity_and_quant_viability_framework.xlsx.
   - Extract raw data from sports/soccer/data/soccer_historical.csv into data/<league>_raw.csv.
   - Run the odds healing engine (sports/soccer/scripts/rescrape_missing_odds.py or heal_all_european_competitions.py) to re-extract missing 1X2, OU25, and BTTS closing lines directly from match URLs.
   - If direct Double Chance lines are absent, synthesize them via Dutching inversion and rehydrate soccer_historical.csv.
   - Partition into data/train_slate.csv and immutable 300-match data/test_slate_300.csv (Law 1).
2. Stage 1: Run League DNA Diagnostics (Goals/Game, Draw %, Over 2.5 %, BTTS %, Home Advantage, Regime Classification A/B/C).
3. Stage 2: Build 23 Physical Domain Features (Rest capped at 9d per Law 4) and cache in data/domain_features_cache.npz.
4. Stage 3: Execute the 4-Phase Model Tournament (Trees, Academic Copulas, State-Space, TabNet) and build Quad Synthesis.
5. Stage 4: Run the 13-Model Derivative Tournaments (7 Totals + 6 BTTS models; calibrate Clean Sheet Decay tau).
6. Stage 5: Apply 2D IPFP Cross-Market Harmonization and construct the In-Excel Attack Threat Balance Bar.
7. Stage 6: Apply High-Conviction Probability Floor Gates (P >= 0.45 on Totals, P >= 0.52 on BTTS, Odds >= 1.50 Policy A) under our Strict Flat 1.0 Unit Policy. Double Chance, Totals, and BTTS are distinct independent markets (no arbitrary 2.0u cap).
8. Stage 7: Generate Canonical Master Audit XLSX via sports.soccer.engine.workbook_standardizer (Sheet 1: 26-column Scoreline Matrix; Sheet 2: 3,598-row Dixon-Coles Matrix matching template_league_season_audit_300_matches.xlsx), standalone dual-chart interactive HTML visualizer, and slate_actionable_bets_v3.csv.
9. Stage 8: Update Master Reports Hub (sports/soccer/reports/README.md), regenerate global visualizer, and update 01_LIVE_STATE_CHECKPOINT.md.

Unwavering focus on maximizing Net Units won and controlling drawdown. Let's go!
```

---

## 💡 Key Architectural Notes & FAQ

### Why do we calculate Synthetic Double Chance Odds instead of only scraping them?
1. **Scraped First, Synthetic Fallback**: We *always* scrape direct Double Chance odds if they exist on the site (`DoubleChance_1X`, `DoubleChance_X2`).
2. **The Historical Archive Gap**: Historical matches on archive sites frequently only store primary 1X2 markets. Derivative sub-markets (like Double Chance) are often unarchived, missing, or return empty tables.
3. **The "Dutching" Mathematical Reality**: In professional sports trading, a bettor is never forced to take a bookmaker's retail Double Chance line (which often carries an inflated $6-9\%$ vig). By splitting stakes between the Home Win and Draw on the liquid 1X2 market, you mathematically construct the exact Double Chance bet:
   $$O_{1X} = \frac{1}{\frac{1}{O_1} + \frac{1}{O_X}}, \quad O_{X2} = \frac{1}{\frac{1}{O_2} + \frac{1}{O_X}}$$
   This synthetic calculation provides an exact, arbitrage-free closing line that guarantees zero data loss across all 300 historical matches.

---

## 📚 Master References
* **[02_OPERATING_SYSTEM_11_LAWS.md](file:///d:/Project/Desk/sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md)**: The Master Quantitative Playbook & Single Source of Truth.
* **[MASTER_LEAGUE_RESEARCH_WORKFLOW.md](file:///d:/Project/Desk/sports/soccer/MASTER_LEAGUE_RESEARCH_WORKFLOW.md)**: Root directory mirror.
* **[rescrape_missing_odds.py](file:///d:/Project/Desk/sports/soccer/scripts/rescrape_missing_odds.py)**: The High-Throughput Odds Healing Utility.
* **[heal_all_european_competitions.py](file:///d:/Project/Desk/sports/soccer/scripts/heal_all_european_competitions.py)**: European Continental Competitions Healer.
