# 🇪🇺 UEFA Champions League Quantitative Super-Engine
### Elite European Multi-Market Derivative & Exact Scoreline Quant Pipeline
**League Directory**: `sports/soccer/leagues/europe/champions_league/`

---

## 🧭 Executive Summary & Performance

* **Competition**: UEFA Champions League (Tier 1 European Continental)
* **Regime Classification**: **Regime A (High-Tempo Elite / High Asymmetry)**
  * Goals/Match: **$3.42$**
  * Over 2.5 Goals: **$64.0\%$**
  * Draw Rate: **$21.3\%$**
* **Audited Out-of-Sample Slate**: **300 Chronological Fixtures** (`data/test_slate_300.csv`)
* **Core Production Highlights**:
  * **Option A (Sniper Double Chance)**: $57.7\%$ Win Rate, **$+11.88\text{u}$ Net Profit ($+22.85\%$ ROI)** with Scoreline Consensus Filtering.
  * **Option C1 (Calibrated Most Likely Scoreline Sniper)**: 94 bets, 16 exact hits ($17.0\%$), **$+35.40\text{ units}$ Net Profit ($+37.66\%$ ROI)**!
  * **BTTS Value Engine (Clean Sheet Decay $\tau=0.88$)**: **$+13.56\text{ units}$ Net Profit ($+12.33\%$ ROI)**.
  * **Tiered Conviction Portfolio**: **$+19.02\text{ units}$ Net Profit ($+15.22\%$ ROI)**.

---

## 📂 Directory Architecture

```text
champions_league/
├── data/
│   ├── champions_league_clean.csv            <- Master normalized fixtures (1,348 matches)
│   ├── train_slate.csv                       <- Historical training matches
│   ├── test_slate_300.csv                    <- 300 strictly independent OOS test matches (Law 1)
│   └── domain_features_cache.npz             <- Scaled 23 physical features
├── reports/
│   ├── ucl_season_audit_300_matches.xlsx     <- Master 4-sheet audited workbook (+35.4u Score Sniper)
│   ├── champions_league_interactive_equity_visualizer.html <- Interactive HTML dashboard
│   ├── ucl_totals_advanced_strategies_tournament.xlsx      <- 7 Totals models comparison
│   ├── ucl_btts_advanced_strategies_tournament.xlsx        <- 6 BTTS models comparison
│   └── slate_actionable_bets.csv             <- Actionable live betting card
├── research/
│   ├── build_btts_tournament_suite.py
│   ├── test_unified_production_harmony.py
│   └── inspect_ou25_discrepancy.py
├── scripts/
│   ├── build_ucl_pipeline.py                 <- Data cleansing & feature pipeline
│   ├── predict_upcoming_slate_ucl_production_v1.py <- Production prediction engine
│   └── ucl_phase5_synthesis_engine.py        <- Grand synthesis tournament engine
└── README.md                                 <- This document
```

---

## 📚 Master Quantitative Operating System
Refer to the global playbook:
👉 **[`sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md`](file:///d:/Project/Desk/sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md)**
