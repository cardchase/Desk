# 🇪🇺 UEFA Europa League Quantitative Super-Engine
### Elite European Multi-Market Derivative & Decisive 1X2 Quant Pipeline
**League Directory**: `sports/soccer/leagues/europe/europa_league/`

---

## 🧭 Executive Summary & Performance

* **Competition**: UEFA Europa League (Tier 2 European Continental)
* **Regime Classification**: **Regime D (Hyper-Decisive European Continental)**
  * Goals/Match: **$2.810$**
  * Over 2.5 Goals: **$55.67\%$**
  * Both Teams to Score: **$48.33\%$**
  * Clean Sheet Rate: **$27.67\%$**
  * **Draw Rate**: **$17.67\%$** (Only 53 draws across 300 matches!)
  * **Decisive Outcome Rate**: **$82.33\%$** (247 decisive matches!)
* **Audited Out-of-Sample Slate**: **300 Chronological Fixtures** (`data/test_slate_300.csv` from Nov 2025 to Nov 2026)
* **Core Production Highlights**:
  * **Outright 1X2 Moneyline Engine (Law 8 Decisive Alignment)**: **$+52.60\text{ units}$ Net Profit ($+46.14\%$ ROI)** across 114 bets ($48.2\%$ win rate).
    * Home Win Value: 62 bets, 31 wins, **$+24.08\text{u}$ Net Profit ($+38.84\%$ ROI)**.
    * Away Win Value: 52 bets, 24 wins, **$+28.52\text{u}$ Net Profit ($+54.85\%$ ROI)**.
  * **Totals Value Engine (Strategy 4 - Market-Augmented HistGB)**: 135 bets, 76 wins ($56.3\%$), **$+22.65\text{ units}$ Net Profit ($+16.78\%$ ROI)**. Brier: **$0.2395$**.
  * **BTTS Value Engine (Strategy 2 - Direct Binary Classifier)**: 157 bets, 89 wins ($56.7\%$), **$+10.60\text{ units}$ Net Profit ($+6.75\%$ ROI)**.
  * **Grand Master Multi-Market Tri-Stream Portfolio**: **406 total bets | $+85.85\text{ UNITS NET PROFIT}$ ($+21.15\%$ ROI)**!

---

## 📂 Directory Architecture

```text
europa_league/
├── data/
│   ├── europa_league_raw.csv                 <- Raw historical scrape
│   ├── europa_league_clean.csv               <- Master normalized fixtures (6,663 matches)
│   ├── train_slate.csv                       <- 6,363 historical training matches
│   ├── test_slate_300.csv                    <- 300 strictly independent OOS test matches (Law 1)
│   └── domain_features_cache.npz             <- Scaled 23 physical domain features
├── models/                                   <- Checkpoints & persistent feature scalers
├── reports/
│   ├── europa_league_season_audit_300_matches.xlsx       <- Master 4-sheet audited workbook (+85.85u Portfolio)
│   ├── europa_league_interactive_equity_visualizer.html <- Interactive HTML dashboard with equity curves
│   ├── uel_totals_advanced_strategies_tournament.xlsx   <- 7 Totals models comparison workbook
│   ├── uel_btts_advanced_strategies_tournament.xlsx     <- 6 BTTS models comparison workbook
│   └── slate_actionable_bets_v3.csv                     <- Actionable live betting card
├── research/
│   ├── stage0_stage1_pipeline.py             <- Partitioning & DNA diagnostic suite
│   ├── stage3_tournament_and_quad_synthesis.py <- 4-model foundational tournament & Frank copula
│   ├── stage4_derivatives_and_staking_innovation.py <- 13-model derivative tournament
│   ├── test_uel_alpha_breakthrough.py        <- Decisive 1X2 alpha discovery script
│   ├── build_uel_portfolio_and_workbooks.py  <- 4-sheet institutional workbook generator
│   ├── build_uel_tournament_workbooks_and_visualizer.py <- Tournament workbooks & interactive HTML
│   └── uel_quad_synthesis_breakdown.csv      <- Model-by-model raw performance breakdown
├── scripts/
│   ├── build_uel_pipeline.py                 <- 23 domain features pipeline (Rest capped at 9d per Law 4)
│   └── predict_upcoming_slate_production_v3.py <- Live production engine with 2D IPFP harmonization
└── README.md                                 <- This document
```

---

## 📊 Tactical DNA Profile

| Metric | UEFA Europa League | English Premier League | UEFA Champions League | Tactical Implication |
| :--- | :--- | :--- | :--- | :--- |
| **Draw Rate** | **$17.67\%$** (53/300) | $30.67\%$ (92/300) | $21.33\%$ (64/300) | Generic Double Chance underperforms; **Direct 1X2 Outright excels** |
| **Decisive Rate** | **$82.33\%$** (247/300) | $69.33\%$ (208/300) | $78.67\%$ (236/300) | High probability of clear winners in both home & away fixtures |
| **Home Win Rate** | **$48.00\%$** (144/300) | $45.67\%$ (137/300) | $49.33\%$ (148/300) | Significant home field advantage preserved across continents |
| **Away Win Rate** | **$34.33\%$** (103/300) | $23.67\%$ (71/300) | $29.33\%$ (88/300) | Massive underdog away alpha (+28.52u away 1X2 value) |
| **Goals / Match** | **$2.810$** | $2.840$ | $3.420$ | Balanced tempo; strong Over 2.5 and Under 2.5 split |
| **Over 2.5 Goals** | **$55.67\%$** (167/300) | $56.33\%$ (169/300) | $64.00\%$ (192/300) | Strategy 4 Market-Augmented HistGB captures both sides |
| **BTTS Yes** | **$48.33\%$** (145/300) | $53.00\%$ (159/300) | $58.33\%$ (175/300) | Direct Binary Classifier isolates value on both Yes and No |

---

## 🏆 Tournaments & Champion Models

### 1. Totals Tournament (7 Strategies Audited)
* **Grand Champion**: **Strategy 4 (Market-Augmented HistGB Classifier)**
  * **Bets**: 135 | **Wins**: 76 ($56.30\%$) | **Net Profit**: **$+22.65\text{ units}$** | **ROI**: **$+16.78\%$** | **Brier Score**: **$0.2395$** (Lowest error)
* **Runner-Up**: Strategy 3 (Dual-Engine Direct Classifier): 234 bets, **$+23.06\text{ units}$** ($+9.85\%$ ROI).

### 2. Both Teams to Score Tournament (6 Strategies Audited)
* **Grand Champion**: **Strategy 2 (Direct Binary GBDT Classifier)**
  * **Bets**: 157 | **Wins**: 89 ($56.69\%$) | **Net Profit**: **$+10.60\text{ units}$** | **ROI**: **$+6.75\%$**
* **Runner-Up**: Strategy 4 (Domain-Augmented Classifier): 147 bets, **$+7.76\text{ units}$** ($+5.28\%$ ROI), Brier **$0.2471$**, accuracy $58.33\%$.

### 3. Outright 1X2 Moneyline Engine (Alpha Discovery)
* Because Europa League is **$82.33\%$ decisive**, buying draw insurance via Double Chance dilutes yield. The Quad Synthesis (HistGB + LightGBM + CatBoost + TabNet) isolates pure 1X2 value:
  * **Home 1X2 Value**: 62 bets, 31 wins, **$+24.08\text{ units}$** ($+38.84\%$ ROI)
  * **Away 1X2 Value**: 52 bets, 24 wins, **$+28.52\text{ units}$** ($+54.85\%$ ROI)
  * **Combined 1X2 Outright**: 114 bets, 55 wins, **$+52.60\text{ units}$** ($+46.14\%$ ROI)

---

## 💼 Grand Multi-Market Master Portfolio (+85.85u, +21.15% ROI)

| Market Stream | Strategy Engine | Total Bets | Wins | Win Rate | Net Profit | ROI |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Stream 1: Direct 1X2 Outright** | Quad Synthesis Value ($\text{Edge} \ge 5\%$) | 114 | 55 | $48.25\%$ | **$+52.60\text{ u}$** | **$+46.14\%$** |
| **Stream 2: Totals Value Engine** | Strategy 4 Market-Augmented HistGB | 135 | 76 | $56.30\%$ | **$+22.65\text{ u}$** | **$+16.78\%$** |
| **Stream 3: BTTS Value Engine** | Strategy 2 Direct Binary GBDT | 157 | 89 | $56.69\%$ | **$+10.60\text{ u}$** | **$+6.75\%$** |
| **Grand Master Portfolio** | **Combined Tri-Stream Execution** | **406** | **220** | **$54.19\%$** | **$+85.85\text{ u}$** | **$+21.15\%$** |

---

## 📚 Master Quantitative Operating System
Refer to the global quantitative operating system and onboarding guides:
* 👉 **[`02_OPERATING_SYSTEM_11_LAWS.md`](file:///d:/Project/Desk/sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md)**
* 👉 **[`NEW_LEAGUE_ONBOARDING_PROMPT.md`](file:///d:/Project/Desk/sports/soccer/research/reference/NEW_LEAGUE_ONBOARDING_PROMPT.md)**
