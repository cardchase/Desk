# ⚽ Soccer Quantitative Research & Production System
### Mathematical Soccer Prediction, Derivative Pricing & Verification Infrastructure
**Repository Root**: `sports/soccer/`

> 👉 **New here or starting a fresh chat?** Just open a new chat in `d:\Project\Desk` (auto-initialized via [syndicate_startup.md](file:///d:/Project/Desk/.agents/rules/syndicate_startup.md)), or read **[OPERATIONS_AND_COMMANDS_GUIDE.md](file:///d:/Project/Desk/sports/soccer/OPERATIONS_AND_COMMANDS_GUIDE.md)** for plain-English commands.

---

## 🏛️ Repository Architecture (Cleaned & Verified)

```text
sports/soccer/
├── OPERATIONS_AND_COMMANDS_GUIDE.md     <- 📘 Plain-English Master Operations & Commands Manual
├── heal_corrupt_odds.bat                <- 🩺 One-click Windows Control Center for DB healing
├── sync_latest_matches.bat              <- 🔄 One-click Daily By-Date & Current-Season Sync
├── update_football_data_uk.bat          <- 📊 Optional Football-Data.co.uk match-week updater
├── run_marquee_upcoming_predictor.bat   <- 🔮 Upcoming matchweek predictor (Law 11 paper hold)
├── data/                                <- Central SSOT database (soccer_historical.csv, 1,258,470 rows) & .bak backups
├── templates/                           <- Canonical Master Excel Audit Templates (SSOT)
│   ├── template_league_season_audit_300_matches.xlsx
│   ├── template_league_season_audit_300_matches_blank.xlsx
│   └── README.md
├── engine/                              <- Pure Reusable Core Quantitative Engine (11 verified modules)
│   ├── clean_walkforward_auditor.py     <- Zero-snooping 3-way walk-forward engine & report builder
│   ├── consensus_engine.py              <- Multi-model orthogonal consensus voting & temp scaling
│   ├── data_sanitizer.py                <- Canonical deduplication, league purity & odds sanitizer
│   ├── dixon_coles_mle.py               <- Vectorized Time-Decayed Dixon-Coles (1997) MLE
│   ├── market_residual_explorer.py      <- Market-prior residual ML diagnostic
│   ├── probability_gates.py             <- Unbiased highest-EV probability & staking gates
│   ├── scoreline_harmonizer.py          <- Dixon-Coles 6x6 matrix, 2D IPFP, Power devig & 3D Shock
│   ├── universal_tracker.py             <- Elo tracker with promoted prior, season reversion & rest cap
│   ├── verify_codebase_integrity.py     <- Zero-defect compilation, import & dataset verifier
│   ├── visualizer_builder.py            <- Interactive Chart.js equity & drawdown visualizer
│   └── workbook_standardizer.py         <- Canonical 3-sheet Excel master workbook generator
├── leagues/                             <- Isolated Green Tier League Workspaces
│   ├── italy/ (serie_a, serie_b)        <- Milestone 9 Locked Champions
│   ├── japan/ (j1_league, j2_league)    <- Milestone 9 Locked Champions
│   ├── netherlands/ (eredivisie)        <- Milestone 9 Productionized (Research Hold)
│   ├── norway/ (eliteserien)            <- Next Alphabetical Green Tier Queue
│   ├── england/, germany/, france/, europe/, brazil/
├── reports/                             <- Global Master Reports Hub
│   ├── README.md                        <- Honest ground-truth audit summary
│   ├── clean_audit_summary.json         <- Verified 6-league clean walk-forward baseline
│   └── global_syndicate_interactive_equity_visualizer.html
├── research/                            <- Numbered Governance, Live State & 11 Laws
│   ├── 00_START_HERE_SYSTEM_PROMPT.md   <- 🤖 Master Constitution, Mood Switch & Startup Mandate
│   ├── 01_LIVE_STATE_CHECKPOINT.md      <- 📌 Live State, Locked Champions & Next Queue
│   ├── 02_OPERATING_SYSTEM_11_LAWS.md   <- 🌟 Canonical 11 Laws & Universal Alpha Stack
│   ├── 03_ODDS_HEALING_CHEATSHEET.md    <- 🩺 Healing & Daily Sync Cheatsheet
│   ├── global_competitions_integrity_and_quant_viability_framework.xlsx
│   └── reference/                       <- Deep-dive playbooks, onboarding & encyclopedia
├── scripts/                             <- 6 Active Core ETL, Healing & Sync Scripts
│   ├── soccer_historical.py             <- Hardened master historical scraper (DOM-verified & validated)
│   ├── heal_corrupt_odds.py             <- Full-DB healer (50-row .bak, interactive workers, partial retry)
│   ├── sync_latest_soccer_historical.py <- Daily by-date (1–30d) & current-season rolling sync
│   ├── soccer_upcoming.py               <- Upcoming fixtures scraper
│   ├── ingest_football_data_uk.py       <- Optional Football-Data.co.uk archive curator
│   ├── predict_marquee_upcoming_master.py
│   └── archive/                         <- Superseded legacy healers & one-off scripts
└── archive/                             <- Non-destructive historical archive (launchers, engine_legacy, leagues)
```

---

## 🧭 Key Documents & Quick Start

1. **🤖 System Prompt & Constitution**: [research/00_START_HERE_SYSTEM_PROMPT.md](file:///d:/Project/Desk/sports/soccer/research/00_START_HERE_SYSTEM_PROMPT.md)
2. **📌 Live State & Handoff Checkpoint**: [research/01_LIVE_STATE_CHECKPOINT.md](file:///d:/Project/Desk/sports/soccer/research/01_LIVE_STATE_CHECKPOINT.md)
3. **🌟 Canonical Operating System (11 Laws)**: [research/02_OPERATING_SYSTEM_11_LAWS.md](file:///d:/Project/Desk/sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md)
4. **📘 Plain-English Operations & Commands Manual**: [OPERATIONS_AND_COMMANDS_GUIDE.md](file:///d:/Project/Desk/sports/soccer/OPERATIONS_AND_COMMANDS_GUIDE.md)

---

## 📊 Verified Baselines & Capital Governance (Law 11)

> [!CAUTION]
> **Capital Protection Hold (Law 11)**: Live capital deployment remains **LOCKED** pending Law 11 calibration & live paper-tracking clearance. Earlier `+260u`–`+297u` headlines were formally retracted; the honest 6-league goals-only baseline ([reports/clean_audit_summary.json](file:///d:/Project/Desk/sports/soccer/reports/clean_audit_summary.json)) is `-146.72u` (`-11.94%` ROI).

- **Milestone 9 Locked Champions** (full metrics in [research/01_LIVE_STATE_CHECKPOINT.md](file:///d:/Project/Desk/sports/soccer/research/01_LIVE_STATE_CHECKPOINT.md)):
  - **Italy Serie A**: `+38.49u` (`+48.11%` ROI, `2.00u` DD on 300-Holdout)
  - **Italy Serie B (v4)**: `+19.19u` (`+21.81%` ROI on 300-Holdout; `+85.00u` / `+19.14%` ROI across 1,200 OOS)
  - **Japan J1 League (v2)**: `+3.00u` (`+7.50%` ROI on 300-Holdout; `+30.81u` / `+23.34%` ROI across 1,200 OOS)
  - **Japan J2 League (v3)**: `+3.31u` (`+30.09%` ROI on 300-Holdout; `+25.89u` / `+44.64%` ROI across 1,200 OOS)
  - **Netherlands Eredivisie (v2 — Research Hold)**: `+37.40u` (`+13.12%` ROI across 1,200 OOS; BTTS Law 11 PASS `-5.6 bps`)

---

## 🔄 Central Database, Healing & Daily Sync

- **Central Master Database (SSOT)**: [data/soccer_historical.csv](file:///d:/Project/Desk/sports/soccer/data/soccer_historical.csv) (**`1,258,470` rows**, complete `A → Zimbabwe` + validated archive hydration).
- **Full-DB Healer**: [scripts/heal_corrupt_odds.py](file:///d:/Project/Desk/sports/soccer/scripts/heal_corrupt_odds.py) + [heal_corrupt_odds.bat](file:///d:/Project/Desk/sports/soccer/heal_corrupt_odds.bat) (`50`-row atomic CSV/JSON + `.bak` checkpoints, interactive worker selector `1–20`, Option `[2]` retries both skipped AND partial `None OU/BTTS` rows).
- **Daily Rolling & Current-Season Sync**: [scripts/sync_latest_soccer_historical.py](file:///d:/Project/Desk/sports/soccer/scripts/sync_latest_soccer_historical.py) + [sync_latest_matches.bat](file:///d:/Project/Desk/sports/soccer/sync_latest_matches.bat).
