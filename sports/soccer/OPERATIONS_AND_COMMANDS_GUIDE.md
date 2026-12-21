# 📘 Soccer Quantitative Syndicate — Master Operations & Commands Guide
### One-Stop Plain-English Manual for Scraping, Healing, Turnkey Modeling, Live Predictions & Verification
**Location**: `sports/soccer/OPERATIONS_AND_COMMANDS_GUIDE.md`

---

## 1. The Big Picture (How the Entire System Works in 60 Seconds)

1. **Single Master Database (100% OddsPortal / Bet365 — Zero `FDUK` in Models)**:
   - Every historical match lives in **[`sports/soccer/data/soccer_historical.csv`](file:///d:/Project/Desk/sports/soccer/data/soccer_historical.csv)** (**`1,258,470` rows**), automatically cached on read to **[`sports/soccer/data/soccer_historical.parquet`](file:///d:/Project/Desk/sports/soccer/data/soccer_historical.parquet)** (`<0.2s` load time, auto-refreshed whenever the CSV changes).
   - `sports/soccer/data/football_data_uk/` is kept on disk **strictly for human browsing** — **no engine, feature builder, or prediction script is allowed to use it** (enforced automatically by `tests/test_soccer_v4_engine.py`).

2. **Custom Per-League Training & Encyclopedia Models on Shared Safety Rails**:
   - Every league has distinct physical DNA (e.g., Norway Eliteserien artificial turf & summer goal surge; France Ligue 1 & Italy Serie A/B defensive zero-inflation; UEFA heavy-tail mismatches; Japan J1/J2 parity).
   - **[`sports/soccer/engine/vnext2_pipeline.py`](file:///d:/Project/Desk/sports/soccer/engine/vnext2_pipeline.py)** automatically diagnoses each league's physical DNA on `Train` (or loads a custom per-league plugin from `sports/soccer/leagues/<region>/<league>/scripts/league_custom_config.py`) and runs a league-specific 16-model tournament across 10 paradigms from [`encyclopedia_of_predictive_models.md`](file:///d:/Project/Desk/sports/soccer/research/reference/encyclopedia_of_predictive_models.md) (`HurdleGLM`, `LGBM-Poisson`, `XGB-Poisson`, `CatBoost`, `ExtraTrees`, `RandomForest`, `RBF-SVM`, `Neural MLP`, `ElasticNet`, `Kalman State-Space`, `Karlis-Ntzoufras Shared Tempo`, `Factorized BTTS`), while keeping `/h2h/` bleed purging, `[2%, 18%]` vig sanitization, `3/3` Val-fold + Law 11 calibration gating (`EV >= 1.05`, `Odds >= 1.50`), 3-sheet Excel `workbook_standardizer.py` formatting, and `models/champion_bundle.joblib` serialization 100% standardized.

3. **One Universal Live Predictor (`<2 Seconds`)**:
   - **[`sports/soccer/scripts/predict_marquee_upcoming_master.py`](file:///d:/Project/Desk/sports/soccer/scripts/predict_marquee_upcoming_master.py)** automatically loads every onboarded `models/champion_bundle.joblib` and scores all fixtures in **[`sports/soccer/data/soccer_upcoming.csv`](file:///d:/Project/Desk/sports/soccer/data/soccer_upcoming.csv)** with exact train/serve parity.

---

## 2. Turnkey Modeling, Auditing & Live Prediction Commands

> Run all commands from `d:\Project\Desk` in Windows PowerShell (`;` separator, never `&&`).

### A. Train, Audit & Build Deliverables for Any Green Tier League (1 Command)
```powershell
# By Country + Competition name (any of the 54 Green Tier competitions):
d:\Project\Desk\.venv\Scripts\python.exe -m sports.soccer.engine.vnext2_pipeline --country "England" --competition "Premier League"
d:\Project\Desk\.venv\Scripts\python.exe -m sports.soccer.engine.vnext2_pipeline --country "Norway" --competition "Eliteserien"
d:\Project\Desk\.venv\Scripts\python.exe -m sports.soccer.engine.vnext2_pipeline --country "Spain" --competition "LaLiga"

# Or by canonical league_key:
d:\Project\Desk\.venv\Scripts\python.exe -m sports.soccer.engine.vnext2_pipeline --league premier_league
```

### B. Rebuild & Re-Verify All Onboarded Competitions + Global Portfolio Visualizer
```powershell
d:\Project\Desk\.venv\Scripts\python.exe -m sports.soccer.engine.vnext2_pipeline --all-onboarded
```

### C. Scrape Upcoming Fixtures & Generate Live Predictions
```powershell
# Step 1: Scrape upcoming fixtures + deep Bet365 multi-period markets (1X2, 1H/2H, OU0.5..5.5, BTTS, DC, DNB):
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\soccer_upcoming.py --days 3

# Step 2: Score all upcoming matches across every onboarded Champion Bundle:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\predict_marquee_upcoming_master.py
```
Outputs are written to:
- [`sports/soccer/reports/upcoming_slate_master_predictions.csv`](file:///d:/Project/Desk/sports/soccer/reports/upcoming_slate_master_predictions.csv) (full probabilities, xG, scoreline, shock alerts & decisions)
- [`sports/soccer/reports/upcoming_actionable_tickets.csv`](file:///d:/Project/Desk/sports/soccer/reports/upcoming_actionable_tickets.csv) (only tickets passing `3/3` Val-fold gates, `Odds >= 1.50`, and `EV >= 1.05`)

### D. Full Codebase, Zero-FDUK & 10-Point Automated Test Verification
```powershell
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\engine\verify_codebase_integrity.py
```
*(Or run the 10-point unit test suite standalone in ~2s: `d:\Project\Desk\.venv\Scripts\python.exe tests\test_soccer_v4_engine.py`)*

### E. Optional Goals-Only Academic Baseline Auditor (Isolated Filenames)
Runs the pure goals-only baseline (`*_goals_baseline_300_matches.xlsx` & `goals_only_baseline_summary.json` — never overwrites Oracle Champion workbooks):
```powershell
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\engine\clean_walkforward_auditor.py
```

---

## 3. Database Scraping, Daily Sync & Odds Healing Commands

### A. Interactive One-Click Control Centers
- **Odds Healer Menu**: Double-click [`sports/soccer/heal_corrupt_odds.bat`](file:///d:/Project/Desk/sports/soccer/heal_corrupt_odds.bat) or run:
  ```powershell
  d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --menu
  ```
- **Daily Rolling Match Sync Menu**: Double-click [`sports/soccer/sync_latest_matches.bat`](file:///d:/Project/Desk/sports/soccer/sync_latest_matches.bat) or run:
  ```powershell
  d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\sync_latest_soccer_historical.py --menu
  ```

### B. Direct CLI Commands for Syncing & Healing
```powershell
# Sync latest completed matches worldwide over the last 7 days:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\sync_latest_soccer_historical.py --mode by-date --days 7 --workers 6

# Sync current season for the 54 Green Tier marquee competitions only:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\sync_latest_soccer_historical.py --mode current-season --green-only --workers 6

# Check healing status & health (zero scraping):
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --status

# Heal a specific competition before onboarding:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --country "spain" --competition "laliga" --workers 4

# Retry previously skipped / timed-out URLs:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --retry-skipped --workers 3

# Atomically merge healed patches into soccer_historical.csv (ONLY when soccer_historical.py is stopped!):
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --merge
```
> **IP Rate-Limit Rule**: Avoid running `soccer_historical.py`, `sync_latest_soccer_historical.py`, and `heal_corrupt_odds.py` simultaneously from the same IP address so OddsPortal does not trigger `http_429` / `[Landing Fallback]` throttling.

---

## 4. Complete Project Map (Where Every Key File Lives)

### Data & Cache (`sports/soccer/data/`)
- [`soccer_historical.csv`](file:///d:/Project/Desk/sports/soccer/data/soccer_historical.csv) — Master historical SSOT (`1,258,470` rows)
- [`soccer_historical.parquet`](file:///d:/Project/Desk/sports/soccer/data/soccer_historical.parquet) — Auto-synced Zstd read-only columnar cache (`74.5 MB`, `<0.2s` reload)
- [`soccer_upcoming.csv`](file:///d:/Project/Desk/sports/soccer/data/soccer_upcoming.csv) — Upcoming fixtures & Bet365 pre-match odds
- [`competitions_catalog.json`](file:///d:/Project/Desk/sports/soccer/data/competitions_catalog.json) — Competition URL & taxonomy catalog

### Core Production Engine (`sports/soccer/engine/` — 12 Modules)
- [`competition_registry.py`](file:///d:/Project/Desk/sports/soccer/engine/competition_registry.py) — 54 Green Tier competitions & Non-Green hard gatekeeper
- [`data_sanitizer.py`](file:///d:/Project/Desk/sports/soccer/engine/data_sanitizer.py) — Parquet cache loader, club-alias normalizer, FDUK-free `/h2h/` bleed purger, 90m shootout restorer, metabolic rest calendar & odds vig sanitizer
- [`dixon_coles_mle.py`](file:///d:/Project/Desk/sports/soccer/engine/dixon_coles_mle.py) — L-BFGS-B Time-Decayed Dixon-Coles (1997) MLE
- [`scoreline_harmonizer.py`](file:///d:/Project/Desk/sports/soccer/engine/scoreline_harmonizer.py) — Negative-Binomial Dixon-Coles, vectorized `81x81` multi-period cross-market solvers, 2D IPFP RAS, Power devigging, 1X2 Dutching optimizer & 3D Market Shocks
- [`feature_engine.py`](file:///d:/Project/Desk/sports/soccer/engine/feature_engine.py) — Stateful, serializable `OracleFeatureBuilder` (strictly leak-free `X_totals`, `X_btts`, `X_dc`)
- [`vnext2_pipeline.py`](file:///d:/Project/Desk/sports/soccer/engine/vnext2_pipeline.py) — **Canonical One-Command Turnkey Runner & `ChampionBundle` Serializer**
- [`workbook_standardizer.py`](file:///d:/Project/Desk/sports/soccer/engine/workbook_standardizer.py) — Canonical 3-sheet Excel audit workbook generator
- [`visualizer_builder.py`](file:///d:/Project/Desk/sports/soccer/engine/visualizer_builder.py) — Dual-chart Chart.js Equity & Drawdown HTML generator
- [`universal_tracker.py`](file:///d:/Project/Desk/sports/soccer/engine/universal_tracker.py) — Opponent-adjusted Elo/EWMA & 9-day metabolic rest tracker
- [`probability_gates.py`](file:///d:/Project/Desk/sports/soccer/engine/probability_gates.py) — Symmetric highest-EV ticket evaluator (`Odds >= 1.50`, `EV >= 1.05`)
- [`consensus_engine.py`](file:///d:/Project/Desk/sports/soccer/engine/consensus_engine.py) — Slope-protected 1-parameter temperature scaling & consensus voting
- [`verify_codebase_integrity.py`](file:///d:/Project/Desk/sports/soccer/engine/verify_codebase_integrity.py) — Full syntax, import, zero-FDUK & 10-point unit-test verifier

### Active Scripts (`sports/soccer/scripts/` — 5 Core Scripts)
- [`soccer_historical.py`](file:///d:/Project/Desk/sports/soccer/scripts/soccer_historical.py) — Main historical scraper
- [`heal_corrupt_odds.py`](file:///d:/Project/Desk/sports/soccer/scripts/heal_corrupt_odds.py) — Concurrent-safe odds healer & atomic merger
- [`sync_latest_soccer_historical.py`](file:///d:/Project/Desk/sports/soccer/scripts/sync_latest_soccer_historical.py) — Rolling by-date & current-season sync
- [`soccer_upcoming.py`](file:///d:/Project/Desk/sports/soccer/scripts/soccer_upcoming.py) — Upcoming fixtures & deep Bet365 odds scraper
- [`predict_marquee_upcoming_master.py`](file:///d:/Project/Desk/sports/soccer/scripts/predict_marquee_upcoming_master.py) — Universal live upcoming predictor

### Master Governance & Verified Registries
- [`00_START_HERE_SYSTEM_PROMPT.md`](file:///d:/Project/Desk/sports/soccer/research/00_START_HERE_SYSTEM_PROMPT.md) — Universal initializer prompt & anti-drift guardrails
- [`01_LIVE_STATE_CHECKPOINT.md`](file:///d:/Project/Desk/sports/soccer/research/01_LIVE_STATE_CHECKPOINT.md) — Live verified 12-league portfolio & handoff checkpoint
- [`02_OPERATING_SYSTEM_11_LAWS.md`](file:///d:/Project/Desk/sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md) — The 11 Quantitative Laws & Turnkey SOP
- [`oracle_champions_registry.json`](file:///d:/Project/Desk/sports/soccer/reports/oracle_champions_registry.json) — Machine-verified ledger of all onboarded competitions
- [`clean_audit_summary.json`](file:///d:/Project/Desk/sports/soccer/reports/clean_audit_summary.json) — Synchronized global summary JSON
- [`global_syndicate_interactive_equity_visualizer.html`](file:///d:/Project/Desk/sports/soccer/reports/global_syndicate_interactive_equity_visualizer.html) — Multi-league interactive equity & drawdown dashboard
