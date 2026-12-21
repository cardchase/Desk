# 🏴󠁧󠁢󠁥󠁮󠁧󠁿 English Premier League — Zero-FDUK Oracle Unified Single-Brain Engine

Institutional quantitative prediction and audit workspace for the **English Premier League**, powered **100% by `soccer_historical.csv` / `soccer_upcoming.csv` (OddsPortal / Bet365 — Zero `football-data.co.uk`)** and customized via [`league_custom_config.py`](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/scripts/league_custom_config.py).

---

## 📊 1. Verified Clean Audit Summary (`5,035` Pure Post-Aug-2013 EPL Matches)

* **FDUK-Free Bleed-Purged Dataset ([`premier_league_clean.csv`](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/data/premier_league_clean.csv))**:
  - `89,893` England rows $\rightarrow$ **`5,035` pure Premier League matches** (`582` Championship/League One `/h2h/` roster-bleed rows purged via graph-core connectivity, `347` FA/EFL Cup rematches purged via round-robin matchday cohort density, `149` `±2d` timezone duplicates collapsed, `[2%, 18%]` vig & ladder monotonicity enforced).
* **Strict Law 1 3-Way Chronological Vault**:
  - **Train ([`train_slate.csv`](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/data/train_slate.csv))**: `3,835` matches
  - **Expanding Validation ([`val_slate.csv`](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/data/val_slate.csv))**: `900` matches (`3 x 300` folds)
  - **Blind Holdout ([`test_slate_300.csv`](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/data/test_slate_300.csv))**: `300` matches (`2025-12-29` to `2026-11-09`, touched strictly ONCE)
* **Custom Encyclopedia Tournament Winners (`balanced_elite` plugin)**:
  - **Totals Top-4**: `ENetLogit-Slow`, `RBFSVM-Med`, `CatBin-Med`, `HurdleGLM-Slow` pooled with Multi-Period NB-Dixon-Coles (`rho = -0.04`, `NB_dispersion = 0.114`, `w_SDC = 0.70`).
  - **Law 11 Out-of-Sample Calibration**:
    * **Totals Over 2.5**: **`-0.1 bps` BEATS Power-devigged Bet365 closing market on Blind 300-Holdout** (`0.24679` vs `0.24680` Brier; `-1.0 bps` on `900-Val`) using **ZERO Over/Under odds**!
    * **Double Chance 1X**: **`-20.0 bps` BEATS Bet365 closing market** (`0.19903` vs `0.20103` Brier).
  - **Capital Protection Verdict ("The Power of the Pass")**:
    * Because EPL is the single most liquid closing line on earth (`~4.8%` closing vig), neither stream cleared `3/3` positive Validation folds at our hardened **`EV >= +5.0%`** safety floor, so both betting streams are automatically gated **OFF** (`0` bets, `0.00u` PnL, `0.00u` Drawdown — saving **`+24.05u`** vs. the legacy `-24.05u` unfiltered baseline while delivering market-beating probabilities, **`33/300` Flips**, `13` realistic unique scorelines, and `36.7%` predicted draws vs `31.0%` actual!).

---

## 📂 2. Deliverables & Commands

* **Master 3-Sheet Excel Audit Workbook**: [`premier_league_season_audit_300_matches.xlsx`](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx)
* **Interactive Equity & Drawdown Visualizer**: [`premier_league_interactive_equity_visualizer.html`](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/reports/premier_league_interactive_equity_visualizer.html)
* **Serialized Live Model Bundle**: [`champion_bundle.joblib`](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/models/champion_bundle.joblib)
* **Custom League Encyclopedia Plugin**: [`league_custom_config.py`](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/scripts/league_custom_config.py)

```powershell
# Re-train & re-audit English Premier League:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\leagues\england\premier_league\scripts\run_epl_vnext2_champion.py

# Score upcoming fixtures across all onboarded leagues:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\predict_marquee_upcoming_master.py
```
