# 🏀 NBA Quantitative Prediction & Auditing System

Welcome to the **NBA Quantitative Analytics & Betting System**.

This system is engineered for institutional sports betting research, featuring automated web scraping, LightGBM machine learning models, joint covariance cross-market consistency, and an append-only audit ledger with Closing Line Value (CLV%) telemetry.

---

## 📚 Essential Documentation

| Document | Purpose |
| :--- | :--- |
| **[`MODEL_RESEARCH_PLAYBOOK.md`](MODEL_RESEARCH_PLAYBOOK.md)** | **Start here for AI chats!** Contains copy-and-paste discussion prompts, the 20–25 game sample size rule, and diagnostic flag decoding. |
| **[`scripts/README.md`](scripts/README.md)** | Comprehensive technical architecture, mathematical proofs, Elo formulation, and low-level ML docs. |

---

## ⚡ Quick Commands

### 1. Daily Prediction Run (Night before games)
```powershell
python sports/basketball/nba/scripts/run_nba_predictions.py
```
* Syncs historical scores, trains ML models, applies the **Joint Covariance Filter**, outputs the **Actionable Checklist**, and logs bets to `data/betting_audit_ledger.csv` as `PENDING`.

### 2. Settle Bets & View Model Scorecard (After games finish)
```powershell
python sports/basketball/nba/scripts/settle_bets.py
```
* Matches pending bets with finished games in `data/nba_historical.csv`, grades them (WIN/LOSS/PUSH), computes Closing Line Value (CLV%), and prints the version scorecard.

### 3. Sync Historical Box Scores
```powershell
python sports/basketball/nba/scripts/update_nba_history.py
```
* Scrapes newly finished matches from OddsPortal into `data/nba_historical.csv` and automatically triggers `settle_bets.py`.

---

## 📁 Key Data Files

* **`data/actionable_betting_checklist.csv`**: The daily executive card for bet placements.
* **`data/weekly_betting_card.csv`**: Granular multi-market predictions across all upcoming games.
* **`data/betting_audit_ledger.csv`**: The permanent, immutable flight recorder tracking all past and pending bets.
* **`data/nba_historical.csv`**: Master historical training base (12,860+ games with quarter progression and odds).

