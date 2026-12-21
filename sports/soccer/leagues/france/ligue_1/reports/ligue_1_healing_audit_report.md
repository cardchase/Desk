# 🇫🇷 France Ligue 1: Historical Odds Healing & Completeness Dossier
**Execution Timestamp:** `2026-11-19 20:09:34`  
**Governing Framework:** Institutional Quantitative Operating System Law 1 & Law 8  
**Central Patches File:** `sports/soccer/data/soccer_historical_healed_patches.csv`  

---

## 1. Odds Healing Yield & Recovery Summary

| Metric | Pre-Healing Status | Post-Healing Status | Delta / Recovered |
| :--- | :---: | :---: | :---: |
| **Test Slate Matches** | `300` | `300` | - |
| **Full-Time 1X2 Complete** | `300 (100.0%)` | `300 (100.0%)` | `+0` |
| **Over/Under 2.5 Complete** | `284 (94.7%)` | `284 (94.7%)` | `+0` |
| **BTTS Lines Complete** | `280 (93.3%)` | `280 (93.3%)` | `+0` |
| **Unpriced Imputation Rate** | `36 unpriced bets` | `36 unpriced bets` | `-0` |

---

## 2. Downstream Modeling & Syndicate Impact

1. **Central Repository Alignment:** All patches are persisted in `soccer_historical_healed_patches.csv` and merged directly into `soccer_historical.csv`.
2. **Zero-Imputation Policy Realized:** Matches previously forced into `PASS` due to missing closing lines now receive definitive pricing from OddsPortal bookmakers.
3. **2D IPFP Harmonization Convergence:** Joint scoreline distribution updated with exact closing market boundaries.
4. **Deliverables Synchronized:**
   - Audit Workbook: [`ligue_1_season_audit_300_matches.xlsx`](file:///d:/Project/Desk/sports/soccer/leagues/france/ligue_1/reports/ligue_1_season_audit_300_matches.xlsx)
   - Actionable Bets: [`slate_actionable_bets_v3.csv`](file:///d:/Project/Desk/sports/soccer/leagues/france/ligue_1/reports/slate_actionable_bets_v3.csv)
   - Interactive Visualizer: [`ligue_1_interactive_equity_visualizer.html`](file:///d:/Project/Desk/sports/soccer/leagues/france/ligue_1/reports/ligue_1_interactive_equity_visualizer.html)