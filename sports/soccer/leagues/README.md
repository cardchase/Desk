# 🏆 Soccer Quantitative Leagues Hub
### Regional Workspaces, Custom Per-League Encyclopedia Plugins & Standardized Audit Deliverables
**Directory**: `sports/soccer/leagues/`

---

## 🏛️ Regional Directory Architecture (12 Onboarded Green Tier Competitions)

Every competition is organized strictly by **Region / Country** $\rightarrow$ **Competition**:

```text
sports/soccer/leagues/
├── england/
│   └── premier_league/     <- 🏴󠁧󠁢󠁥󠁮󠁧󠁿 English Premier League (`balanced_elite` custom plugin)
├── france/
│   └── ligue_1/            <- 🇫🇷 France Ligue 1 (`low_block_attrition` custom Hurdle + RBF-SVM plugin)
├── germany/
│   └── bundesliga/         <- 🇩🇪 German Bundesliga (`high_press_open` regime)
├── italy/
│   ├── serie_a/            <- 🇮🇹 Italy Serie A (`low_block_attrition` regime)
│   └── serie_b/            <- 🇮🇹 Italy Serie B (`low_block_attrition` custom Hurdle + RBF-SVM plugin)
├── japan/
│   ├── j1_league/          <- 🇯🇵 Japan J1 League (`east_asia_parity` regime)
│   └── j2_league/          <- 🇯🇵 Japan J2 League (`east_asia_parity` regime)
├── netherlands/
│   └── eredivisie/         <- 🇳🇱 Netherlands Eredivisie (`high_press_open` regime)
├── norway/
│   └── eliteserien/        <- 🇳🇴 Norway Eliteserien (`nordic_turf` custom artificial-turf plugin)
└── europe/
    ├── champions_league/   <- 🇪🇺 UEFA Champions League (`continental_mismatch` regime)
    ├── europa_league/      <- 🇪🇺 UEFA Europa League (`continental_mismatch` regime)
    └── conference_league/  <- 🇪🇺 UEFA Europa Conference League (`continental_mismatch` regime)
```

---

## 🧭 Standard 5-Subfolder Layout for Every Competition

1. `data/`: Sanitized Zero-FDUK match datasets (`<league>_clean.csv`, `train_slate.csv`, `val_slate.csv`, and immutable `test_slate_300.csv`).
2. `models/`: Serialized [`champion_bundle.joblib`](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/models/champion_bundle.joblib) containing the stateful `OracleFeatureBuilder`, winning Encyclopedia specialists, coherent `(rho, dispersion)` physics, pooling weights, temperature scalers, and `3/3` Val-fold gates.
3. `reports/`: Canonical 3-sheet Excel audit workbook (`<league>_season_audit_300_matches.xlsx`), interactive Chart.js HTML visualizer (`<league>_interactive_equity_visualizer.html`), actionable bet ledger (`<league>_actionable_bets.csv`), and machine-verified JSON summary (`<league>_champion_summary.json`).
4. `scripts/`: Optional per-league customization plugin (`league_custom_config.py` exporting `LEAGUE_CUSTOM_CONFIG = LeagueCustomConfig(...)`) and thin league wrapper (`run_<league>_champion.py`). Historical pre-Oracle R&D scripts are non-destructively preserved in `scripts/archive/`.
5. `README.md`: Competition-specific regime notes and execution commands.

---

## 📚 Master Governance & Live Metrics
* **Operating System & 11 Laws**: [`sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md`](file:///d:/Project/Desk/sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md)
* **Encyclopedia of Predictive Models**: [`sports/soccer/research/reference/encyclopedia_of_predictive_models.md`](file:///d:/Project/Desk/sports/soccer/research/reference/encyclopedia_of_predictive_models.md)
* **Live Verified Multi-League Scorecard**: [`sports/soccer/reports/README.md`](file:///d:/Project/Desk/sports/soccer/reports/README.md) & [`sports/soccer/reports/oracle_champions_registry.json`](file:///d:/Project/Desk/sports/soccer/reports/oracle_champions_registry.json)
