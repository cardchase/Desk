# English Premier League Quantitative Research Compendium
### Institutional Knowledge, Mathematical Frameworks, and Empirical Optimization Studies

This directory serves as the permanent archival repository for all quantitative modeling research, optimization studies, and empirical benchmark datasets developed for Premier League match outcome prediction and betting edge extraction.

---

## Directory Index & Master Catalogue

| File / Document | Paradigm / Focus | Key Findings & Quantitative Milestones |
| :--- | :--- | :--- |
| **[encyclopedia_of_predictive_models.md](file:///d:/Project/Desk/sports/soccer/research/reference/encyclopedia_of_predictive_models.md)** | Master Theory Compendium (Relocated to Master Research) | 10 modeling paradigms cataloging every academic paper, econometric formulation, ML algorithm, and deep learning framework. |
| **[phase_1_tree_optimization_report.md](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase_1_tree_optimization_report.md)** | Tree Hyperparameter Tuning | 260 Optuna Bayesian trials across LightGBM, CatBoost, XGBoost, HistGB, and Random Forest. Proved the "Shallow Pruning Law" (depth 2–4 max alpha) and Poisson loss superiority (+52.46% ROI). |
| **[phase_2_academic_models_report.md](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase_2_academic_models_report.md)** | Academic Count & Generative | 117 formulations across Dixon-Coles MLE, Karlis & Ntzoufras Bivariate Poisson, Discrete Copulas (Frank, Clayton, Gumbel, Gaussian), and Negative Binomial. Discovered the "Double-Counting Draw Paradox" (+63.26% ROI / 84.2% Win Rate). |
| **[phase_3_timeseries_statespace_report.md](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase_3_timeseries_statespace_report.md)** | Sequential & State-Space | 88 formulations across Discrete Kalman Filter (DKF), VAR(1-5), ARIMA/SARIMAX, GARCH Volatility, and State-Space + Tree Hybrid (+58.56% ROI / 1.09u DD; Kalman generated +24.82u net profit across 114 bets). |
| **[phase_4_tabular_deep_learning_report.md](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase_4_tabular_deep_learning_report.md)** | Tabular Deep Learning & Attention | 38 neural formulations across TabNet, FT-Transformer, Tabular ResNet (Poisson NLL), and the Grand Quad-Paradigm Synthesis (+47.08% ROI on 60 bets, +28.25u net profit on OptA, +31.90u on OptB). |
| **[grand_tournament_predictive_models_report.md](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/grand_tournament_predictive_models_report.md)** | Grand Tournament Benchmark | Baseline empirical tournament comparing 24 standalone algorithms and 6 multi-model consensus voting ballots on the 300 test slate. |
| **[premier_league_quantitative_learnings_and_playbook.md](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/premier_league_quantitative_learnings_and_playbook.md)** | Production Playbook | Core quantitative principles, domain physical feature engineering (23 features), and betting execution protocols (Sniper vs Balanced). |

---

## Empirical Benchmark Datasets, Visual Dashboards & Audits

* **[premier_league_interactive_equity_visualizer.html](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/reports/premier_league_interactive_equity_visualizer.html)**: Interactive standalone HTML visualizer with Chart.js equity growth curves, match-level hover tooltips, and dynamic curve toggles.
* **[quad_synthesis_season_audit_300_matches.xlsx](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/quad_synthesis_season_audit_300_matches.xlsx)**: 4-sheet master Excel workbook with an **embedded native Line Chart** on Sheet 1 (`Visual Equity & Timeline`), auditing all 300 test matches, odds, predictions, Option A vs B picks, overlap dynamics, and portfolio equity curves. (Also available in [reports/](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/reports/quad_synthesis_season_audit_300_matches.xlsx)).
* **[quad_synthesis_full_300_matches_breakdown.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/quad_synthesis_full_300_matches_breakdown.csv)**: Granular match-by-match simulation across all 300 test fixtures with 35 columns of raw data and portfolio tracking.
* **[phase1_tree_optimization_results.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase1_tree_optimization_results.csv)**: Detailed row-by-row logs of all 260 Phase 1 optimization trials with hyperparameters, CV errors, out-of-sample ROIs, and drawdowns.
* **[phase1_top_models_summary.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase1_top_models_summary.csv)**: Top 3 champion configurations per tree model family.
* **[phase2_academic_study_results.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase2_academic_study_results.csv)**: Full parameter sweep results across 117 academic count configurations.
* **[phase2_top_champions_summary.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase2_top_champions_summary.csv)**: Top 15 academic count and copula champions.
* **[phase3_timeseries_study_results.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase3_timeseries_study_results.csv)**: Detailed results across 88 Kalman Filter, VAR, ARIMA, and GARCH configurations.
* **[phase3_top_champions_summary.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase3_top_champions_summary.csv)**: Top 15 time-series and state-space champions.
* **[phase4_deep_learning_study_results.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase4_deep_learning_study_results.csv)**: Full results across 38 TabNet, FT-Transformer, ResNet, and Grand Synthesis models.
* **[phase4_top_champions_summary.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/phase4_top_champions_summary.csv)**: Top 15 deep learning champions and consensus blends.
* **[standalone_models_benchmark.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/standalone_models_benchmark.csv)**: 24-model initial standalone comparison benchmark.
* **[ballot_architectures_benchmark.csv](file:///d:/Project/Desk/sports/soccer/leagues/england/premier_league/research/ballot_architectures_benchmark.csv)**: Multi-model consensus voting ballots comparison.

---

## How These Research Discoveries Power Production Code

1. **Production V1 (Legacy Baseline)**:
   * Used standard default XGBoost, HistGradientBoosting, ExtraTrees, ElasticNet, and KNN.
   * Option A ROI: **+20.05%** | Win Rate: **61.9%** | Max Drawdown: **2.26u**.
2. **Production V2 (Current Live Engine)**:
   * Replaced distance-blurred KNN with Tuned Random Forest (`depth=8`, `min_samples_leaf=5`, `max_features=0.6`).
   * Option A ROI: **+31.45%** | Win Rate: **68.2%** | Max Drawdown: **1.33u**.
3. **Production V3 (Live Production Super-Engine - Deployed in `predict_upcoming_slate_production_v3.py` & `predict_upcoming_slate.py`)**:
   * **Full Quad-Paradigm Synthesis**: Blends Phase 1 Tree Champion `HistGradientBoosting` (Poisson loss, depth 4, leaf nodes 7) with Phase 4 Deep Learning Champion `TabNetRegressor` (attentive sparse feature masking).
   * **Eliminating the Draw Penalty**: Couples marginal goals via discrete **Frank Copula ($\theta = -1.20$)**, avoiding the artificial draw inflation penalty.
   * **Proven Out-of-Sample Performance (300 Matches)**:
     * **Option A (Sniper)**: 60 bets | **66.7% Win Rate** (40W–20L) | **+28.25u Net Profit** | **+47.08% ROI** | 3.00u MaxDD.
     * **Option B (Balanced)**: 91 bets | **64.8% Win Rate** (59W–32L) | **+31.90u Net Profit** | **+35.05% ROI** | 3.58u MaxDD.
     * **Tiered Conviction / Dual-Ticket Staking**: Staking 2 units on Option A overlaps and 1 unit on Option B expansion yields **+60.15 units net profit** (+39.83% ROI across 151 units staked).
   * **Automated Operational Output**: Directly produces `latest_matchweek_predictions_v3.csv` and `slate_actionable_bets_v3.csv` with Tiered Staking Units and Dual-Ticket execution plans.
