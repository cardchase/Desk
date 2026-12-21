# England Championship Quant Pipeline

## Overview
- **Country**: England
- **Competition**: Championship (EFL Championship)
- **Master Dataset**: `data/championship_healed_master.csv` (8,823 validated historical matches)
- **Heal Audit Ledger**: `data/championship_patch_ledger.csv` (8,330 odds cell repairs)

## Directory Structure
- `data/`: Healed master datasets, patch ledgers, and train/test slates.
- `models/`: Model checkpoints and neural network scalers.
- `reports/`: Audit summaries and performance scorecards.
- `scripts/`: Production pipelines and maintenance utilities.

## Production Scripts (`scripts/`)
1. `1_normalize_and_split.py`: Chronological split into Train (8,523 matches) and Out-of-Sample Test (300 matches).
2. `2_train_physics_and_xgb.py`: Fits Dixon-Coles goal expectation decay models and baseline XGBoost.
3. `3_train_nn_edge_detector.py`: Deep neural network targeting market residual mispricings.
4. `4_evaluate_dual_consensus.py`: Walk-forward backtest of the Dual-Engine Consensus Strategy (+10.05% ROI on 300 test slate).
5. `5_test_domain_alpha_features.py`: Stress-testing and feature importance ablation across goal distributions.
6. `6_benchmark_alternative_models.py`: Model zoo benchmark (LightGBM, CatBoost, Logistic Regression, Random Forest).
7. `predict_upcoming_slate.py`: Live production inference pipeline for upcoming fixtures with Kelly bankroll sizing.
8. `patch_master_when_idle.py`: Propagates the 8,330 healed cell patches from the audit ledger directly back into `sports/soccer/data/soccer_historical.csv`.

