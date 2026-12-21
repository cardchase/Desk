# Brazil Série A + Série B Joint Benchmark Testbed

## Overview
- **Country**: Brazil
- **Competitions**: Série A and Série B Combined
- **Primary Data**: `data/brazil_serie_a_b.csv` (14,361 completed matches)
- **Purpose**: Multi-tier cross-league transfer learning, deep neural network edge detection, and joint walk-forward backtesting.

## Pipeline Scripts (`scripts/`)
1. `normalize_brazil.py`: Isolates Brazilian Série A & B from master historical records, sanitizes dates/scores/odds, and produces train/test slates.
2. `train_brazil_model.py`: Trains physics-based Dixon-Coles and gradient-boosted trees.
3. `train_nn_edge_detector.py`: Deep neural network edge detector for market inefficiencies.
4. `save_nn_models.py`: Serializes model checkpoints and feature scalers.
5. `predict_brazil_slate.py`: Out-of-sample forward inference and evaluation.

