"""
Per-League Custom Regime & Encyclopedia Model Plugin — ENGLISH PREMIER LEAGUE
=============================================================================
Physical DNA:
  - Deepest global closing liquidity, intense 5-substitution physical pressing, weak
    modern home advantage, and high mid-table squad parity.
  - Pairs multi-period Bet365 cross-market physics with Hurdle GLM, RBF-SVM, Neural MLP,
    Poisson GBDTs, CatBoost, and ElasticNet across dual recency half-lives.
"""

from sports.soccer.engine.vnext2_pipeline import LeagueCustomConfig

LEAGUE_CUSTOM_CONFIG = LeagueCustomConfig(
    regime_mode="balanced_elite",
    regime_description="English Premier League High-Intensity Pressing & Parity Regime",
    dc_xi=0.0018,
    top_k_features=48,
    tot_model_specs=[
        ("LGBPois-Slow", "lgbp", 3.5),
        ("LGBPois-Fast", "lgbp", 1.3),
        ("XGBPois-Slow", "xgbp", 3.2),
        ("HurdleGLM-Slow", "hurdle", 3.0),
        ("RBFSVM-Med", "svm_rbf", 2.6),
        ("MLPNet-Med", "mlp_net", 2.5),
        ("CatBin-Med", "catb", 2.4),
        ("ENetLogit-Slow", "enet", 3.2),
    ],
    bt_model_specs=[
        ("LGBFact-Slow", "lgbf", 3.5),
        ("XGBFact-Fast", "xgbf", 1.4),
        ("SVMFact-Med", "svmf", 2.6),
        ("MLPFact-Med", "mlpf", 2.6),
        ("CatBin-Slow", "catb", 3.0),
        ("ETFact-Slow", "etf", 3.5),
        ("LogFact-Slow", "logf", 2.8),
        ("ENetBin-Slow", "enet", 3.2),
    ],
    forward_coherent_dc=True,
    full_spectrum_tail_w_flip=1.4,
    notes="Productionized Option B-2.1: Forward-Coherent Upgraded DIBP-MLE Dixon-Coles + Full-Spectrum Tail Scorelines (w_flip=1.4).",
)
