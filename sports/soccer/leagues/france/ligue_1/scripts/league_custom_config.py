"""
Per-League Custom Regime & Encyclopedia Model Plugin — FRANCE LIGUE 1
=====================================================================
Physical DNA:
  - Compact tactical low-block conservatism, disciplined defensive spacing, elevated
    0-0 / 1-0 clean-sheet lockouts, and balanced two-sided Over/Under pricing.
  - Emphasizes Two-Stage Zero-Inflated Hurdle GLMs (Cragg 1971 / Lambert 1992),
    RBF-Kernel Support Vector Machines, and slow-decay defensive persistence (`dc_xi = 0.0016`).
"""

from sports.soccer.engine.vnext2_pipeline import LeagueCustomConfig

LEAGUE_CUSTOM_CONFIG = LeagueCustomConfig(
    regime_mode="low_block_attrition",
    regime_description="French Tactical Low-Block & Zero-Inflated Clean-Sheet Attrition",
    dc_xi=0.0016,
    top_k_features=50,
    tot_model_specs=[
        ("HurdleGLM-Slow", "hurdle", 3.5),
        ("HurdleGLM-Fast", "hurdle", 1.5),
        ("RBFSVM-Slow", "svm_rbf", 3.2),
        ("LGBPois-Slow", "lgbp", 3.5),
        ("XGBPois-Slow", "xgbp", 3.4),
        ("CatBin-Slow", "catb", 3.0),
        ("ETBin-Slow", "et", 3.5),
        ("ENetLogit-Slow", "enet", 3.4),
    ],
    bt_model_specs=[
        ("SVMFact-Slow", "svmf", 3.2),
        ("LogFact-Slow", "logf", 3.2),
        ("LGBFact-Slow", "lgbf", 3.5),
        ("XGBFact-Fast", "xgbf", 1.5),
        ("CatBin-Slow", "catb", 3.2),
        ("ETFact-Slow", "etf", 3.5),
        ("MLPFact-Slow", "mlpf", 3.0),
        ("ENetBin-Slow", "enet", 3.4),
    ],
    notes="Custom French defensive conservatism & zero-inflation hurdle specialist suite.",
)
