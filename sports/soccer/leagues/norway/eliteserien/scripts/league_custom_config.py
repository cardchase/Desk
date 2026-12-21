"""
Per-League Custom Regime & Encyclopedia Model Plugin — NORWAY ELITESERIEN
=========================================================================
Physical DNA:
  - Artificial turf pitches across high-latitude / Arctic Circle venues (fast ball skid,
    elevated shot velocity, ~3.0+ goals/match, high bilateral transition variance).
  - Strong Apr-May spring cold start vs. Aug-Oct late-summer scoring surge.
  - Fast recency decay (`dc_xi = 0.0023`, `hl_fast = 1.0y`) + Karlis-Ntzoufras shared
    tempo shock + Neural MLP / Hurdle / GBDT / ExtraTrees tournament.
"""

from sports.soccer.engine.vnext2_pipeline import LeagueCustomConfig

LEAGUE_CUSTOM_CONFIG = LeagueCustomConfig(
    regime_mode="nordic_turf",
    regime_description="Nordic Artificial-Turf Ball-Skid & High-Latitude Seasonal Surge",
    dc_xi=0.0023,
    top_k_features=44,
    tot_model_specs=[
        ("LGBPois-FastTurf", "lgbp", 1.0),
        ("XGBPois-MedTurf", "xgbp", 2.4),
        ("HurdleGLM-Fast", "hurdle", 1.5),
        ("ETBin-Slow", "et", 3.2),
        ("RFBin-Med", "rf", 2.2),
        ("CatBin-Fast", "catb", 1.4),
        ("MLPNet-Turf", "mlp_net", 2.2),
        ("ENetLogit-Slow", "enet", 2.8),
    ],
    bt_model_specs=[
        ("XGBFact-FastTurf", "xgbf", 1.1),
        ("LGBFact-Slow", "lgbf", 2.8),
        ("ETFact-Slow", "etf", 3.2),
        ("CatBin-Fast", "catb", 1.4),
        ("SVMFact-RBF", "svmf", 2.2),
        ("MLPFact-Turf", "mlpf", 2.2),
        ("LogFact-Fast", "logf", 1.5),
        ("ENetBin-Slow", "enet", 2.8),
    ],
    notes="Custom Nordic artificial-turf & spring-to-autumn seasonal velocity configuration.",
)
