"""
sports/soccer/engine
========================================================================================
Institutional Quantitative Soccer Production Engine (Zero-FDUK Oracle Architecture):
Exposes core modules for 54-League Green Tier Gatekeeping, FDUK-Free Dataset Sanitation
& `/h2h/` Bleed Purging, Overdispersed Dixon-Coles & Coherent Cross-Market Harmonization,
Stateful Pre-Match Feature Extraction, Unified Single-Brain Turnkey Onboarding,
Probability Floor Gates, Standardized Excel Workbooks, and Interactive Visualizers.
========================================================================================
"""

import sys
from pathlib import Path

_pkg_root = str(Path(__file__).resolve().parents[3])
if _pkg_root not in sys.path:
    sys.path.insert(0, _pkg_root)

from sports.soccer.engine.competition_registry import (
    CompetitionSpec,
    GREEN_54_LIST,
    SPECS_BY_ID,
    SPECS_BY_KEY,
    get_competition_spec,
    resolve_competition,
)
from sports.soccer.engine.data_sanitizer import (
    build_metabolic_rest_index,
    canonicalize_team_name,
    extract_clean_competition_from_ssot,
    load_master_historical_parquet,
    purge_domestic_h2h_bleed,
    sanitize_league_dataset,
    sanitize_odds_dataframe,
)
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.feature_engine import OracleFeatureBuilder
from sports.soccer.engine.probability_gates import (
    apply_match_exposure_cap,
    calculate_interleaved_portfolio_metrics,
    calculate_portfolio_metrics,
    evaluate_btts_bet,
    evaluate_double_chance_bet,
    evaluate_totals_bet,
)
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    calculate_dutch_1x2,
    compute_3d_market_shocks,
    compute_executable_dc_odds,
    devig_power_odds,
    extract_1x2_from_matrix,
    extract_coherent_market_probs,
    frank_copula,
    generate_base_copula_matrix,
    gumbel_copula,
    harmonize_scoreline_matrix,
    solve_coherent_btts_from_cross_markets,
    solve_coherent_totals_from_cross_markets,
)
from sports.soccer.engine.universal_tracker import (
    UNIVERSAL_FEATURE_COLS,
    UniversalDomainTracker,
)
from sports.soccer.engine.visualizer_builder import build_interactive_visualizer_html
from sports.soccer.engine.vnext2_pipeline import (
    ChampionBundle,
    LeagueCustomConfig,
    StreamGateConfig,
    diagnose_league_dna_and_config,
    refresh_global_champions_registry,
    run_director_4point_eyeball_audit,
    run_turnkey_league_pipeline,
)
from sports.soccer.engine.workbook_standardizer import (
    PLAIN_ENGLISH_HEADERS,
    SHEET1_HEADERS,
    build_canonical_audit_workbook,
)

__all__ = [
    "CompetitionSpec",
    "GREEN_54_LIST",
    "SPECS_BY_ID",
    "SPECS_BY_KEY",
    "get_competition_spec",
    "resolve_competition",
    "build_metabolic_rest_index",
    "canonicalize_team_name",
    "extract_clean_competition_from_ssot",
    "load_master_historical_parquet",
    "purge_domestic_h2h_bleed",
    "sanitize_league_dataset",
    "sanitize_odds_dataframe",
    "TimeDecayedDixonColesMLE",
    "OracleFeatureBuilder",
    "apply_match_exposure_cap",
    "calculate_interleaved_portfolio_metrics",
    "calculate_portfolio_metrics",
    "evaluate_btts_bet",
    "evaluate_double_chance_bet",
    "evaluate_totals_bet",
    "build_dixon_coles_matrix",
    "calculate_dutch_1x2",
    "compute_3d_market_shocks",
    "compute_executable_dc_odds",
    "devig_power_odds",
    "extract_1x2_from_matrix",
    "extract_coherent_market_probs",
    "frank_copula",
    "generate_base_copula_matrix",
    "gumbel_copula",
    "harmonize_scoreline_matrix",
    "solve_coherent_btts_from_cross_markets",
    "solve_coherent_totals_from_cross_markets",
    "UNIVERSAL_FEATURE_COLS",
    "UniversalDomainTracker",
    "build_interactive_visualizer_html",
    "ChampionBundle",
    "LeagueCustomConfig",
    "StreamGateConfig",
    "diagnose_league_dna_and_config",
    "refresh_global_champions_registry",
    "run_director_4point_eyeball_audit",
    "run_turnkey_league_pipeline",
    "PLAIN_ENGLISH_HEADERS",
    "SHEET1_HEADERS",
    "build_canonical_audit_workbook",
]
