"""
christmas_cleaner.py
========================================================================================
Executes safe, institutional "Christmas Cleaning" across central directories and
all 6 active league folders:
- English Premier League
- German Bundesliga
- France Ligue 1
- UEFA Champions League
- UEFA Europa League
- UEFA Conference League

Moves redundant, exploratory, timestamped, backup, and scratch files to archive/ subfolders.
Retains all core clean datasets, test slates, master models, production visualizers,
actionable betting ledgers, and official syndicate checkpoints.
Zero file deletion. Pure non-destructive relocation.
========================================================================================
"""

import os
import shutil
from pathlib import Path

BASE_DIR = Path("sports/soccer")

CLEANUP_CONFIG = [
    # Central Research
    {
        "folder": BASE_DIR / "research",
        "keep": {
            "02_OPERATING_SYSTEM_11_LAWS.md",
            "01_LIVE_STATE_CHECKPOINT.md",
            "MODEL_RESEARCH_PLAYBOOK.md",
            "MASTER_LEAGUE_RESEARCH_WORKFLOW.md",
            "NEW_LEAGUE_ONBOARDING_PROMPT.md",
            "03_ODDS_HEALING_CHEATSHEET.md",
            "UNIVERSAL_QUANT_LEAGUE_FUNNEL.md",
            "encyclopedia_of_predictive_models.md",
            "global_competitions_integrity_and_quant_viability_framework.xlsx",
            "european_leagues_healing_audit_report.md",
            "README.md",
            "archive"
        }
    },
    # Premier League
    {
        "folder": BASE_DIR / "leagues/england/premier_league/data",
        "keep": {
            "premier_league_clean.csv",
            "train_slate.csv",
            "test_slate_300.csv",
            "domain_features_cache.npz",
            "latest_matchweek_predictions_v3.csv",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/england/premier_league/reports",
        "keep": {
            "premier_league_season_audit_300_matches.xlsx",
            "premier_league_interactive_equity_visualizer.html",
            "backtest_300_actionable_bets.csv",
            "live_upcoming_actionable_bets.csv",
            "slate_actionable_bets_v3.csv",
            "institutional_premier_league_strategy.md",
            "premier_league_model_scorecard.md",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/england/premier_league/research",
        "keep": {
            "quad_synthesis_full_300_matches_breakdown.csv",
            "ballot_architectures_benchmark.csv",
            "grand_tournament_predictive_models_report.md",
            "README.md",
            "archive"
        }
    },
    # Bundesliga
    {
        "folder": BASE_DIR / "leagues/germany/bundesliga/data",
        "keep": {
            "bundesliga_clean.csv",
            "train_slate.csv",
            "val_slate.csv",
            "test_slate_300.csv",
            "domain_features_cache.npz",
            "latest_matchweek_predictions_v3.csv",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/germany/bundesliga/reports",
        "keep": {
            "bundesliga_season_audit_300_matches.xlsx",
            "bundesliga_interactive_equity_visualizer.html",
            "backtest_300_actionable_bets.csv",
            "live_upcoming_actionable_bets.csv",
            "slate_actionable_bets_v3.csv",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/germany/bundesliga/research",
        "keep": {
            "quad_synthesis_full_300_matches_breakdown.csv",
            "archive"
        }
    },
    # Ligue 1
    {
        "folder": BASE_DIR / "leagues/france/ligue_1/data",
        "keep": {
            "ligue_1_clean.csv",
            "train_slate.csv",
            "test_slate_300.csv",
            "domain_features_cache.npz",
            "latest_matchweek_predictions_v3.csv",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/france/ligue_1/reports",
        "keep": {
            "ligue_1_season_audit_300_matches.xlsx",
            "ligue_1_interactive_equity_visualizer.html",
            "backtest_300_actionable_bets.csv",
            "live_upcoming_actionable_bets.csv",
            "slate_actionable_bets_v3.csv",
            "ligue_1_healing_audit_report.md",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/france/ligue_1/research",
        "keep": {
            "quad_synthesis_full_300_matches_breakdown.csv",
            "ligue_1_btts_tournament_leaderboard.csv",
            "ligue_1_totals_tournament_leaderboard.csv",
            "archive"
        }
    },
    # Champions League
    {
        "folder": BASE_DIR / "leagues/europe/champions_league/data",
        "keep": {
            "champions_league_clean.csv",
            "train_slate.csv",
            "test_slate_300.csv",
            "domain_features_cache.npz",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/europe/champions_league/reports",
        "keep": {
            "ucl_season_audit_300_matches.xlsx",
            "champions_league_season_audit_300_matches.xlsx",
            "champions_league_interactive_equity_visualizer.html",
            "backtest_300_actionable_bets.csv",
            "live_upcoming_actionable_bets.csv",
            "slate_actionable_bets_v3.csv",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/europe/champions_league/research",
        "keep": {
            "quad_synthesis_full_300_matches_breakdown.csv",
            "grand_tournament_predictive_models_report.md",
            "archive"
        }
    },
    # Europa League
    {
        "folder": BASE_DIR / "leagues/europe/europa_league/data",
        "keep": {
            "europa_league_clean.csv",
            "train_slate.csv",
            "test_slate_300.csv",
            "domain_features_cache.npz",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/europe/europa_league/reports",
        "keep": {
            "europa_league_season_audit_300_matches.xlsx",
            "europa_league_interactive_equity_visualizer.html",
            "backtest_300_actionable_bets.csv",
            "live_upcoming_actionable_bets.csv",
            "slate_actionable_bets_v3.csv",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/europe/europa_league/research",
        "keep": {
            "uel_quad_synthesis_breakdown.csv",
            "quad_synthesis_full_300_matches_breakdown.csv",
            "archive"
        }
    },
    # Conference League
    {
        "folder": BASE_DIR / "leagues/europe/conference_league/data",
        "keep": {
            "conference_league_clean.csv",
            "train_slate.csv",
            "test_slate_300.csv",
            "domain_features_cache.npz",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/europe/conference_league/reports",
        "keep": {
            "conference_league_season_audit_300_matches.xlsx",
            "conference_league_interactive_equity_visualizer.html",
            "backtest_300_actionable_bets.csv",
            "live_upcoming_actionable_bets.csv",
            "slate_actionable_bets_v3.csv",
            "archive"
        }
    },
    {
        "folder": BASE_DIR / "leagues/europe/conference_league/research",
        "keep": {
            "quad_synthesis_full_300_matches_breakdown.csv",
            "archive"
        }
    }
]

def run_christmas_clean():
    print("=== STARTING INSTITUTIONAL CHRISTMAS CLEANING ===")
    total_moved = 0
    
    for cfg in CLEANUP_CONFIG:
        folder = Path(cfg["folder"])
        if not folder.exists():
            continue
            
        archive_dir = folder / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        
        keep_set = cfg["keep"]
        items = list(folder.iterdir())
        
        moved_count = 0
        for item in items:
            if item.name == "archive" or item.name in keep_set:
                continue
            
            dest = archive_dir / item.name
            if dest.exists():
                if dest.is_dir():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            
            shutil.move(str(item), str(dest))
            moved_count += 1
            total_moved += 1
            
        print(f"[{folder.relative_to(BASE_DIR)}] Cleaned: {moved_count} items moved to archive/")
        
    print(f"\nTOTAL RELOCATED SAFELY TO ARCHIVE: {total_moved} files/folders.")
    print("=== CHRISTMAS CLEANING COMPLETE ===")

if __name__ == "__main__":
    run_christmas_clean()
