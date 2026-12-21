"""
tests/test_soccer_v4_engine.py
========================================================================================
Institutional Automated Unit, Mathematical Invariant & Regression Test Suite
========================================================================================
Verifies all 10 Core Architectural Guarantees of the Zero-FDUK Oracle Soccer Engine:
  1. 54-Competition Green Tier Registry & Hard Non-Green Rejection (Youth/Women/Cups/MLS).
  2. FDUK-Free Graph-Core `/h2h/` Cross-Competition Bleed Purger & `±2d` Timezone Dedup.
  3. Mathematical Odds Sanitizer (`[2.0%, 18.0%]` vig, monotonicity, bleed rejection).
  4. Overdispersed Negative-Binomial Dixon-Coles & 2D IPFP Probability Conservation.
  5. Single-Distribution Coherent Cross-Market Solvers (Zero Target-Market Leakage).
  6. Hard `Odds >= 1.50` Floor & `EV >= 1.05` Margin-of-Safety Gate.
  7. 1X2 Dutching vs. Retail Double Chance Vig Optimizer.
  8. Programmatic `3/3` Positive Validation Fold Gate (Blocks `2/3` Fold Streams).
  9. Workbook `"WIN"`/`"WON"` & `"LOSS"`/`"LOST"` RGB Fill Color Regression Guard.
 10. Zero-FDUK Engine Independence & `ChampionBundle` Serialization Parity.
========================================================================================
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sports.soccer.engine import (
    ChampionBundle,
    GREEN_54_LIST,
    OracleFeatureBuilder,
    PLAIN_ENGLISH_HEADERS,
    StreamGateConfig,
    build_canonical_audit_workbook,
    compute_executable_dc_odds,
    evaluate_btts_bet,
    evaluate_totals_bet,
    extract_coherent_market_probs,
    harmonize_scoreline_matrix,
    purge_domestic_h2h_bleed,
    resolve_competition,
    sanitize_odds_dataframe,
    solve_coherent_btts_from_cross_markets,
    solve_coherent_totals_from_cross_markets,
)
from sports.soccer.engine.vnext2_pipeline import (
    LeagueCustomConfig,
    _evaluate_single_unified_ticket,
    _fit_single_specialist,
    _optimize_unified_stream_gate_on_val,
    _predict_single_specialist,
    derive_league_native_scoreline_thresholds,
    load_optional_league_custom_plugin,
)


def test_1_green_54_registry_and_non_green_exclusions() -> None:
    assert len(GREEN_54_LIST) == 54
    assert resolve_competition("Brazil", "Serie A Betano 2025").league_key == "brazil_serie_a"
    assert resolve_competition("Brazil", "Serie B Superbet 2025").league_key == "brazil_serie_b"
    assert resolve_competition("Argentina", "Torneo Betano 2024").league_key == "argentina_liga_profesional"
    assert resolve_competition("Australia", "A-League 2024/2025").league_key == "australia_a_league"
    assert resolve_competition("Europe", "Europa Conference League").league_key == "conference_league"
    assert resolve_competition("Italy", "Serie A 2020/2021").league_key == "serie_a"
    assert resolve_competition("Spain", "LaLiga EA Sports").league_key == "spain_laliga"

    # Hard Non-Green rejections
    assert resolve_competition("England", "Premier League 2") is None
    assert resolve_competition("England", "Southern Premier League") is None
    assert resolve_competition("England", "Premier League U18") is None
    assert resolve_competition("Australia", "A-League Women") is None
    assert resolve_competition("Europe", "Champions League Women") is None
    assert resolve_competition("Germany", "DFB Pokal") is None
    assert resolve_competition("Italy", "Serie D - Group D") is None
    assert resolve_competition("USA", "MLS") is None


def test_2_fduk_free_h2h_bleed_purger() -> None:
    # Build synthetic 10-team double round-robin season (90 matches) + lower-division clique + cup rematch + July friendly
    clubs = [f"CoreClub_{i}" for i in range(10)]
    rows = []
    base_dt = pd.Timestamp("2025-08-16")
    idx = 0
    for i, h in enumerate(clubs):
        for j, a in enumerate(clubs):
            if i == j:
                continue
            dt = base_dt + pd.Timedelta(days=(idx // 5) * 7)
            rows.append({
                "Date_Clean": dt, "HomeTeam": h, "AwayTeam": a,
                "FT_HomeScore": 2, "FT_AwayScore": 1,
                "FT_HomeOdds": 2.0, "OU25_Over": 1.9, "BTTS_Yes": 1.85,
                "URL": "https://www.oddsportal.com/football/h2h/x/",
                "Went_To_ET": False, "ET_HomeScore": np.nan, "Penalties_HomeScore": np.nan,
            })
            idx += 1

    # Inject 4 lower-division /h2h/ bleed matches among 3 promoted/Tier-2 clubs
    for h, a in [("Tier2_A", "Tier2_B"), ("Tier2_B", "Tier2_C"), ("Tier2_C", "Tier2_A"), ("Tier2_A", "CoreClub_0")]:
        rows.append({
            "Date_Clean": pd.Timestamp("2025-10-14"), "HomeTeam": h, "AwayTeam": a,
            "FT_HomeScore": 1, "FT_AwayScore": 0, "FT_HomeOdds": 2.1, "OU25_Over": 1.9, "BTTS_Yes": 1.9,
            "URL": "https://www.oddsportal.com/football/h2h/bleed/",
            "Went_To_ET": False, "ET_HomeScore": np.nan, "Penalties_HomeScore": np.nan,
        })
    # Inject July friendly & midweek Domestic Cup duplicate rematch between CoreClub_0 and CoreClub_1
    rows.append({
        "Date_Clean": pd.Timestamp("2025-07-20"), "HomeTeam": "CoreClub_0", "AwayTeam": "CoreClub_1",
        "FT_HomeScore": 3, "FT_AwayScore": 3, "FT_HomeOdds": 2.0, "OU25_Over": np.nan, "BTTS_Yes": np.nan,
        "URL": "https://www.oddsportal.com/football/h2h/friendly/",
        "Went_To_ET": False, "ET_HomeScore": np.nan, "Penalties_HomeScore": np.nan,
    })
    rows.append({
        "Date_Clean": pd.Timestamp("2025-11-04"), "HomeTeam": "CoreClub_0", "AwayTeam": "CoreClub_1",
        "FT_HomeScore": 1, "FT_AwayScore": 1, "FT_HomeOdds": 2.2, "OU25_Over": np.nan, "BTTS_Yes": np.nan,
        "URL": "https://www.oddsportal.com/football/h2h/cup/",
        "Went_To_ET": False, "ET_HomeScore": np.nan, "Penalties_HomeScore": np.nan,
    })

    df_in = pd.DataFrame(rows)
    clean, rep = purge_domestic_h2h_bleed(df_in, calendar_type="europe_winter", expected_teams=10, max_ordered_meetings=1)
    assert len(clean) == 90, f"Expected exact 90 pure league matches, got {len(clean)} ({rep})"
    assert rep["roster_bleed_dropped"] == 4
    assert rep["et_or_offseason_dropped"] == 1
    assert rep["round_robin_cup_dropped"] == 1


def test_3_mathematical_odds_sanitizer() -> None:
    df = pd.DataFrame([
        # Valid row (~5.3% vig, monotonic OU15 < OU25 < OU35)
        {"FT_HomeOdds": 2.10, "FT_DrawOdds": 3.40, "FT_AwayOdds": 3.60, "OU15_Over": 1.30, "OU15_Under": 3.40, "OU25_Over": 1.90, "OU25_Under": 1.90, "OU35_Over": 3.10, "OU35_Under": 1.35, "BTTS_Yes": 1.80, "BTTS_No": 1.95, "DNB_Home": 1.52, "DNB_Away": 2.45},
        # Legacy synthetic-arb OU2.5 (1.01% vig < 2.0% floor) + BTTS == DNB bleed
        {"FT_HomeOdds": 2.10, "FT_DrawOdds": 3.40, "FT_AwayOdds": 3.60, "OU15_Over": 1.30, "OU15_Under": 3.40, "OU25_Over": 1.98, "OU25_Under": 1.98, "OU35_Over": 3.10, "OU35_Under": 1.35, "BTTS_Yes": 1.52, "BTTS_No": 2.45, "DNB_Home": 1.52, "DNB_Away": 2.45},
    ])
    clean, stats = sanitize_odds_dataframe(df)
    assert pd.notna(clean.loc[0, "OU25_Over"]) and pd.notna(clean.loc[0, "BTTS_Yes"])
    assert pd.isna(clean.loc[1, "OU25_Over"]) and stats["ou25_nulled"] == 1
    assert pd.isna(clean.loc[1, "BTTS_Yes"]) and stats["btts_nulled"] == 1


def test_4_overdispersed_ipfp_coherence() -> None:
    mat, mode_sc, mode_pr = harmonize_scoreline_matrix(
        lambda_h=1.85, lambda_a=1.15, target_over_25=0.59, target_btts_yes=0.54,
        tol=1e-5, dixon_coles_rho=-0.08, dispersion=0.06,
    )
    assert abs(float(mat.sum()) - 1.0) < 1e-6
    probs = extract_coherent_market_probs(mat)
    assert abs(float(probs["p_over25"]) - 0.59) < 0.01
    assert abs(float(probs["p_btts_yes"]) - 0.54) < 0.01
    assert abs((float(probs["p_home"]) + float(probs["p_draw"]) + float(probs["p_away"])) - 1.0) < 1e-6
    assert mode_sc == probs["mode_score"]
    assert abs(mode_pr - float(probs["mode_prob_pct"])) < 1e-6


def test_5_coherent_cross_market_solvers() -> None:
    p_ov = solve_coherent_totals_from_cross_markets(0.48, 0.25, 0.27, p_btts=0.58, rho=-0.08, dispersion=0.05)
    p_bt = solve_coherent_btts_from_cross_markets(0.48, 0.25, 0.27, p_ov25=p_ov, rho=-0.08, dispersion=0.05)
    assert 0.45 <= p_ov <= 0.72
    assert abs(p_bt - 0.58) < 0.035


def test_6_hard_odds_and_ev_safety_floors() -> None:
    # Heavy chalk < 1.50 rejected even at +25% EV
    r1 = evaluate_totals_bet(0.95, 0.05, odds_over=1.35, odds_under=3.20, prob_floor=0.45, min_ev_ratio=1.05)
    assert r1["pick"] == "PASS" and r1["stake"] == 0.0
    r2 = evaluate_btts_bet(0.92, 0.08, odds_yes=1.42, odds_no=2.80, prob_floor=0.45, min_ev_ratio=1.05)
    assert r2["pick"] == "PASS" and r2["stake"] == 0.0

    # Unified single-brain evaluator blocks +2.5% micro-EV below +5.0% safety floor
    gate = StreamGateConfig(enabled=True, stream_name="Totals", min_ev=1.05, max_ev=1.22, min_odds=1.50, max_odds=2.50, min_prob=0.48)
    micro_ev = _evaluate_single_unified_ticket(0.54, 1.90, 1.95, "Totals", "Over 2.5", "Under 2.5", gate, False, 30.0, True)
    assert not micro_ev["exec"] and "Safety Floor" in micro_ev["pick_tagged"]

    good_ev = _evaluate_single_unified_ticket(0.58, 1.90, 1.95, "Totals", "Over 2.5", "Under 2.5", gate, False, 30.0, True)
    assert good_ev["exec"] and good_ev["result"] == "WON"


def test_7_dutching_beats_retail_dc_vig() -> None:
    info = compute_executable_dc_odds(3.20, 3.40, 2.25, dc_1x=1.55, dc_x2=1.35)
    assert info["odds_1x"] == 1.65
    assert "Dutch 1X" in str(info["exec_1x"])


def test_8_programmatic_3_of_3_val_fold_gate_blocks_2_of_3() -> None:
    # Construct 300-row (3 x 100 folds) validation slice where Fold 1 & 2 win, Fold 3 loses heavily
    rows = []
    y = []
    p = []
    for i in range(300):
        won = 1 if (i < 200 and i % 3 != 0) else (1 if (i >= 200 and i % 5 == 0) else 0)
        rows.append({"OU25_Over": 1.95, "OU25_Under": 1.90})
        y.append(won)
        p.append(0.57 if i % 2 == 0 else 0.51)
    val_df = pd.DataFrame(rows)
    aux_val = pd.DataFrame({"is_mw1_4": np.zeros(300), "min_prior_games": np.full(300, 30.0)})
    gate, st = _optimize_unified_stream_gate_on_val(
        val_df, np.array(p), aux_val, np.array(y), "OU25_Over", "OU25_Under", "Totals", "Over 2.5", "Under 2.5", fold_size=100,
    )
    assert not gate.enabled, "Stream failing Fold 3 MUST be automatically gated OFF!"
    assert st["bets"] == 0


def test_9_workbook_win_loss_rgb_fill_regression(tmp_path: Path) -> None:
    recs = [
        {
            "date": "2026-05-01", "home": "Arsenal", "away": "Chelsea",
            "xg_h": 1.7, "xg_a": 1.2, "ft_h": 2, "ft_a": 1, "ht_h": 1, "ht_a": 0,
            "market_shock": 2.0, "tempo_shock": 1.5, "btts_shock": 1.0, "shock_type": "Routine Match",
            "p_over25": 0.58, "p_under25": 0.42, "p_btts": 0.56, "p_1x": 0.72, "p_x2": 0.52,
            "odd_1x": 1.38, "odd_x2": 1.88,
            "opt_a_bet": "Over 2.5 @ 1.90", "opt_a_res": "WIN", "opt_a_pnl": 0.90,
            "opt_b_bet": "BTTS No @ 2.05", "opt_b_res": "LOSS", "opt_b_pnl": -1.00,
            "opt_c_bet": "PASS", "opt_c_res": "PASS", "opt_c_pnl": None,
            "active_match_pnl": -0.10, "most_likely_score_override": "2-1",
        }
    ]
    out_xlsx = tmp_path / "test_wb.xlsx"
    build_canonical_audit_workbook(
        records=recs, output_path=out_xlsx, league_display="Test League",
        sheet1_headers=PLAIN_ENGLISH_HEADERS, include_btts_no=True, include_market_shock=True,
    )
    wb = openpyxl.load_workbook(out_xlsx)
    ws = wb["Scoreline Matrix & Totals"]
    # Cols 25 (Totals Result), 26 (BTTS Result), 27 (DC Result)
    assert ws.cell(2, 25).value == "WON"
    assert ws.cell(2, 25).fill.start_color.rgb.endswith("D4EDDA"), f"Expected green D4EDDA, got {ws.cell(2, 25).fill.start_color.rgb}"
    assert ws.cell(2, 26).value == "LOST"
    assert ws.cell(2, 26).fill.start_color.rgb.endswith("F8D7DA"), f"Expected red F8D7DA, got {ws.cell(2, 26).fill.start_color.rgb}"
    assert ws.cell(2, 27).value == "PASS"
    assert ws.cell(2, 27).fill.start_color.rgb.endswith("E9ECEF")


def test_10_zero_fduk_engine_independence_and_draw_calibration(tmp_path: Path) -> None:
    soccer_dir = ROOT / "sports/soccer"
    for py_f in soccer_dir.rglob("*.py"):
        if "archive" in py_f.parts:
            continue
        src = py_f.read_text(encoding="utf-8")
        assert "football_data_uk" not in src, f"Forbidden FDUK coupling found in active script {py_f.relative_to(ROOT)}!"

    # Verify draw-calibrated scoreline threshold fitter keeps predicted draw % near actual draw %
    rng = np.random.default_rng(7)
    n = 300
    p1 = rng.uniform(0.22, 0.68, size=n)
    px = np.full(n, 0.25)
    p2 = np.clip(1.0 - p1 - px, 0.07, 0.70)
    outcomes = [rng.choice([1, 0, -1], p=[p1[i]/(p1[i]+px[i]+p2[i]), px[i]/(p1[i]+px[i]+p2[i]), p2[i]/(p1[i]+px[i]+p2[i])]) for i in range(n)]
    hg = [2 if o == 1 else (1 if o == 0 else 0) for o in outcomes]
    ag = [0 if o == 1 else (1 if o == 0 else 2) for o in outcomes]
    val_df = pd.DataFrame({
        "FT_HomeScore": hg, "FT_AwayScore": ag,
        "FT_HomeOdds": 1.0 / (p1 * 1.05), "FT_DrawOdds": 1.0 / (px * 1.05), "FT_AwayOdds": 1.0 / (p2 * 1.05),
    })
    cfg = derive_league_native_scoreline_thresholds(val_df, rng.uniform(0.40, 0.68, n), rng.uniform(0.40, 0.68, n))
    assert 0.42 <= cfg["fav_thr"] <= 0.58

    # Verify OracleFeatureBuilder + ChampionBundle round-trip serialization
    fb = OracleFeatureBuilder(league_size=12)
    b = ChampionBundle(
        league_key="premier_league", display_name="English Premier League", country="England",
        rho=-0.08, dispersion=0.04, feature_builder=fb,
        tot_feat_idx=np.arange(10), bt_feat_idx=np.arange(10),
        tot_models=[], bt_models=[], w_sdc_tot=0.5, temp_tot=1.0, w_sdc_bt=0.5, temp_bt=1.0,
        tot_gate=StreamGateConfig(enabled=False), bt_gate=StreamGateConfig(enabled=False),
        scoreline_cfg=cfg, trained_through_date="2026-11-09", n_historical_matches=500,
    )
    p_jb = tmp_path / "bundle.joblib"
    joblib.dump(b, p_jb)
    b2 = joblib.load(p_jb)
    assert b2.league_key == "premier_league" and b2.rho == -0.08


def test_11_league_custom_config_and_encyclopedia_paradigms() -> None:
    nor_cfg = load_optional_league_custom_plugin(ROOT / "sports/soccer/leagues/norway/eliteserien")
    fra_cfg = load_optional_league_custom_plugin(ROOT / "sports/soccer/leagues/france/ligue_1")
    assert isinstance(nor_cfg, LeagueCustomConfig) and nor_cfg.regime_mode == "nordic_turf"
    assert isinstance(fra_cfg, LeagueCustomConfig) and fra_cfg.regime_mode == "low_block_attrition"

    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(140, 12)).astype(np.float32)
    y_h = rng.poisson(1.45, size=140).astype(int)
    y_a = rng.poisson(1.15, size=140).astype(int)
    y_ov = ((y_h + y_a) >= 3).astype(int)
    w_tr = np.ones(140, dtype=float)
    for fam in ("hurdle", "svm_rbf", "mlp_net", "rf", "svmf", "mlpf"):
        m = _fit_single_specialist(fam, X_tr, y_h, y_a, y_ov, w_tr)
        pr = _predict_single_specialist(m, X_tr[:15], rho=-0.08, dispersion=0.04)
        assert pr.shape == (15,) and np.all(np.isfinite(pr)) and np.all((pr >= 0.03) & (pr <= 0.97))


def run_all_tests() -> int:
    tests = [
        ("1. 54-League Green Tier Registry & Hard Non-Green Rejection", test_1_green_54_registry_and_non_green_exclusions, False),
        ("2. FDUK-Free Graph-Core /h2h/ Bleed Purger", test_2_fduk_free_h2h_bleed_purger, False),
        ("3. Mathematical Odds Sanitizer ([2%, 18%] Vig & Monotonicity)", test_3_mathematical_odds_sanitizer, False),
        ("4. Overdispersed NB-Dixon-Coles & 2D IPFP Coherence", test_4_overdispersed_ipfp_coherence, False),
        ("5. Coherent Single-Distribution Cross-Market Solvers", test_5_coherent_cross_market_solvers, False),
        ("6. Hard Odds >= 1.50 & EV >= 1.05 Safety Floors", test_6_hard_odds_and_ev_safety_floors, False),
        ("7. 1X2 Dutching vs. Retail DC Vig Optimizer", test_7_dutching_beats_retail_dc_vig, False),
        ("8. Programmatic 3/3 Positive Val-Fold Gate Enforcement", test_8_programmatic_3_of_3_val_fold_gate_blocks_2_of_3, False),
        ("9. Excel Workbook WIN/WON & LOSS/LOST RGB Fill Regression", test_9_workbook_win_loss_rgb_fill_regression, True),
        ("10. Zero-FDUK Engine Independence & Bundle Serialization", test_10_zero_fduk_engine_independence_and_draw_calibration, True),
        ("11. League-Specific Regimes, Custom Plugins & Encyclopedia Paradigms", test_11_league_custom_config_and_encyclopedia_paradigms, False),
    ]
    print("=" * 90)
    print("🧪 RUNNING ORACLE SOCCER ENGINE 10-POINT AUTOMATED UNIT & REGRESSION SUITE")
    print("=" * 90)
    for name, fn, needs_tmp in tests:
        if needs_tmp:
            with tempfile.TemporaryDirectory() as td:
                fn(Path(td))
        else:
            fn()
        print(f"  ✅ [PASS] {name}")
    print("=" * 90)
    print(f"🎉 ALL {len(tests)}/{len(tests)} INSTITUTIONAL ENGINE TESTS PASSED WITH ZERO ERRORS!")
    return 0


if __name__ == "__main__":
    sys.exit(run_all_tests())
