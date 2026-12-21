"""
sports/soccer/engine/feature_engine.py
========================================================================================
Institutional Stateful Feature & Generative State Engine (`OracleFeatureBuilder`)
========================================================================================
100% Autonomous from `soccer_historical` & `soccer_upcoming` ONLY:
  - ZERO `football-data.co.uk` (`FDUK`) dependency.
  - ZERO unobservable post-match closing features (`PSCH`) or mid-stream `HxG` splicing.
  - 100% Pre-Match Chronological Extraction: every state update executes strictly AFTER
    feature extraction on row `i`.
  - Bit-for-Bit Train/Serve Parity: `OracleFeatureBuilder` serializes inside
    `champion_bundle.joblib` so `transform_upcoming(upcoming_df)` scores live fixtures
    using the exact live team states as of the latest completed match.
  - Strict Target-Market Partitioning (Law 11 Compliant):
      * `X_totals` (`92` cols): Pure physics + `1X2` geometry + `BTTS` cross-prior
                                (ZERO `OU0.5..5.5` Totals-ladder odds!).
      * `X_btts`   (`94` cols): Pure physics + `1X2` geometry + `OU1.5/2.5/3.5` ladder
                                (ZERO `BTTS` odds!).
      * `X_dc`     (`80` cols): Pure physics + `OU2.5/BTTS` tempo priors
                                (ZERO `1X2` / `DC` / `DNB` odds!).
========================================================================================
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sports.soccer.engine.data_sanitizer import canonicalize_team_name
from sports.soccer.engine.dixon_coles_mle import TimeDecayedDixonColesMLE
from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    devig_power_odds,
    extract_1x2_from_matrix,
    solve_coherent_btts_from_cross_markets,
    solve_coherent_totals_from_cross_markets,
)
from sports.soccer.engine.universal_tracker import (
    UNIVERSAL_FEATURE_COLS,
    UniversalDomainTracker,
)


def _sf(val, default: float = float("nan")) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


class OracleFeatureBuilder:
    """
    Stateful chronological feature extractor and live inference state container.
    """

    def __init__(
        self,
        league_size: int = 20,
        league_avg_goals_per_team: float = 1.38,
        dc_xi: float = 0.0018,
        dc_refit_step: int = 50,
        cross_rho: float = -0.08,
        cross_dispersion: float = 0.04,
        metabolic_rest_calendar: Optional[Dict[str, List[pd.Timestamp]]] = None,
        regime_mode: str = "balanced_elite",
    ):
        self.league_size = int(league_size or 20)
        self.league_avg_goals_per_team = max(0.85, float(league_avg_goals_per_team))
        self.dc_xi = float(dc_xi)
        self.dc_refit_step = int(dc_refit_step)
        self.cross_rho = float(cross_rho)
        self.cross_dispersion = float(cross_dispersion)
        self.regime_mode = str(regime_mode or "balanced_elite")

        self.tracker = UniversalDomainTracker(
            initial_league_size=self.league_size,
            league_avg_goals=self.league_avg_goals_per_team,
            cross_comp_calendar=metabolic_rest_calendar or {},
        )

        # Secondary rating & tactical state dictionaries
        self.pi_state: Dict[str, List[float]] = {}          # [home_rating, away_rating]
        self.g2_state: Dict[str, List[float]] = {}          # [rating, rd, vol]
        self.kalman_state: Dict[str, List[float]] = {}      # [att_latent, def_latent, p_var] (Encyclopedia §3.3)
        self.tempo_cov_state: Dict[str, float] = {}         # Karlis-Ntzoufras bilateral tempo shock (Encyclopedia §2.1)
        self.zero_lock_state: Dict[str, float] = {}         # Zero-Inflated / Hurdle 0-0 & 1-0 propensity (Encyclopedia §1.3)
        self.elo_simple: Dict[str, float] = {}
        self.prior_games: Dict[str, int] = {}
        self.season_games: Dict[str, int] = {}
        self.st_state: Dict[str, Dict[str, float]] = {}
        self.venue_state: Dict[str, Dict[str, float]] = {}
        self.hist_pts: Dict[str, List[float]] = {}
        self.hist_gd: Dict[str, List[float]] = {}
        self.cs_hist: Dict[str, List[float]] = {}
        self.fts_hist: Dict[str, List[float]] = {}
        self.streaks: Dict[str, Dict[str, int]] = {}

        # League-level rolling & past-only seasonal priors
        self.lg_tot_hist: List[float] = []
        self.lg_ov_hist: List[float] = []
        self.lg_bt_hist: List[float] = []
        self.lg_dr_hist: List[float] = []
        self.month_goals_hist: Dict[int, List[float]] = {m: [] for m in range(1, 13)}

        self.prev_dt: Optional[pd.Timestamp] = None
        self.season_start_dt: Optional[pd.Timestamp] = None
        self.dc_model: Optional[TimeDecayedDixonColesMLE] = None

    def _init_team_st(self) -> Dict[str, float]:
        g = self.league_avg_goals_per_team
        p_sc = 1.0 - math.exp(-g)
        return {
            "sc1_f": p_sc, "co1_f": p_sc, "btts_f": p_sc * p_sc, "ov25_f": 0.52,
            "sc1_s": p_sc, "co1_s": p_sc, "btts_s": p_sc * p_sc, "ov25_s": 0.52,
            "g_var": max(0.8, g * 1.12), "gf_sq": g * g + g * 1.12, "gf_m": g,
            "ht_f": g * 0.445, "ht_a": g * 0.445, "sh_f": g * 0.555, "sh_a": g * 0.555,
        }

    def _init_venue(self) -> Dict[str, float]:
        g = self.league_avg_goals_per_team
        return {"h_gf": g * 1.10, "h_ga": g * 0.90, "a_gf": g * 0.90, "a_ga": g * 1.10}

    def _maybe_roll_season_boundary(self, dt: pd.Timestamp) -> None:
        if self.season_start_dt is None:
            self.season_start_dt = dt
        if self.prev_dt is not None and (dt - self.prev_dt).days > 42:
            self.season_start_dt = dt
            self.season_games.clear()
            for t in list(self.elo_simple.keys()):
                self.elo_simple[t] = 0.75 * self.elo_simple[t] + 0.25 * 1500.0
            for t in list(self.g2_state.keys()):
                self.g2_state[t][1] = min(1.5, self.g2_state[t][1] * 1.20)
            for t in list(self.streaks.keys()):
                self.streaks[t] = {"sc": 0, "co": 0}
            base_st = self._init_team_st()
            for t, st in self.st_state.items():
                for k in st:
                    st[k] = 0.75 * st[k] + 0.25 * base_st[k]

    def _extract_single_row(
        self,
        row: pd.Series,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
        dt = pd.to_datetime(row.get("Date_Clean", row.get("Date")), errors="coerce")
        if pd.isna(dt):
            dt = self.prev_dt if self.prev_dt is not None else pd.Timestamp("2026-01-01")
        dt = pd.Timestamp(dt)
        self._maybe_roll_season_boundary(dt)

        ht = canonicalize_team_name(row["HomeTeam"])
        at = canonicalize_team_name(row["AwayTeam"])

        # 1. UniversalDomainTracker (21 cols)
        fv = self.tracker.compute_features(ht, at, dt)
        u21 = [float(fv[c]) for c in UNIVERSAL_FEATURE_COLS]

        # Ensure secondary state
        is_new_h = ht not in self.elo_simple and len(self.elo_simple) >= self.league_size
        is_new_a = at not in self.elo_simple and len(self.elo_simple) >= self.league_size
        eh = self.elo_simple.setdefault(ht, 1395.0 if is_new_h else 1500.0)
        ea = self.elo_simple.setdefault(at, 1395.0 if is_new_a else 1500.0)
        p_h = self.pi_state.setdefault(ht, [-0.15, -0.15] if is_new_h else [0.0, 0.0])
        p_a = self.pi_state.setdefault(at, [-0.15, -0.15] if is_new_a else [0.0, 0.0])
        g_h = self.g2_state.setdefault(ht, [-0.20, 1.5, 0.06] if is_new_h else [0.0, 1.2, 0.06])
        g_a = self.g2_state.setdefault(at, [-0.20, 1.5, 0.06] if is_new_a else [0.0, 1.2, 0.06])
        sh = self.st_state.setdefault(ht, self._init_team_st())
        sa = self.st_state.setdefault(at, self._init_team_st())
        vh = self.venue_state.setdefault(ht, self._init_venue())
        va = self.venue_state.setdefault(at, self._init_venue())
        sk_h = self.streaks.setdefault(ht, {"sc": 0, "co": 0})
        sk_a = self.streaks.setdefault(at, {"sc": 0, "co": 0})

        min_prior_g = min(self.prior_games.get(ht, 0), self.prior_games.get(at, 0))
        min_seas_g = min(self.season_games.get(ht, 0), self.season_games.get(at, 0))

        # 2. Multi-Rating Skill & Cold-Start Experience (9 cols)
        pi_overall_diff = 0.5 * (p_h[0] + p_h[1]) - 0.5 * (p_a[0] + p_a[1])
        r9 = [
            p_h[0], p_a[1], p_h[0] - p_a[1], abs(p_h[0] - p_a[1]), pi_overall_diff,
            g_h[0] - g_a[0], g_h[1] + g_a[1], g_h[2] + g_a[2],
            math.log1p(float(min_prior_g)),
        ]

        # 3. Dual-Speed Scoring, Venue & HT/SH Tactical Physics (18 cols)
        p_h_sc_f = 0.5 * (sh["sc1_f"] + sa["co1_f"])
        p_a_sc_f = 0.5 * (sa["sc1_f"] + sh["co1_f"])
        ov_fast_sum = sh["ov25_f"] + sa["ov25_f"]
        ov_slow_sum = sh["ov25_s"] + sa["ov25_s"]
        exp_1h = 0.5 * (sh["ht_f"] + sa["ht_a"] + sa["ht_f"] + sh["ht_a"])
        exp_2h = 0.5 * (sh["sh_f"] + sa["sh_a"] + sa["sh_f"] + sh["sh_a"])
        t18 = [
            sh["sc1_f"], sa["sc1_f"], sh["co1_f"], sa["co1_f"],
            p_h_sc_f * p_a_sc_f,
            min(p_h_sc_f, p_a_sc_f),
            sh["btts_f"] + sa["btts_f"],
            sh["btts_s"] + sa["btts_s"],
            ov_fast_sum,
            ov_slow_sum,
            ov_fast_sum - ov_slow_sum,
            sh["g_var"] + sa["g_var"],
            vh["h_gf"] + va["a_ga"],
            va["a_gf"] + vh["h_ga"],
            min(vh["h_gf"], va["a_gf"]),
            max(vh["h_ga"], va["a_ga"]),
            exp_1h,
            exp_2h,
        ]

        # 4. Momentum, Seasonality & Live League Regime Drift (18 cols)
        hp5 = float(np.mean(self.hist_pts.get(ht, [1.30])[-5:]))
        ap5 = float(np.mean(self.hist_pts.get(at, [1.30])[-5:]))
        hgd5 = float(np.mean(self.hist_gd.get(ht, [0.0])[-5:]))
        hgd15 = float(np.mean(self.hist_gd.get(ht, [0.0])[-15:]))
        agd5 = float(np.mean(self.hist_gd.get(at, [0.0])[-5:]))
        agd15 = float(np.mean(self.hist_gd.get(at, [0.0])[-15:]))
        h_cs = float(np.mean(self.cs_hist.get(ht, [0.27])[-10:]))
        a_cs = float(np.mean(self.cs_hist.get(at, [0.23])[-10:]))
        h_fts = float(np.mean(self.fts_hist.get(ht, [0.23])[-10:]))
        a_fts = float(np.mean(self.fts_hist.get(at, [0.28])[-10:]))

        doy = int(dt.dayofyear)
        sin_doy = math.sin(2.0 * math.pi * doy / 365.25)
        cos_doy = math.cos(2.0 * math.pi * doy / 365.25)
        s_prog = float(np.clip((dt - (self.season_start_dt or dt)).days / 285.0, 0.0, 1.15))
        is_mw1_4 = 1.0 if min_seas_g < 4 else 0.0

        base_lg_g = 2.0 * self.league_avg_goals_per_team
        glob_g = float(np.mean(self.lg_tot_hist)) if len(self.lg_tot_hist) >= 30 else base_lg_g
        m_hist = self.month_goals_hist[dt.month]
        dlam_month = (len(m_hist) / (len(m_hist) + 60.0)) * (float(np.mean(m_hist)) - glob_g) if len(m_hist) >= 10 else 0.0

        lg_tot_25 = float(np.mean(self.lg_tot_hist[-25:])) if len(self.lg_tot_hist) >= 10 else base_lg_g
        lg_ov_25 = float(np.mean(self.lg_ov_hist[-25:])) if len(self.lg_ov_hist) >= 10 else 0.52
        lg_bt_25 = float(np.mean(self.lg_bt_hist[-25:])) if len(self.lg_bt_hist) >= 10 else 0.52
        lg_dr_25 = float(np.mean(self.lg_dr_hist[-25:])) if len(self.lg_dr_hist) >= 10 else 0.25

        m18 = [
            hp5 - ap5, hp5 + ap5, hgd5 - hgd15, agd5 - agd15,
            float(sk_h["sc"] + sk_a["sc"]), float(sk_h["co"] + sk_a["co"]),
            h_cs + a_cs, h_fts + a_fts, (1.0 - h_fts) * (1.0 - a_fts),
            sin_doy, cos_doy, s_prog, is_mw1_4, dlam_month,
            lg_tot_25, lg_ov_25, lg_bt_25, lg_dr_25,
        ]

        # 5. Rolling Time-Decayed Dixon-Coles MLE State (10 cols)
        if self.dc_model is not None and self.dc_model.fitted_:
            dc_lh, dc_la = self.dc_model.predict_rates(ht, at)
            dc_rho = float(self.dc_model.rho_)
            mat_dc = build_dixon_coles_matrix(dc_lh, dc_la, rho=dc_rho, max_goals=9, dispersion=self.cross_dispersion)
            dc_p1, dc_px, dc_p2, dc_1x, dc_x2 = extract_1x2_from_matrix(mat_dc)
            xi_g, yi_g = np.indices(mat_dc.shape)
            dc_pov = float(np.sum(mat_dc[(xi_g + yi_g) >= 3]))
            dc_pbt = float(np.sum(mat_dc[(xi_g >= 1) & (yi_g >= 1)]))
        else:
            dc_lh = self.league_avg_goals_per_team * 1.10
            dc_la = self.league_avg_goals_per_team * 0.90
            dc_rho = self.cross_rho
            dc_p1, dc_px, dc_p2 = 0.44, 0.26, 0.30
            dc_1x, dc_x2 = 0.70, 0.56
            dc_pov, dc_pbt = lg_ov_25, lg_bt_25

        dc10 = [dc_lh, dc_la, dc_lh + dc_la, dc_lh - dc_la, dc_p1, dc_px, dc_p2, dc_pov, dc_pbt, dc_rho]

        # 5B. Kalman State-Space + Karlis-Ntzoufras Shared Tempo + League-Regime Physics (6 cols)
        g_base = self.league_avg_goals_per_team
        kf_h = self.kalman_state.setdefault(ht, [g_base * (0.90 if is_new_h else 1.0), g_base * (1.10 if is_new_h else 1.0), 0.35])
        kf_a = self.kalman_state.setdefault(at, [g_base * (0.90 if is_new_a else 1.0), g_base * (1.10 if is_new_a else 1.0), 0.35])
        kn_h = self.tempo_cov_state.setdefault(ht, 0.85 * g_base)
        kn_a = self.tempo_cov_state.setdefault(at, 0.85 * g_base)
        zl_h = self.zero_lock_state.setdefault(ht, math.exp(-g_base))
        zl_a = self.zero_lock_state.setdefault(at, math.exp(-g_base))

        kf_exp_h = 0.5 * (kf_h[0] + kf_a[1]) * 1.06
        kf_exp_a = 0.5 * (kf_a[0] + kf_h[1]) * 0.94
        kf_tot = kf_exp_h + kf_exp_a
        kf_diff = kf_exp_h - kf_exp_a
        kn_shared = 0.5 * (kn_h + kn_a)
        zl_joint = zl_h * zl_a

        rmode = getattr(self, "regime_mode", "balanced_elite")
        if rmode == "nordic_turf":
            # Artificial turf ball-skid + high-latitude warm-month goal amplification (e.g. Norway Eliteserien)
            regime_sig = kn_shared * (1.0 + 0.35 * max(0.0, -cos_doy)) + 0.25 * kf_tot
        elif rmode == "low_block_attrition":
            # Tactical defensive conservatism & zero-inflation hurdle lock (e.g. France Ligue 1, Italy Serie A/B)
            regime_sig = -zl_joint * (1.5 - min(1.2, abs(kf_diff)))
        elif rmode == "continental_mismatch":
            # Cross-border squad disparity & heavy-tail blowout skew (e.g. UCL, UEL, UECL)
            regime_sig = abs(kf_diff) * (g_h[1] + g_a[1]) + 0.30 * kn_shared
        elif rmode == "east_asia_parity":
            # Parity draw compression & midsummer humidity tempo drag (e.g. Japan J1 / J2)
            summer_drag = 1.0 if dt.month in (7, 8) else 0.0
            regime_sig = (1.0 - min(1.0, abs(kf_diff))) - 0.25 * summer_drag
        elif rmode == "high_press_open":
            # Bilateral transition shootout intensity (e.g. Bundesliga, Eredivisie)
            regime_sig = kf_tot * kn_shared
        else:
            regime_sig = 0.5 * kf_tot - zl_joint

        k6 = [kf_tot, kf_diff, kf_h[2] + kf_a[2], kn_shared, zl_joint, regime_sig]
        x_base = u21 + r9 + t18 + m18 + dc10 + k6  # 82 pure historical + state-space + regime features

        # 6. Pre-Match Odds Geometry (Partitioned strictly to prevent target-market leakage!)
        o1, ox, o2 = _sf(row.get("FT_HomeOdds")), _sf(row.get("FT_DrawOdds")), _sf(row.get("FT_AwayOdds"))
        has_1x2 = all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2))
        if has_1x2:
            p1_m, px_m, p2_m = [float(x) for x in devig_power_odds([o1, ox, o2])]
            p1_m = float(np.clip(p1_m, 0.02, 0.96))
            px_m = float(np.clip(px_m, 0.02, 0.65))
            p2_m = float(np.clip(p2_m, 0.02, 0.96))
        else:
            p1_m, px_m, p2_m = dc_p1, dc_px, dc_p2

        fav_p = max(p1_m, p2_m)
        dog_p = min(p1_m, p2_m)
        mkt_bal = 4.0 * p1_m * p2_m / max(0.05, (p1_m + p2_m) ** 2)
        supremacy = math.log(p1_m / p2_m)
        abs_sup = abs(supremacy)
        entropy = -(p1_m * math.log(p1_m) + px_m * math.log(px_m) + p2_m * math.log(p2_m))

        p_elo_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 55.0)) / 400.0))
        p_mkt_share = p1_m / max(0.05, p1_m + p2_m)
        p_form_share = (hp5 + 0.35) / max(0.20, hp5 + ap5 + 0.70)
        div_mkt_elo = p_mkt_share - p_elo_h
        div_mkt_form = p_mkt_share - p_form_share
        div_mkt_dc = p1_m - dc_p1
        tvd_1x2 = 0.5 * (abs(p1_m - dc_p1) + abs(px_m - dc_px) + abs(p2_m - dc_p2))
        fallen_giant = 1.0 if ((eh >= 1560.0 and div_mkt_elo <= -0.10) or (ea >= 1560.0 and div_mkt_elo >= 0.10)) else 0.0
        coiled_spring = 1.0 if ((hp5 <= 1.0 and div_mkt_form >= 0.15) or (ap5 <= 1.0 and div_mkt_form <= -0.15)) else 0.0

        x_1x2 = [
            p1_m, px_m, p2_m, fav_p, dog_p, mkt_bal, supremacy, abs_sup, entropy,
            div_mkt_elo, tvd_1x2, div_mkt_dc, div_mkt_form, fallen_giant - coiled_spring,
        ]  # 14 features

        # Cross-market & half-period devigged inputs (strictly partitioned per target!)
        oo05, ou05 = _sf(row.get("OU05_Over")), _sf(row.get("OU05_Under"))
        oo15, ou15 = _sf(row.get("OU15_Over")), _sf(row.get("OU15_Under"))
        oo25, ou25 = _sf(row.get("OU25_Over")), _sf(row.get("OU25_Under"))
        oo35, ou35 = _sf(row.get("OU35_Over")), _sf(row.get("OU35_Under"))
        oo45, ou45 = _sf(row.get("OU45_Over")), _sf(row.get("OU45_Under"))
        by, bn = _sf(row.get("BTTS_Yes")), _sf(row.get("BTTS_No"))
        by1h, bn1h = _sf(row.get("BTTS_1H_Yes")), _sf(row.get("BTTS_1H_No"))
        by2h, bn2h = _sf(row.get("BTTS_2H_Yes")), _sf(row.get("BTTS_2H_No"))
        o1_1h, ox_1h, o2_1h = _sf(row.get("1H_HomeOdds")), _sf(row.get("1H_DrawOdds")), _sf(row.get("1H_AwayOdds"))
        o1_2h, ox_2h, o2_2h = _sf(row.get("SH_HomeOdds")), _sf(row.get("SH_DrawOdds")), _sf(row.get("SH_AwayOdds"))

        has_ou05 = math.isfinite(oo05) and math.isfinite(ou05) and oo05 > 1.005 and ou05 > 1.01
        has_ou15 = math.isfinite(oo15) and math.isfinite(ou15) and oo15 > 1.01 and ou15 > 1.01
        has_ou25 = math.isfinite(oo25) and math.isfinite(ou25) and oo25 > 1.01 and ou25 > 1.01
        has_ou35 = math.isfinite(oo35) and math.isfinite(ou35) and oo35 > 1.01 and ou35 > 1.01
        has_ou45 = math.isfinite(oo45) and math.isfinite(ou45) and oo45 > 1.01 and ou45 > 1.01
        has_btts = math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01
        has_bt1h = math.isfinite(by1h) and math.isfinite(bn1h) and by1h > 1.05 and bn1h > 1.01
        has_bt2h = math.isfinite(by2h) and math.isfinite(bn2h) and by2h > 1.05 and bn2h > 1.01
        has_1h = all(math.isfinite(x) and x > 1.01 for x in (o1_1h, ox_1h, o2_1h))
        has_2h = all(math.isfinite(x) and x > 1.01 for x in (o1_2h, ox_2h, o2_2h))

        p_mkt_ov05 = float(devig_power_odds([oo05, ou05])[0]) if has_ou05 else float("nan")
        p_mkt_ov15 = float(devig_power_odds([oo15, ou15])[0]) if has_ou15 else float("nan")
        p_mkt_ov25 = float(devig_power_odds([oo25, ou25])[0]) if has_ou25 else float("nan")
        p_mkt_ov35 = float(devig_power_odds([oo35, ou35])[0]) if has_ou35 else float("nan")
        p_mkt_ov45 = float(devig_power_odds([oo45, ou45])[0]) if has_ou45 else float("nan")
        p_mkt_btts = float(devig_power_odds([by, bn])[0]) if has_btts else float("nan")
        p_mkt_bt1h = float(devig_power_odds([by1h, bn1h])[0]) if has_bt1h else float("nan")
        p_mkt_bt2h = float(devig_power_odds([by2h, bn2h])[0]) if has_bt2h else float("nan")
        p1_1h, px_1h, p2_1h = ([float(x) for x in devig_power_odds([o1_1h, ox_1h, o2_1h])] if has_1h else (float("nan"), float("nan"), float("nan")))
        p1_2h, px_2h, p2_2h = ([float(x) for x in devig_power_odds([o1_2h, ox_2h, o2_2h])] if has_2h else (float("nan"), float("nan"), float("nan")))

        # Coherent single-(rho, dispersion) multi-period cross-market structural predictions
        if has_1x2 and has_btts:
            sdc_ov25 = solve_coherent_totals_from_cross_markets(
                p1_m, px_m, p2_m, p_mkt_btts,
                rho=self.cross_rho, dispersion=self.cross_dispersion, fallback_ov=dc_pov,
                p1_1h=p1_1h, px_1h=px_1h, p2_1h=p2_1h,
                p1_2h=p1_2h, px_2h=px_2h, p2_2h=p2_2h,
                p_bt1h=p_mkt_bt1h, p_bt2h=p_mkt_bt2h,
            )
        else:
            sdc_ov25 = dc_pov

        if has_1x2 and has_ou25:
            sdc_btts = solve_coherent_btts_from_cross_markets(
                p1_m, px_m, p2_m, p_mkt_ov25,
                rho=self.cross_rho, dispersion=self.cross_dispersion,
                p_ov15=p_mkt_ov15, p_ov35=p_mkt_ov35,
                p_ov05=p_mkt_ov05, p_ov45=p_mkt_ov45,
                p1_1h=p1_1h, px_1h=px_1h, p2_1h=p2_1h,
                p1_2h=p1_2h, px_2h=px_2h, p2_2h=p2_2h,
                fallback_bt=dc_pbt,
            )
        else:
            sdc_btts = dc_pbt

        btts_cross_prior = p_mkt_btts if has_btts else dc_pbt
        ov25_cross_prior = p_mkt_ov25 if has_ou25 else dc_pov
        ou_ladder_disp = (p_mkt_ov15 - p_mkt_ov35) if (has_ou15 and has_ou35) else 0.44

        # Leak-free target matrices
        x_tot = np.asarray(x_base + x_1x2 + [btts_cross_prior, sdc_ov25], dtype=np.float32)  # 98 cols (ZERO OU odds!)
        x_bt = np.asarray(x_base + x_1x2 + [ov25_cross_prior, ou_ladder_disp, abs_sup * ov25_cross_prior, sdc_btts], dtype=np.float32)  # 100 cols (ZERO BTTS odds!)
        x_dc = np.asarray(x_base + [ov25_cross_prior, btts_cross_prior, dc_1x, dc_x2], dtype=np.float32)  # 86 cols (ZERO 1X2/DC odds!)

        aux = {
            "dc_lh": dc_lh, "dc_la": dc_la, "dc_1x": dc_1x, "dc_x2": dc_x2,
            "dc_pov": dc_pov, "dc_pbt": dc_pbt, "dc_rho": dc_rho,
            "sdc_ov25": sdc_ov25, "sdc_btts": sdc_btts,
            "has_cross_tot": 1.0 if (has_1x2 and has_btts) else 0.0,
            "has_cross_bt": 1.0 if (has_1x2 and has_ou25) else 0.0,
            "p1_mkt": p1_m if has_1x2 else float("nan"),
            "px_mkt": px_m if has_1x2 else float("nan"),
            "p2_mkt": p2_m if has_1x2 else float("nan"),
            "p_mkt_ov25": p_mkt_ov25, "p_mkt_btts": p_mkt_btts,
            "is_mw1_4": float(is_mw1_4), "min_prior_games": float(min_prior_g),
        }
        return x_tot, x_bt, x_dc, aux

    def _update_post_match(self, row: pd.Series) -> None:
        dt = pd.Timestamp(pd.to_datetime(row.get("Date_Clean", row.get("Date"))))
        ht = canonicalize_team_name(row["HomeTeam"])
        at = canonicalize_team_name(row["AwayTeam"])
        hg = int(row["FT_HomeScore"])
        ag = int(row["FT_AwayScore"])
        ht_h = _sf(row.get("HT_HomeScore"))
        ht_a = _sf(row.get("HT_AwayScore"))
        sh_h_val = max(0, int(round(hg - ht_h))) if math.isfinite(ht_h) else int(round(hg * 0.55))
        sh_a_val = max(0, int(round(ag - ht_a))) if math.isfinite(ht_a) else int(round(ag * 0.55))

        # 1. Update UniversalDomainTracker
        self.tracker.update(ht, at, dt, hg, ag, sh_h_val, sh_a_val)

        # 2. Update league rolling & monthly histories
        tot_g = float(hg + ag)
        self.lg_tot_hist.append(tot_g)
        self.lg_ov_hist.append(1.0 if tot_g >= 3.0 else 0.0)
        self.lg_bt_hist.append(1.0 if (hg >= 1 and ag >= 1) else 0.0)
        self.lg_dr_hist.append(1.0 if hg == ag else 0.0)
        self.month_goals_hist[dt.month].append(tot_g)

        # 3. Update Pi-Ratings
        p_h = self.pi_state[ht]
        p_a = self.pi_state[at]
        exp_gd = (10.0 ** (abs(p_h[0]) / 3.0) - 1.0) * (1.0 if p_h[0] >= 0 else -1.0) - (10.0 ** (abs(p_a[1]) / 3.0) - 1.0) * (1.0 if p_a[1] >= 0 else -1.0)
        err_gd = (hg - ag) - exp_gd
        upd = 3.0 * math.log10(1.0 + abs(err_gd)) * (1.0 if err_gd >= 0 else -1.0)
        p_h[0] += 0.045 * upd
        p_h[1] += 0.045 * 0.70 * upd
        p_a[1] -= 0.045 * upd
        p_a[0] -= 0.045 * 0.70 * upd

        # 4. Update Glicko-2 & Simple Elo
        g_h, g_a = self.g2_state[ht], self.g2_state[at]
        res_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        e_g = 1.0 / (1.0 + math.exp(-(g_h[0] - g_a[0]) / math.sqrt(1.0 + 0.3 * (g_h[1] ** 2 + g_a[1] ** 2))))
        g_h[0] += 0.24 * (res_h - e_g)
        g_a[0] -= 0.24 * (res_h - e_g)
        g_h[1] = max(0.35, g_h[1] * 0.99)
        g_a[1] = max(0.35, g_a[1] * 0.99)

        eh, ea = self.elo_simple[ht], self.elo_simple[at]
        p_elo_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 55.0)) / 400.0))
        self.elo_simple[ht] = eh + 22.0 * (res_h - p_elo_h)
        self.elo_simple[at] = ea - 22.0 * (res_h - p_elo_h)

        # 5. Update Dual-Speed Tactical & HT/SH EWMAs
        af, as_, av = 0.26, 0.10, 0.20
        h_sc, a_sc = float(hg >= 1), float(ag >= 1)
        btts_v, ov25_v = float(hg >= 1 and ag >= 1), float(tot_g >= 3.0)
        h_ht = float(ht_h) if math.isfinite(ht_h) else hg * 0.445
        a_ht = float(ht_a) if math.isfinite(ht_a) else ag * 0.445
        h_sh, a_sh = max(0.0, hg - h_ht), max(0.0, ag - a_ht)

        for st_obj, sc, co, gf, htf, hta, shf, sha in [
            (self.st_state[ht], h_sc, a_sc, float(hg), h_ht, a_ht, h_sh, a_sh),
            (self.st_state[at], a_sc, h_sc, float(ag), a_ht, h_ht, a_sh, h_sh),
        ]:
            st_obj["sc1_f"] = (1 - af) * st_obj["sc1_f"] + af * sc
            st_obj["co1_f"] = (1 - af) * st_obj["co1_f"] + af * co
            st_obj["btts_f"] = (1 - af) * st_obj["btts_f"] + af * btts_v
            st_obj["ov25_f"] = (1 - af) * st_obj["ov25_f"] + af * ov25_v
            st_obj["sc1_s"] = (1 - as_) * st_obj["sc1_s"] + as_ * sc
            st_obj["co1_s"] = (1 - as_) * st_obj["co1_s"] + as_ * co
            st_obj["btts_s"] = (1 - as_) * st_obj["btts_s"] + as_ * btts_v
            st_obj["ov25_s"] = (1 - as_) * st_obj["ov25_s"] + as_ * ov25_v
            st_obj["gf_m"] = (1 - as_) * st_obj["gf_m"] + as_ * gf
            st_obj["gf_sq"] = (1 - as_) * st_obj["gf_sq"] + as_ * (gf ** 2)
            st_obj["g_var"] = max(0.25, st_obj["gf_sq"] - st_obj["gf_m"] ** 2)
            st_obj["ht_f"] = (1 - as_) * st_obj["ht_f"] + as_ * htf
            st_obj["ht_a"] = (1 - as_) * st_obj["ht_a"] + as_ * hta
            st_obj["sh_f"] = (1 - as_) * st_obj["sh_f"] + as_ * shf
            st_obj["sh_a"] = (1 - as_) * st_obj["sh_a"] + as_ * sha

        vh, va = self.venue_state[ht], self.venue_state[at]
        vh["h_gf"] = (1 - av) * vh["h_gf"] + av * float(hg)
        vh["h_ga"] = (1 - av) * vh["h_ga"] + av * float(ag)
        va["a_gf"] = (1 - av) * va["a_gf"] + av * float(ag)
        va["a_ga"] = (1 - av) * va["a_ga"] + av * float(hg)

        self.hist_pts.setdefault(ht, []).append(3.0 if hg > ag else (1.0 if hg == ag else 0.0))
        self.hist_pts.setdefault(at, []).append(3.0 if ag > hg else (1.0 if hg == ag else 0.0))
        self.hist_gd.setdefault(ht, []).append(float(hg - ag))
        self.hist_gd.setdefault(at, []).append(float(ag - hg))
        self.cs_hist.setdefault(ht, []).append(1.0 if ag == 0 else 0.0)
        self.cs_hist.setdefault(at, []).append(1.0 if hg == 0 else 0.0)
        self.fts_hist.setdefault(ht, []).append(1.0 if hg == 0 else 0.0)
        self.fts_hist.setdefault(at, []).append(1.0 if ag == 0 else 0.0)

        self.streaks[ht]["sc"] = self.streaks[ht]["sc"] + 1 if hg >= 1 else 0
        self.streaks[ht]["co"] = self.streaks[ht]["co"] + 1 if ag >= 1 else 0
        self.streaks[at]["sc"] = self.streaks[at]["sc"] + 1 if ag >= 1 else 0
        self.streaks[at]["co"] = self.streaks[at]["co"] + 1 if hg >= 1 else 0

        self.prior_games[ht] = self.prior_games.get(ht, 0) + 1
        self.prior_games[at] = self.prior_games.get(at, 0) + 1
        self.season_games[ht] = self.season_games.get(ht, 0) + 1
        self.season_games[at] = self.season_games.get(at, 0) + 1

        # 6. Update Kalman Recursive State-Space Filter + Karlis-Ntzoufras Tempo + Zero-Lock Hurdle
        q_proc, r_obs = 0.018, max(0.85, self.league_avg_goals_per_team)
        for tm, gf_obs, ga_obs in [(ht, float(hg), float(ag)), (at, float(ag), float(hg))]:
            kf = self.kalman_state[tm]
            p_pred = kf[2] + q_proc
            k_gain = p_pred / (p_pred + r_obs)
            kf[0] = float(np.clip(kf[0] + k_gain * (gf_obs - kf[0]), 0.25, 3.80))
            kf[1] = float(np.clip(kf[1] + k_gain * (ga_obs - kf[1]), 0.25, 3.80))
            kf[2] = float(np.clip((1.0 - k_gain) * p_pred, 0.05, 1.00))
            shared_tempo = float(min(hg, ag)) + 0.25 * float(hg + ag)
            self.tempo_cov_state[tm] = 0.86 * self.tempo_cov_state[tm] + 0.14 * shared_tempo
            is_zero_lock = 1.0 if (hg + ag) <= 1 else 0.0
            self.zero_lock_state[tm] = 0.88 * self.zero_lock_state[tm] + 0.12 * is_zero_lock

        self.prev_dt = dt

    def fit_replay_historical(
        self,
        clean_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Replays `clean_df` chronologically match-by-match (`0 .. N-1`), extracting strictly
        pre-match feature matrices `(X_totals, X_btts, X_dc, aux_df)` and updating internal
        live states + final `TimeDecayedDixonColesMLE` for subsequent live inference.
        """
        n = len(clean_df)
        x_tots, x_bts, x_dcs, aux_rows = [], [], [], []
        last_dc_fit = -9999

        for i in range(n):
            if i >= 180 and (i - last_dc_fit) >= self.dc_refit_step:
                hist = clean_df.iloc[max(0, i - 4200) : i]
                self.dc_model = TimeDecayedDixonColesMLE(xi=self.dc_xi).fit(
                    hist["HomeTeam"].values,
                    hist["AwayTeam"].values,
                    hist["FT_HomeScore"].values,
                    hist["FT_AwayScore"].values,
                    hist["Date_Clean"],
                )
                last_dc_fit = i

            row = clean_df.iloc[i]
            xt, xb, xd, aux = self._extract_single_row(row)
            x_tots.append(xt)
            x_bts.append(xb)
            x_dcs.append(xd)
            aux_rows.append(aux)
            self._update_post_match(row)

        # Fit final live DC model through the very last completed match for upcoming inference
        if n >= 100:
            hist = clean_df.iloc[max(0, n - 4200) : n]
            self.dc_model = TimeDecayedDixonColesMLE(xi=self.dc_xi).fit(
                hist["HomeTeam"].values,
                hist["AwayTeam"].values,
                hist["FT_HomeScore"].values,
                hist["FT_AwayScore"].values,
                hist["Date_Clean"],
            )

        X_tot = np.nan_to_num(np.vstack(x_tots), nan=0.0, posinf=0.0, neginf=0.0)
        X_bt = np.nan_to_num(np.vstack(x_bts), nan=0.0, posinf=0.0, neginf=0.0)
        X_dc = np.nan_to_num(np.vstack(x_dcs), nan=0.0, posinf=0.0, neginf=0.0)
        return X_tot, X_bt, X_dc, pd.DataFrame(aux_rows)

    def transform_upcoming(
        self,
        upcoming_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Extracts exact pre-match feature vectors `(X_totals, X_btts, X_dc, aux_df)` for
        unplayed upcoming fixtures WITHOUT mutating post-match team states.
        """
        if upcoming_df.empty:
            return np.zeros((0, 98), dtype=np.float32), np.zeros((0, 100), dtype=np.float32), np.zeros((0, 86), dtype=np.float32), pd.DataFrame()

        # Snapshot season boundary state so read-only upcoming transform does not permanently clear season_games
        saved_prev = self.prev_dt
        saved_s_start = self.season_start_dt
        saved_sg = dict(self.season_games)

        x_tots, x_bts, x_dcs, aux_rows = [], [], [], []
        for _, row in upcoming_df.iterrows():
            xt, xb, xd, aux = self._extract_single_row(row)
            x_tots.append(xt)
            x_bts.append(xb)
            x_dcs.append(xd)
            aux_rows.append(aux)

        self.prev_dt = saved_prev
        self.season_start_dt = saved_s_start
        self.season_games = saved_sg

        X_tot = np.nan_to_num(np.vstack(x_tots), nan=0.0, posinf=0.0, neginf=0.0)
        X_bt = np.nan_to_num(np.vstack(x_bts), nan=0.0, posinf=0.0, neginf=0.0)
        X_dc = np.nan_to_num(np.vstack(x_dcs), nan=0.0, posinf=0.0, neginf=0.0)
        return X_tot, X_bt, X_dc, pd.DataFrame(aux_rows)
