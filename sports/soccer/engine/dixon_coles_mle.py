"""
sports/soccer/engine/dixon_coles_mle.py
========================================================================================
True Time-Decayed Dixon-Coles (1997) Maximum Likelihood Generative Soccer Engine
========================================================================================
Estimates team attack (alpha_i), team defense (beta_j), home advantage (gamma),
base log-scoring intercept (mu), and bivariate low-score correlation (rho) jointly via
L2-regularized, time-decayed maximum likelihood (`scipy.optimize.minimize`, L-BFGS-B).

Key Institutional Properties:
- True opponent-adjusted parameter estimation (solving the coupled system simultaneously).
- Exponential time-decay weighting anchored strictly to `train_dates.max()` (zero lookahead).
- Unseen / promoted clubs shrink cleanly to a calibrated relegation-tier prior instead
  of league average (`1500` Elo trap).
- Produces a single, internally coherent 2D scoreline probability matrix from which
  1X2, Double Chance, Over/Under 2.5, BTTS, and Exact Scoreline probabilities are derived
  without arbitrary cosmetic hacks.
========================================================================================
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from sports.soccer.engine.scoreline_harmonizer import (
    build_dixon_coles_matrix,
    extract_1x2_from_matrix,
)


class TimeDecayedDixonColesMLE:
    def __init__(
        self,
        xi: float = 0.0018,
        l2_reg: float = 1.5,
        promoted_att_prior: float = -0.22,
        promoted_def_prior: float = 0.22,
        max_goals: int = 9,
    ):
        """
        Args:
            xi: Exponential daily time-decay rate (0.0018 => ~385-day half-life).
            l2_reg: Ridge regularization strength on team attack/defense log-parameters.
            promoted_att_prior: Log-attack prior for unseen/newly promoted clubs (< 0 = weaker attack).
            promoted_def_prior: Log-defense prior for unseen/newly promoted clubs (> 0 = concedes more).
            max_goals: Truncation ceiling per team for scoreline grid.
        """
        self.xi = xi
        self.l2_reg = l2_reg
        self.promoted_att_prior = promoted_att_prior
        self.promoted_def_prior = promoted_def_prior
        self.max_goals = max_goals

        self.teams_: list[str] = []
        self.team_to_idx_: dict[str, int] = {}
        self.att_: np.ndarray = np.array([])
        self.def_: np.ndarray = np.array([])
        self.mu_: float = 0.15
        self.home_adv_: float = 0.25
        self.rho_: float = -0.10
        self.fitted_: bool = False

    def fit(
        self,
        home_teams: np.ndarray | list[str],
        away_teams: np.ndarray | list[str],
        hg: np.ndarray,
        ag: np.ndarray,
        dates: pd.Series | np.ndarray,
        ref_date: pd.Timestamp | None = None,
    ) -> "TimeDecayedDixonColesMLE":
        ht = np.asarray([str(x).strip() for x in home_teams])
        at = np.asarray([str(x).strip() for x in away_teams])
        y_h = np.asarray(hg, dtype=float)
        y_a = np.asarray(ag, dtype=float)
        dt = pd.to_datetime(dates)
        if ref_date is None:
            ref_date = dt.max()

        days_ago = np.maximum(0.0, (ref_date - dt).dt.days.values.astype(float))
        weights = np.exp(-self.xi * days_ago)
        # Normalize weights so regularization scale is invariant to dataset length
        weights = weights / np.mean(weights)

        teams = sorted(set(ht) | set(at))
        n_t = len(teams)
        t2i = {t: i for i, t in enumerate(teams)}
        h_idx = np.array([t2i[t] for t in ht], dtype=np.int32)
        a_idx = np.array([t2i[t] for t in at], dtype=np.int32)

        # Precompute low-score masks for fast vectorized tau evaluation
        m00 = (y_h == 0) & (y_a == 0)
        m01 = (y_h == 0) & (y_a == 1)
        m10 = (y_h == 1) & (y_a == 0)
        m11 = (y_h == 1) & (y_a == 1)

        # Parameter vector: [att (n_t), def (n_t), mu, home_adv, rho]
        x0 = np.zeros(2 * n_t + 3, dtype=float)
        x0[2 * n_t] = math.log(max(0.3, float(np.average(y_a, weights=weights))))
        x0[2 * n_t + 1] = math.log(max(0.5, float(np.average(y_h, weights=weights)) / max(0.3, float(np.average(y_a, weights=weights)))))
        x0[2 * n_t + 2] = -0.08

        bounds = [(-2.0, 2.0)] * (2 * n_t) + [(-1.5, 1.5), (-0.5, 1.2), (-0.25, 0.25)]
        reg = self.l2_reg
        inv_n = 1.0 / len(y_h)

        def neg_log_lik_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            att = params[:n_t]
            defn = params[n_t:2 * n_t]
            mu = params[2 * n_t]
            gamma = params[2 * n_t + 1]
            rho = params[2 * n_t + 2]

            eta_h = np.clip(mu + gamma + att[h_idx] + defn[a_idx], -3.0, 2.5)
            eta_a = np.clip(mu + att[a_idx] + defn[h_idx], -3.0, 2.5)
            lh = np.exp(eta_h)
            la = np.exp(eta_a)

            # Poisson negative log-likelihood (dropping constant log(y!))
            nll_pois = weights * (lh - y_h * eta_h + la - y_a * eta_a)

            # Dixon-Coles tau adjustment
            tau = np.ones_like(lh)
            tau[m00] = 1.0 - lh[m00] * la[m00] * rho
            tau[m01] = 1.0 + lh[m01] * rho
            tau[m10] = 1.0 + la[m10] * rho
            tau[m11] = 1.0 - rho

            if np.any(tau <= 1e-6):
                return 1e12, np.zeros_like(params)

            loss = float(np.sum(nll_pois - weights * np.log(tau))) * inv_n
            # L2 ridge on team params + sum-to-zero soft identifiability penalty
            loss += 0.5 * reg * inv_n * (float(np.sum(att ** 2)) + float(np.sum(defn ** 2)))
            loss += 5.0 * inv_n * (float(np.mean(att)) ** 2 + float(np.mean(defn)) ** 2)

            # Analytical gradients
            # d(loss)/d(eta_h) and d(loss)/d(eta_a)
            d_eta_h = weights * (lh - y_h)
            d_eta_a = weights * (la - y_a)

            # Tau derivatives w.r.t. eta_h, eta_a, rho
            d_eta_h[m00] -= weights[m00] * (-lh[m00] * la[m00] * rho) / tau[m00]
            d_eta_a[m00] -= weights[m00] * (-lh[m00] * la[m00] * rho) / tau[m00]
            d_eta_h[m01] -= weights[m01] * (lh[m01] * rho) / tau[m01]
            d_eta_a[m10] -= weights[m10] * (la[m10] * rho) / tau[m10]

            d_rho = (
                -np.sum(weights[m00] * (-lh[m00] * la[m00]) / tau[m00])
                - np.sum(weights[m01] * (lh[m01]) / tau[m01])
                - np.sum(weights[m10] * (la[m10]) / tau[m10])
                - np.sum(weights[m11] * (-1.0) / tau[m11])
            )

            g_att = np.zeros(n_t, dtype=float)
            g_def = np.zeros(n_t, dtype=float)
            np.add.at(g_att, h_idx, d_eta_h)
            np.add.at(g_att, a_idx, d_eta_a)
            np.add.at(g_def, a_idx, d_eta_h)
            np.add.at(g_def, h_idx, d_eta_a)

            g_att = (g_att + reg * att + (10.0 / n_t) * np.mean(att)) * inv_n
            g_def = (g_def + reg * defn + (10.0 / n_t) * np.mean(defn)) * inv_n
            g_mu = float(np.sum(d_eta_h + d_eta_a)) * inv_n
            g_gamma = float(np.sum(d_eta_h)) * inv_n
            g_rho = float(d_rho) * inv_n

            grad = np.concatenate([g_att, g_def, [g_mu, g_gamma, g_rho]])
            return loss, grad

        res = minimize(
            neg_log_lik_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 250, "ftol": 1e-8},
        )

        p = res.x
        self.teams_ = teams
        self.team_to_idx_ = t2i
        # Center team ratings cleanly around 0 while absorbing offset into mu
        raw_att = p[:n_t]
        raw_def = p[n_t:2 * n_t]
        att_mean = float(np.mean(raw_att))
        def_mean = float(np.mean(raw_def))
        self.att_ = raw_att - att_mean
        self.def_ = raw_def - def_mean
        self.mu_ = float(p[2 * n_t] + att_mean + def_mean)
        self.home_adv_ = float(p[2 * n_t + 1])
        self.rho_ = float(p[2 * n_t + 2])
        self.fitted_ = True
        return self

    def predict_rates(self, home: str, away: str) -> tuple[float, float]:
        h_key, a_key = str(home).strip(), str(away).strip()
        h_att = self.att_[self.team_to_idx_[h_key]] if h_key in self.team_to_idx_ else self.promoted_att_prior
        h_def = self.def_[self.team_to_idx_[h_key]] if h_key in self.team_to_idx_ else self.promoted_def_prior
        a_att = self.att_[self.team_to_idx_[a_key]] if a_key in self.team_to_idx_ else self.promoted_att_prior
        a_def = self.def_[self.team_to_idx_[a_key]] if a_key in self.team_to_idx_ else self.promoted_def_prior

        lh = float(np.clip(math.exp(self.mu_ + self.home_adv_ + h_att + a_def), 0.15, 5.0))
        la = float(np.clip(math.exp(self.mu_ + a_att + h_def), 0.15, 4.5))
        return lh, la

    def predict_match(self, home: str, away: str) -> dict:
        lh, la = self.predict_rates(home, away)
        mat = build_dixon_coles_matrix(lh, la, rho=self.rho_, max_goals=self.max_goals)
        p_h, p_d, p_a, p_1x, p_x2 = extract_1x2_from_matrix(mat)
        x_idx, y_idx = np.indices(mat.shape)
        p_over25 = float(mat[(x_idx + y_idx) > 2.5].sum())
        p_btts = float(mat[(x_idx >= 1) & (y_idx >= 1)].sum())
        best_idx = np.unravel_index(np.argmax(mat), mat.shape)
        return {
            "lambda_h": lh,
            "lambda_a": la,
            "p_home": p_h,
            "p_draw": p_d,
            "p_away": p_a,
            "p_1x": p_1x,
            "p_x2": p_x2,
            "p_over25": p_over25,
            "p_under25": 1.0 - p_over25,
            "p_btts_yes": p_btts,
            "p_btts_no": 1.0 - p_btts,
            "top_score": f"{best_idx[0]}-{best_idx[1]}",
            "top_score_prob": float(mat[best_idx]),
            "rho": self.rho_,
        }

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = [self.predict_match(r["HomeTeam"], r["AwayTeam"]) for _, r in df.iterrows()]
        return pd.DataFrame(rows)
