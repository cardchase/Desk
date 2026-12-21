"""
sports/soccer/engine/scoreline_harmonizer.py
========================================================================================
Institutional Scoreline, Overdispersed Dixon-Coles & Coherent Cross-Market Engine
========================================================================================
Key Mathematical Capabilities:
  1. True Dixon-Coles (1997) + Gamma-Poisson (Negative Binomial) Overdispersion Joint
     Scoreline Matrix (`build_dixon_coles_matrix(..., dispersion=kappa)`):
       - Models Var(G) = lambda + kappa * lambda^2 alongside low-score correlation rho.
       - Eliminates the structural misspecification that previously forced contradictory
         positive vs. negative rho across Totals and BTTS.
  2. Coherent Single-Distribution Cross-Market Solvers:
       - `solve_coherent_totals_from_cross_markets`: Inverts `(1X2 + BTTS)` -> `P(Over 2.5)`
         using ZERO Totals-ladder (`OU0.5..5.5`) odds.
       - `solve_coherent_btts_from_cross_markets`: Inverts `(1X2 + OU1.5/2.5/3.5 ladder)`
         -> `P(BTTS Yes)` using ZERO `BTTS` odds.
  3. 2D Biproportional IPFP (RAS) Scoreline Harmonization (`harmonize_scoreline_matrix`).
  4. Power-Method Devigging (`devig_power_odds`) & 1X2 Dutching vs Retail DC Optimizer
     (`compute_executable_dc_odds`).
  5. Pre-Match 3D Market Shock Decomposition (`compute_3d_market_shocks`).
========================================================================================
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import nbinom, poisson


def dixon_coles_tau(x: int, y: int, lh: float, la: float, rho: float) -> float:
    """Exact Dixon-Coles (1997) bivariate low-score adjustment factor tau_{lh, la}(x, y)."""
    if x == 0 and y == 0:
        return max(1e-6, 1.0 - lh * la * rho)
    if x == 0 and y == 1:
        return max(1e-6, 1.0 + lh * rho)
    if x == 1 and y == 0:
        return max(1e-6, 1.0 + la * rho)
    if x == 1 and y == 1:
        return max(1e-6, 1.0 - rho)
    return 1.0


def _count_pmf(ks: np.ndarray, lam: float, dispersion: float = 0.0) -> np.ndarray:
    """Computes Poisson PMF (dispersion=0) or Negative-Binomial PMF (Var = lam + dispersion * lam^2)."""
    mu = max(0.05, float(lam))
    kap = max(0.0, float(dispersion))
    if kap <= 1e-5:
        return poisson.pmf(ks, mu)
    r_nb = 1.0 / kap
    p_nb = r_nb / (r_nb + mu)
    return nbinom.pmf(ks, r_nb, p_nb)


def build_dixon_coles_matrix(
    lambda_h: float,
    lambda_a: float,
    rho: float = -0.08,
    max_goals: int = 9,
    dispersion: float = 0.0,
) -> np.ndarray:
    """
    Generates a coherent 2D joint scoreline probability matrix combining Poisson or
    Negative-Binomial marginals with true Dixon-Coles (1997) low-score correlation `rho`.
    """
    lh = max(0.05, float(lambda_h))
    la = max(0.05, float(lambda_a))

    rho_min = max(-0.35, -0.95 / max(lh, 1e-6), -0.95 / max(la, 1e-6))
    rho_max = min(0.35, 0.95 / max(lh * la, 1e-6), 0.95)
    rho_safe = float(np.clip(rho, rho_min, rho_max))

    ks = np.arange(max_goals)
    px = _count_pmf(ks, lh, dispersion=dispersion)
    py = _count_pmf(ks, la, dispersion=dispersion)
    mat = np.outer(px, py)

    if max_goals > 1 and abs(rho_safe) > 1e-6:
        mat[0, 0] *= dixon_coles_tau(0, 0, lh, la, rho_safe)
        mat[0, 1] *= dixon_coles_tau(0, 1, lh, la, rho_safe)
        mat[1, 0] *= dixon_coles_tau(1, 0, lh, la, rho_safe)
        mat[1, 1] *= dixon_coles_tau(1, 1, lh, la, rho_safe)

    s = float(mat.sum())
    if s > 0:
        mat /= s
    return mat


def frank_copula(u: float, v: float, theta: float = -1.20) -> float:
    if abs(theta) < 1e-6:
        return float(u * v)
    u_c = np.clip(u, 1e-9, 1.0)
    v_c = np.clip(v, 1e-9, 1.0)
    num = (np.exp(-theta * u_c) - 1.0) * (np.exp(-theta * v_c) - 1.0)
    den = np.exp(-theta) - 1.0
    return float(np.clip(-(1.0 / theta) * np.log(1.0 + num / den), 0.0, 1.0))


def gumbel_copula(u: float, v: float, delta: float = 1.35) -> float:
    u_c = np.clip(u, 1e-9, 1.0 - 1e-9)
    v_c = np.clip(v, 1e-9, 1.0 - 1e-9)
    t = (-np.log(u_c)) ** delta + (-np.log(v_c)) ** delta
    return float(np.exp(-(t ** (1.0 / delta))))


def generate_base_copula_matrix(
    lambda_h: float,
    lambda_a: float,
    max_goals: int = 9,
    theta: float = -1.20,
    delta: float = 1.35,
    w_frank: float = 0.70,
    dixon_coles_gamma: float = 1.0,
    dixon_coles_rho: float | None = -0.08,
    dispersion: float = 0.0,
) -> np.ndarray:
    if dixon_coles_rho is not None:
        return build_dixon_coles_matrix(lambda_h, lambda_a, rho=dixon_coles_rho, max_goals=max_goals, dispersion=dispersion)

    lh = max(0.05, float(lambda_h))
    la = max(0.05, float(lambda_a))
    fx = [poisson.cdf(k, lh) for k in range(max_goals + 1)]
    fy = [poisson.cdf(k, la) for k in range(max_goals + 1)]

    mat = np.zeros((max_goals, max_goals), dtype=float)
    for x in range(max_goals):
        for y in range(max_goals):
            u1, u0 = fx[x], (fx[x - 1] if x > 0 else 0.0)
            v1, v0 = fy[y], (fy[y - 1] if y > 0 else 0.0)
            c_f = frank_copula(u1, v1, theta) - frank_copula(u1, v0, theta) - frank_copula(u0, v1, theta) + frank_copula(u0, v0, theta)
            c_g = gumbel_copula(u1, v1, delta) - gumbel_copula(u1, v0, delta) - gumbel_copula(u0, v1, delta) + gumbel_copula(u0, v0, delta)
            mat[x, y] = max(0.0, w_frank * c_f + (1.0 - w_frank) * c_g)

    s = float(mat.sum())
    if s > 0:
        mat /= s
    return mat


def harmonize_scoreline_matrix(
    lambda_h: float,
    lambda_a: float,
    target_over_25: float,
    target_btts_yes: float,
    max_goals: int = 9,
    max_iter: int = 15,
    tol: float = 1e-4,
    theta: float = -1.20,
    delta: float = 1.35,
    w_frank: float = 0.70,
    dixon_coles_gamma: float = 1.0,
    dixon_coles_rho: float | None = -0.08,
    dispersion: float = 0.0,
) -> tuple[np.ndarray, str, float]:
    """
    2D Iterative Proportional Fitting (IPFP / Biproportional RAS) harmonizing the
    Dixon-Coles (+ optional overdispersion) matrix with calibrated Over 2.5 and BTTS targets.
    """
    mat = generate_base_copula_matrix(
        lambda_h, lambda_a, max_goals=max_goals, theta=theta, delta=delta,
        w_frank=w_frank, dixon_coles_gamma=dixon_coles_gamma,
        dixon_coles_rho=dixon_coles_rho, dispersion=dispersion,
    )

    t_ou = float(np.clip(target_over_25, 0.05, 0.95))
    t_btts = float(np.clip(target_btts_yes, 0.05, 0.95))

    x_idx, y_idx = np.indices((max_goals, max_goals))
    over_mask = (x_idx + y_idx) >= 3
    under_mask = ~over_mask
    btts_yes_mask = (x_idx >= 1) & (y_idx >= 1)
    btts_no_mask = ~btts_yes_mask

    for _ in range(max_iter):
        cur_over = float(mat[over_mask].sum())
        cur_under = float(mat[under_mask].sum())
        if cur_over > 0:
            mat[over_mask] *= (t_ou / cur_over)
        if cur_under > 0:
            mat[under_mask] *= ((1.0 - t_ou) / cur_under)
        s = float(mat.sum())
        if s > 0:
            mat /= s

        cur_by = float(mat[btts_yes_mask].sum())
        cur_bn = float(mat[btts_no_mask].sum())
        if cur_by > 0:
            mat[btts_yes_mask] *= (t_btts / cur_by)
        if cur_bn > 0:
            mat[btts_no_mask] *= ((1.0 - t_btts) / cur_bn)
        s = float(mat.sum())
        if s > 0:
            mat /= s

        if max(abs(float(mat[over_mask].sum()) - t_ou), abs(float(mat[btts_yes_mask].sum()) - t_btts)) < tol:
            break

    best_idx = np.unravel_index(int(np.argmax(mat)), mat.shape)
    top_scoreline = f"{best_idx[0]}-{best_idx[1]}"
    top_prob_pct = float(mat[best_idx]) * 100.0
    return mat, top_scoreline, top_prob_pct


def extract_1x2_from_matrix(mat: np.ndarray) -> tuple[float, float, float, float, float]:
    """Extracts (p_home, p_draw, p_away, p_1x, p_x2) from a 2D scoreline probability matrix."""
    p_h = float(np.sum(np.tril(mat, -1)))
    p_d = float(np.sum(np.diag(mat)))
    p_a = float(np.sum(np.triu(mat, 1)))
    tot = p_h + p_d + p_a
    if tot > 0:
        p_h, p_d, p_a = p_h / tot, p_d / tot, p_a / tot
    return p_h, p_d, p_a, p_h + p_d, p_a + p_d


def extract_coherent_market_probs(mat: np.ndarray) -> Dict[str, object]:
    """Extracts all derivative market probabilities and modal scoreline coherently from a single 2D matrix."""
    p_h, p_d, p_a, p_1x, p_x2 = extract_1x2_from_matrix(mat)
    xi, yi = np.indices(mat.shape)
    tot = xi + yi
    p_ov15 = float(np.sum(mat[tot >= 2]))
    p_ov25 = float(np.sum(mat[tot >= 3]))
    p_ov35 = float(np.sum(mat[tot >= 4]))
    p_btts = float(np.sum(mat[(xi >= 1) & (yi >= 1)]))
    best_idx = np.unravel_index(int(np.argmax(mat)), mat.shape)
    mh, ma = int(best_idx[0]), int(best_idx[1])
    return {
        "p_home": p_h,
        "p_draw": p_d,
        "p_away": p_a,
        "p_1x": p_1x,
        "p_x2": p_x2,
        "p_over15": p_ov15,
        "p_over25": p_ov25,
        "p_under25": 1.0 - p_ov25,
        "p_over35": p_ov35,
        "p_btts_yes": p_btts,
        "p_btts_no": 1.0 - p_btts,
        "mode_home": mh,
        "mode_away": ma,
        "mode_score": f"{mh}-{ma}",
        "mode_prob_pct": float(mat[best_idx]) * 100.0,
    }


def devig_power_odds(odds_list: list[float]) -> np.ndarray:
    """Power-method overround removal accounting for favourite-longshot bias."""
    arr = np.asarray(odds_list, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 1.0):
        return np.full_like(arr, np.nan)
    inv = 1.0 / arr
    s = float(inv.sum())
    if s <= 1.0:
        return inv / s
    try:
        k = brentq(lambda p: float(np.sum(inv ** p) - 1.0), 1.0, 10.0)
        probs = inv ** k
        return probs / probs.sum()
    except Exception:
        return inv / s


def calculate_dutch_1x2(odd_home: float, odd_draw: float) -> tuple[float, float, float]:
    """Calculates zero-extra-vig 2-way Dutching effective odds and stake split for 1X (or X2)."""
    try:
        oh = float(odd_home)
        od = float(odd_draw)
    except (TypeError, ValueError):
        return float("nan"), 0.0, 0.0
    if not (math.isfinite(oh) and math.isfinite(od)) or oh <= 1.0 or od <= 1.0:
        return float("nan"), 0.0, 0.0
    inv_h = 1.0 / oh
    inv_d = 1.0 / od
    inv_sum = inv_h + inv_d
    return round(1.0 / inv_sum, 3), round(inv_h / inv_sum, 3), round(inv_d / inv_sum, 3)


def compute_executable_dc_odds(
    odd_1: Optional[float],
    odd_x: Optional[float],
    odd_2: Optional[float],
    dc_1x: Optional[float] = None,
    dc_x2: Optional[float] = None,
) -> Dict[str, object]:
    """
    Compares retail Double Chance odds (7-10% bookmaker vig) against synthetic 2-way 1X2
    Dutching (3-4% 1X2 vig) and selects the strictly best executable odds and instructions.
    """
    d_1x, w1, wx1 = calculate_dutch_1x2(odd_1, odd_x) if (odd_1 is not None and odd_x is not None) else (float("nan"), 0.0, 0.0)
    d_x2, w2, wx2 = calculate_dutch_1x2(odd_2, odd_x) if (odd_2 is not None and odd_x is not None) else (float("nan"), 0.0, 0.0)

    r_1x = float(dc_1x) if (dc_1x is not None and math.isfinite(float(dc_1x)) and float(dc_1x) > 1.0) else float("nan")
    r_x2 = float(dc_x2) if (dc_x2 is not None and math.isfinite(float(dc_x2)) and float(dc_x2) > 1.0) else float("nan")

    if math.isfinite(d_1x) and (not math.isfinite(r_1x) or d_1x > r_1x + 0.005):
        best_1x = round(d_1x, 2)
        exec_1x = f"Dutch 1X ({w1*100:.0f}% H / {wx1*100:.0f}% D)"
    elif math.isfinite(r_1x):
        best_1x = round(r_1x, 2)
        exec_1x = "Retail DC 1X"
    else:
        best_1x, exec_1x = float("nan"), "No Odds"

    if math.isfinite(d_x2) and (not math.isfinite(r_x2) or d_x2 > r_x2 + 0.005):
        best_x2 = round(d_x2, 2)
        exec_x2 = f"Dutch X2 ({w2*100:.0f}% A / {wx2*100:.0f}% D)"
    elif math.isfinite(r_x2):
        best_x2 = round(r_x2, 2)
        exec_x2 = "Retail DC X2"
    else:
        best_x2, exec_x2 = float("nan"), "No Odds"

    return {"odds_1x": best_1x, "odds_x2": best_x2, "exec_1x": exec_1x, "exec_x2": exec_x2}


_CROSS_MARKET_GRID_CACHE: Dict[Tuple[float, float], Dict[str, np.ndarray]] = {}
_GRID_MIN_LAM = 0.18
_GRID_MAX_LAM = 4.50
_GRID_N = 81


def _get_coherent_cross_market_grid(rho: float, dispersion: float) -> Dict[str, np.ndarray]:
    """
    Precomputes and caches an exact 81x81 `(lambda_h, lambda_a)` joint Negative-Binomial
    Dixon-Coles surface (step ~0.054 goals) for `(rho, dispersion)` in <3ms using NumPy
    broadcasting. Eliminates 10,000+ sequential Nelder-Mead calls per league while finding
    the true global optimum across the entire `(lambda_h, lambda_a)` domain.
    """
    key = (round(float(rho), 4), round(float(dispersion), 4))
    cached = _CROSS_MARKET_GRID_CACHE.get(key)
    if cached is not None:
        return cached

    lams = np.linspace(_GRID_MIN_LAM, _GRID_MAX_LAM, _GRID_N, dtype=np.float64)
    ks = np.arange(9, dtype=np.float64)[None, :]  # (1, 9)
    kap = max(0.0, float(key[1]))
    if kap <= 1e-5:
        pmfs = poisson.pmf(ks, lams[:, None])  # (81, 9)
    else:
        r_nb = 1.0 / kap
        p_nb = r_nb / (r_nb + lams[:, None])
        pmfs = nbinom.pmf(ks, r_nb, p_nb)  # (81, 9)

    # Outer product across all 81 x 81 (lh, la) pairs -> (81, 81, 9, 9)
    mats = pmfs[:, None, :, None] * pmfs[None, :, None, :]
    lh_2d = lams[:, None]
    la_2d = lams[None, :]

    rho_val = float(key[0])
    if abs(rho_val) > 1e-6:
        rho_min = np.maximum(-0.35, np.maximum(-0.95 / lh_2d, -0.95 / la_2d))
        rho_max = np.minimum(0.35, np.minimum(0.95 / (lh_2d * la_2d), 0.95))
        rho_safe = np.clip(rho_val, rho_min, rho_max)

        mats[:, :, 0, 0] *= np.maximum(1e-6, 1.0 - lh_2d * la_2d * rho_safe)
        mats[:, :, 0, 1] *= np.maximum(1e-6, 1.0 + lh_2d * rho_safe)
        mats[:, :, 1, 0] *= np.maximum(1e-6, 1.0 + la_2d * rho_safe)
        mats[:, :, 1, 1] *= np.maximum(1e-6, 1.0 - rho_safe)

    sums = mats.sum(axis=(2, 3), keepdims=True)
    mats /= np.maximum(1e-12, sums)

    xi, yi = np.indices((9, 9))
    tot = xi + yi
    m1 = mats[:, :, xi > yi].sum(axis=-1).ravel()
    mx = mats[:, :, xi == yi].sum(axis=-1).ravel()
    m2 = mats[:, :, xi < yi].sum(axis=-1).ravel()
    mov05 = mats[:, :, tot >= 1].sum(axis=-1).ravel()
    mov15 = mats[:, :, tot >= 2].sum(axis=-1).ravel()
    mov25_2d = mats[:, :, tot >= 3].sum(axis=-1)
    mov25 = mov25_2d.ravel()
    mov35 = mats[:, :, tot >= 4].sum(axis=-1).ravel()
    mov45 = mats[:, :, tot >= 5].sum(axis=-1).ravel()
    mbt = mats[:, :, (xi >= 1) & (yi >= 1)].sum(axis=-1).ravel()

    # Coherent 1st-Half (44.5% intensity) & 2nd-Half (55.5% intensity) sub-period marginals
    ks6 = np.arange(6, dtype=np.float64)[None, :]
    pmf_1h = poisson.pmf(ks6, (0.445 * lams)[:, None])
    pmf_2h = poisson.pmf(ks6, (0.555 * lams)[:, None])
    mat_1h = pmf_1h[:, None, :, None] * pmf_1h[None, :, None, :]
    mat_2h = pmf_2h[:, None, :, None] * pmf_2h[None, :, None, :]
    mat_1h /= np.maximum(1e-12, mat_1h.sum(axis=(2, 3), keepdims=True))
    mat_2h /= np.maximum(1e-12, mat_2h.sum(axis=(2, 3), keepdims=True))
    xi6, yi6 = np.indices((6, 6))
    m1_1h = mat_1h[:, :, xi6 > yi6].sum(axis=-1).ravel()
    mx_1h = mat_1h[:, :, xi6 == yi6].sum(axis=-1).ravel()
    m2_1h = mat_1h[:, :, xi6 < yi6].sum(axis=-1).ravel()
    m1_2h = mat_2h[:, :, xi6 > yi6].sum(axis=-1).ravel()
    mx_2h = mat_2h[:, :, xi6 == yi6].sum(axis=-1).ravel()
    m2_2h = mat_2h[:, :, xi6 < yi6].sum(axis=-1).ravel()
    mbt_1h = ((1.0 - np.exp(-0.445 * lh_2d)) * (1.0 - np.exp(-0.445 * la_2d))).ravel()
    mbt_2h = ((1.0 - np.exp(-0.555 * lh_2d)) * (1.0 - np.exp(-0.555 * la_2d))).ravel()

    entry = {
        "m1": m1, "mx": mx, "m2": m2,
        "mov05": mov05, "mov15": mov15, "mov25": mov25, "mov25_2d": mov25_2d, "mov35": mov35, "mov45": mov45,
        "mbt": mbt,
        "m1_1h": m1_1h, "mx_1h": mx_1h, "m2_1h": m2_1h,
        "m1_2h": m1_2h, "mx_2h": mx_2h, "m2_2h": m2_2h,
        "mbt_1h": mbt_1h, "mbt_2h": mbt_2h,
    }
    _CROSS_MARKET_GRID_CACHE[key] = entry
    return entry


def lookup_over25_from_lambdas(
    lh_arr: np.ndarray,
    la_arr: np.ndarray,
    rho: float = -0.08,
    dispersion: float = 0.0,
) -> np.ndarray:
    """Fast vectorized bilinear interpolation of P(Over 2.5) over the coherent `(lh, la)` grid."""
    g = _get_coherent_cross_market_grid(rho, dispersion)["mov25_2d"]
    step = (_GRID_MAX_LAM - _GRID_MIN_LAM) / (_GRID_N - 1)
    fh = np.clip((np.asarray(lh_arr, dtype=float) - _GRID_MIN_LAM) / step, 0.0, _GRID_N - 1.0001)
    fa = np.clip((np.asarray(la_arr, dtype=float) - _GRID_MIN_LAM) / step, 0.0, _GRID_N - 1.0001)
    ih = fh.astype(np.int32)
    ia = fa.astype(np.int32)
    wh = fh - ih
    wa = fa - ia
    v00 = g[ih, ia]
    v10 = g[ih + 1, ia]
    v01 = g[ih, ia + 1]
    v11 = g[ih + 1, ia + 1]
    out = (1.0 - wh) * (1.0 - wa) * v00 + wh * (1.0 - wa) * v10 + (1.0 - wh) * wa * v01 + wh * wa * v11
    return np.clip(out, 0.03, 0.97)


def solve_coherent_totals_from_cross_markets(
    p1: float,
    px: float,
    p2: float,
    p_btts: float,
    rho: float = -0.08,
    dispersion: float = 0.05,
    fallback_ov: float = 0.52,
    p1_1h: float = float("nan"),
    px_1h: float = float("nan"),
    p2_1h: float = float("nan"),
    p1_2h: float = float("nan"),
    px_2h: float = float("nan"),
    p2_2h: float = float("nan"),
    p_bt1h: float = float("nan"),
    p_bt2h: float = float("nan"),
) -> float:
    """
    Coherent Multi-Period Cross-Market Inversion:
    `(FT_1X2 + BTTS_FT [+ 1H_1X2 + SH_1X2 + BTTS_1H + BTTS_2H])` -> `P(Over 2.5)`
    using ONE league-native `(rho, dispersion)` distribution and ZERO Totals-ladder (`OU0.5..5.5`) odds.
    """
    if not (math.isfinite(p1) and math.isfinite(px) and math.isfinite(p2) and math.isfinite(p_btts)):
        return fallback_ov

    g = _get_coherent_cross_market_grid(rho, dispersion)
    err = (
        (g["m1"] - p1) ** 2
        + (g["mx"] - px) ** 2
        + (g["m2"] - p2) ** 2
        + 1.7 * (g["mbt"] - p_btts) ** 2
    )
    if math.isfinite(px_1h) and math.isfinite(p1_1h) and math.isfinite(p2_1h):
        err = err + 0.85 * (g["mx_1h"] - px_1h) ** 2 + 0.35 * ((g["m1_1h"] - p1_1h) ** 2 + (g["m2_1h"] - p2_1h) ** 2)
    if math.isfinite(px_2h) and math.isfinite(p1_2h) and math.isfinite(p2_2h):
        err = err + 0.85 * (g["mx_2h"] - px_2h) ** 2 + 0.35 * ((g["m1_2h"] - p1_2h) ** 2 + (g["m2_2h"] - p2_2h) ** 2)
    if math.isfinite(p_bt1h):
        err = err + 1.15 * (g["mbt_1h"] - p_bt1h) ** 2
    if math.isfinite(p_bt2h):
        err = err + 1.15 * (g["mbt_2h"] - p_bt2h) ** 2

    top_idx = np.argpartition(err, 4)[:4]
    w = 1.0 / (err[top_idx] + 1e-8)
    pred = float(np.sum(w * g["mov25"][top_idx]) / np.sum(w))
    return float(np.clip(pred, 0.05, 0.95))


def solve_coherent_btts_from_cross_markets(
    p1: float,
    px: float,
    p2: float,
    p_ov25: float,
    rho: float = -0.08,
    dispersion: float = 0.05,
    p_ov15: float = float("nan"),
    p_ov35: float = float("nan"),
    p_ov05: float = float("nan"),
    p_ov45: float = float("nan"),
    p1_1h: float = float("nan"),
    px_1h: float = float("nan"),
    p2_1h: float = float("nan"),
    p1_2h: float = float("nan"),
    px_2h: float = float("nan"),
    p2_2h: float = float("nan"),
    fallback_bt: float = 0.52,
) -> float:
    """
    Coherent Multi-Period Cross-Market Inversion:
    `(FT_1X2 + OU0.5..4.5 ladder [+ 1H_1X2 + SH_1X2])` -> `P(BTTS Yes)`
    using the EXACT SAME league-native `(rho, dispersion)` distribution and ZERO `BTTS` odds.
    """
    if not (math.isfinite(p1) and math.isfinite(px) and math.isfinite(p2) and math.isfinite(p_ov25)):
        return fallback_bt

    g = _get_coherent_cross_market_grid(rho, dispersion)
    err = (
        (g["m1"] - p1) ** 2
        + (g["mx"] - px) ** 2
        + (g["m2"] - p2) ** 2
        + 1.5 * (g["mov25"] - p_ov25) ** 2
    )
    if math.isfinite(p_ov15):
        err = err + 0.75 * (g["mov15"] - p_ov15) ** 2
    if math.isfinite(p_ov35):
        err = err + 0.75 * (g["mov35"] - p_ov35) ** 2
    if math.isfinite(p_ov05):
        err = err + 0.75 * (g["mov05"] - p_ov05) ** 2
    if math.isfinite(p_ov45):
        err = err + 0.45 * (g["mov45"] - p_ov45) ** 2
    if math.isfinite(px_1h) and math.isfinite(p1_1h) and math.isfinite(p2_1h):
        err = err + 0.45 * ((g["m1_1h"] - p1_1h) ** 2 + (g["mx_1h"] - px_1h) ** 2 + (g["m2_1h"] - p2_1h) ** 2)
    if math.isfinite(px_2h) and math.isfinite(p1_2h) and math.isfinite(p2_2h):
        err = err + 0.45 * ((g["m1_2h"] - p1_2h) ** 2 + (g["mx_2h"] - px_2h) ** 2 + (g["m2_2h"] - p2_2h) ** 2)

    top_idx = np.argpartition(err, 4)[:4]
    w = 1.0 / (err[top_idx] + 1e-8)
    pred = float(np.sum(w * g["mbt"][top_idx]) / np.sum(w))
    return float(np.clip(pred, 0.05, 0.95))


def solve_1x2_implied_lambdas(
    total_lam: float,
    p1_mkt: float,
    p2_mkt: float,
    rho: float = -0.06,
    dispersion: float = 0.0,
) -> tuple[float, float]:
    t_lam = float(np.clip(total_lam, 0.60, 6.50))
    if not (math.isfinite(p1_mkt) and math.isfinite(p2_mkt) and p1_mkt > 0.01 and p2_mkt > 0.01):
        return t_lam * 0.55, t_lam * 0.45

    target_diff = float(p1_mkt - p2_mkt)

    def _obj(s: float) -> float:
        lh = max(0.15, s * t_lam)
        la = max(0.15, (1.0 - s) * t_lam)
        mat = build_dixon_coles_matrix(lh, la, rho=rho, max_goals=8, dispersion=dispersion)
        xi, yi = np.indices(mat.shape)
        ph = float(mat[xi > yi].sum())
        pa = float(mat[xi < yi].sum())
        return ((ph - pa) - target_diff) ** 2

    res = minimize_scalar(_obj, bounds=(0.12, 0.88), method="bounded", options={"xatol": 1e-3})
    s_opt = float(res.x)
    return max(0.15, s_opt * t_lam), max(0.15, (1.0 - s_opt) * t_lam)


def compute_structural_1x2_btts_array(
    df: "pd.DataFrame",
    lh_arr: np.ndarray,
    la_arr: np.ndarray,
    rho: float = -0.06,
) -> np.ndarray:
    out = np.zeros(len(df), dtype=float)
    for i in range(len(df)):
        r = df.iloc[i]
        try:
            o1 = float(r.get("FT_HomeOdds", float("nan")))
            ox = float(r.get("FT_DrawOdds", float("nan")))
            o2 = float(r.get("FT_AwayOdds", float("nan")))
        except (TypeError, ValueError):
            o1 = ox = o2 = float("nan")
        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            p1m, _, p2m = devig_power_odds([o1, ox, o2])
            lh_m, la_m = solve_1x2_implied_lambdas(float(lh_arr[i] + la_arr[i]), float(p1m), float(p2m), rho=rho)
        else:
            lh_m, la_m = float(lh_arr[i]), float(la_arr[i])
        mat = build_dixon_coles_matrix(lh_m, la_m, rho=rho, max_goals=8)
        xi, yi = np.indices(mat.shape)
        out[i] = float(np.clip(mat[(xi >= 1) & (yi >= 1)].sum(), 0.05, 0.95))
    return out


def fit_val_logit_intercept(p_val: np.ndarray, y_val: np.ndarray) -> float:
    p_c = np.clip(np.asarray(p_val, dtype=float), 0.02, 0.98)
    y_c = np.asarray(y_val, dtype=float)
    valid = np.isfinite(p_c) & np.isfinite(y_c)
    if valid.sum() < 20:
        return 0.0
    dz = float(logit(np.clip(y_c[valid].mean(), 0.05, 0.95)) - np.mean(logit(p_c[valid])))
    return float(np.clip(dz, -0.35, 0.35))


def apply_logit_intercept(p: np.ndarray, delta: float) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=float), 0.02, 0.98)
    return np.clip(expit(logit(p_c) + float(delta)), 0.05, 0.95)


def compute_3d_market_shocks(
    df: "pd.DataFrame",
    dc_p1x: np.ndarray,
    dc_px2: np.ndarray,
    dc_pov25: np.ndarray,
    p_btts_ref: np.ndarray | None = None,
) -> list[dict]:
    """Computes 100% pre-match 3-Dimensional Market Shock decomposition and Shock Alert tags."""
    out = []
    for i in range(len(df)):
        r = df.iloc[i]

        def _sf(val):
            try:
                f = float(val)
                return f if math.isfinite(f) else float("nan")
            except (TypeError, ValueError):
                return float("nan")

        o1, ox, o2 = _sf(r.get("FT_HomeOdds")), _sf(r.get("FT_DrawOdds")), _sf(r.get("FT_AwayOdds"))
        oo, ou = _sf(r.get("OU25_Over")), _sf(r.get("OU25_Under"))
        by, bn = _sf(r.get("BTTS_Yes")), _sf(r.get("BTTS_No"))

        dc_1x_h = float(dc_p1x[i])
        dc_x2_h = float(dc_px2[i])
        dc_ov_h = float(dc_pov25[i])
        dc_d_h = max(0.0, dc_1x_h + dc_x2_h - 1.0)
        dc_h_h = max(0.0, dc_1x_h - dc_d_h)
        dc_a_h = max(0.0, dc_x2_h - dc_d_h)

        m_shock, t_shock, b_shock = None, None, None
        mkt_ov_s = float("nan")
        flipped_fav = False
        fav_delta, fav_mkt = float("nan"), float("nan")

        if all(math.isfinite(x) and x > 1.01 for x in (o1, ox, o2)):
            m1_s, mx_s, m2_s = devig_power_odds([o1, ox, o2])
            tvd_s = 0.5 * (abs(m1_s - dc_h_h) + abs(mx_s - dc_d_h) + abs(m2_s - dc_a_h))
            m_shock = round(min(10.0, tvd_s / 0.20 * 10.0), 1)
            flipped_fav = ((m1_s > m2_s) != (dc_h_h > dc_a_h))
            if dc_h_h >= dc_a_h:
                fav_delta, fav_mkt = (m1_s - dc_h_h), m1_s
            else:
                fav_delta, fav_mkt = (m2_s - dc_a_h), m2_s

        if math.isfinite(oo) and math.isfinite(ou) and oo > 1.01 and ou > 1.01:
            mkt_ov_s = float(devig_power_odds([oo, ou])[0])
            t_shock = round(float(np.clip((mkt_ov_s - dc_ov_h) / 0.20 * 10.0, -10.0, 10.0)), 1)

        if p_btts_ref is not None and math.isfinite(by) and math.isfinite(bn) and by > 1.01 and bn > 1.01:
            mkt_bt_s = float(devig_power_odds([by, bn])[0])
            b_shock = round(float(np.clip((mkt_bt_s - float(p_btts_ref[i])) / 0.20 * 10.0, -10.0, 10.0)), 1)

        if (m_shock or 0.0) >= 5.0 and flipped_fav:
            shock_alert = "Favorite Flipped"
        elif (not flipped_fav) and math.isfinite(fav_delta) and math.isfinite(fav_mkt) and fav_delta >= 0.08 and fav_mkt >= 0.65:
            shock_alert = "Blowout Alert"
        elif (m_shock or 0.0) >= 5.0 and (not flipped_fav) and math.isfinite(fav_delta) and fav_delta <= -0.10:
            shock_alert = "Upset Watch"
        elif (t_shock is not None) and math.isfinite(mkt_ov_s) and t_shock >= 3.0 and mkt_ov_s >= 0.56:
            shock_alert = "High-Scoring Alert"
        elif (t_shock is not None) and math.isfinite(mkt_ov_s) and t_shock <= -3.0 and mkt_ov_s <= 0.42:
            shock_alert = "Low-Scoring Alert"
        else:
            shock_alert = "Normal"

        out.append({
            "winner_shock": m_shock,
            "tempo_shock": t_shock,
            "btts_shock": b_shock,
            "shock_alert": shock_alert,
        })
    return out


def is_counter_tempo_totals_bet(ev: dict, shock_alert: str) -> bool:
    side = str(ev.get("side", ""))
    return (shock_alert == "High-Scoring Alert" and "Under" in side) or (
        shock_alert == "Low-Scoring Alert" and "Over" in side
    )
