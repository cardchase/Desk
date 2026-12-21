# 🔬 Research Experiments & Backtest Suite
### Specialized Diagnostic & Empirical Validation Scripts for Soccer Quantitative Modeling
**Location**: `sports/soccer/research/experiments/`

---

## 🧭 Overview

This directory contains standalone, reproducible Python backtesting scripts used to validate statistical hypotheses, distance metrics, and staking policies across out-of-sample slates.

| Script Name | Purpose | Key Findings / Validations |
| :--- | :--- | :--- |
| **[`investigate_likely_score_impact.py`](file:///d:/Project/Desk/sports/soccer/research/experiments/investigate_likely_score_impact.py)** | Evaluates the geometric and directional closeness of the **Most Likely Scoreline** against actual scores across 600 out-of-sample matches (300 EPL + 300 UCL). | Proved that **Clean Sheet Decay + 2D IPFP** monotonically reduces L1 goal error from $1.930 \to \mathbf{1.827}$ goals, and surges UCL 1X2 directional accuracy from $41.67\% \to \mathbf{49.33\%}$. |
| **[`investigate_option_a_b_c_impact.py`](file:///d:/Project/Desk/sports/soccer/research/experiments/investigate_option_a_b_c_impact.py)** | Backtests **Option A (Sniper)**, **Option B (Balanced)**, and **Option C (High-Margin Innovation)** across 5 policy regimes on 600 matches. | Proved that **Scoreline Consensus Filtering** surges UCL Option A ROI from $18.69\% \to \mathbf{22.85\%}$, surges UCL Tiered profit by **$+59.3\%$ ($+11.94\text{u} \to \mathbf{+19.02\text{u}}$)**, and proved that **Exact Score Sniping ($P \ge 12\%$)** delivers **$+35.40\text{u}$ ($+37.66\%$ ROI)** in UCL. |
| **[`inspect_filtered_bets.py`](file:///d:/Project/Desk/sports/soccer/research/experiments/inspect_filtered_bets.py)** | Audits specific individual match tickets where the Double Chance model disagreed with the Most Likely Scoreline mode. | Confirmed that in UCL, **4 out of 6 conflicting bets were confirmed actual losses**, proving why the Consensus Filter eliminates false signals. |
| **[`update_master_operating_system.py`](file:///d:/Project/Desk/sports/soccer/research/experiments/update_master_operating_system.py)** | Synchronizes the master quantitative operating system across global SSOT locations and the persistent chat artifact. | Maintains mathematical and architectural alignment across all documentation. |

---

## 🏃 Execution Commands

Run any experiment from the workspace root (`d:\Project\Desk`):

```bash
# 1. Investigate scoreline closeness and goal distance metrics:
.venv\Scripts\python.exe sports/soccer/research/experiments/investigate_likely_score_impact.py

# 2. Backtest Option A, B, and C staking policies:
.venv\Scripts\python.exe sports/soccer/research/experiments/investigate_option_a_b_c_impact.py

# 3. Inspect individual filtered conflict bets:
.venv\Scripts\python.exe sports/soccer/research/experiments/inspect_filtered_bets.py
```
