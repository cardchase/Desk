# ⚽ Master Soccer Quantitative Operating System — The 11 Laws & Turnkey Playbook
### The Definitive Single Source of Truth (SSOT) for the Zero-FDUK Unified Single-Brain Oracle Engine
**Location**: `sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md`

---

```mermaid
flowchart TD
    subgraph Gatekeeper["Stage 0: 54-Competition Green Tier Gatekeeper & Parquet Cache"]
        G1["soccer_historical.csv (Lone SSOT)"] --> G2["Atomic Read-Only Cache (soccer_historical.parquet <0.2s)"]
        G2 --> G3["competition_registry.py (54 Green Tier Leagues; Hard-Blocks Non-Green/Cups/Youth/MLS)"]
    end

    subgraph Sanitizer["Stage 1: FDUK-Free Sanitization & /h2h/ Bleed Purge"]
        S1["GLOBAL_TEAM_ALIASES Canonicalization"] --> S2["±2d UTC/AEST Timezone Dedup + 90m Shootout Score Restore"]
        S2 --> S3["Graph-Core Roster Connectivity + Round-Robin Matchday Cohort Bleed Purge"]
        S3 --> S4["Vectorized Odds Sanitizer ([2%, 18%] 2-Way Vig, OU0.5..4.5 Monotonicity, Bleed Nulling)"]
        S4 --> S5["Law 1 Chronological Split: Train -> 3-Fold Expanding Val -> Untouched Blind Test 300"]
    end

    subgraph Physics["Stage 2: Coherent Multi-Period NB-Dixon-Coles & Feature Replay"]
        P1["Joint (rho, NB_dispersion) Calibration Strictly on Train/Val"]
        P2["Multi-Period Cross-Market Inversion: 1H/2H/FT 1X2 + BTTS -> OU2.5 (Zero OU Odds)"]
        P3["Multi-Period Cross-Market Inversion: 1H/2H/FT 1X2 + OU0.5..4.5 -> BTTS (Zero BTTS Odds)"]
        P4["Stateful Pre-Match Feature Replay (OracleFeatureBuilder: Elo, Pi, Glicko-2, Rolling DC-MLE, Seasonality, Metabolic Rest)"]
        P1 --> P2 --> P3 --> P4
    end

    subgraph Tournament["Stage 3: 3-Fold Expanding Val Tournament & Unified Single-Brain Gating"]
        T1["Out-of-Fold Top-48 Feature Pruner (Strictly on Initial Train)"]
        T2["Two-Speed Multi-Family Tournament (LGBM/XGB Poisson, CatBoost, ExtraTrees, Factorized BTTS, ElasticNet)"]
        T3["Logit Opinion Pooling (w_SDC * z_SDC + (1-w_SDC) * z_ML) + 1-Param Temperature Scaling"]
        T4["Programmatic 3/3 Positive Val-Fold Gate @ EV >= 1.05 & Odds >= 1.50 (Else Stream Gated OFF)"]
        T1 --> T2 --> T3 --> T4
    end

    subgraph Deliverables["Stage 4: Single Blind Holdout Pass, Deliverables & Live Bundle"]
        D1["Single Blind Pass on test_slate_300.csv (Zero Snooping)"]
        D2["2D IPFP Scoreline Matrix + Draw-Calibrated League-Native MAP + 4-Point Eyeball Audit"]
        D3["3-Sheet Canonical Excel Workbook + Chart.js Equity/Drawdown HTML + Actionable CSV"]
        D4["Serialized models/champion_bundle.joblib -> predict_marquee_upcoming_master.py"]
        D1 --> D2 --> D3 --> D4
    end

    Gatekeeper --> Sanitizer --> Physics --> Tournament --> Deliverables
```

---

## 🚨 Mandatory 2-Layer Modular Architecture: Custom Per-League Training on Shared Safety Rails

> [!IMPORTANT]
> 1. **EVERY LEAGUE HAS UNIQUE PHYSICAL DNA (CUSTOM MODELS & PARAMETERS ENCOURAGED)**:
>    - Every competition is an independent physical, climatic, tactical, and market-pricing universe (e.g., **Norway Eliteserien** artificial-turf ball-skid & May–Oct goal surge; **France Ligue 1** & **Italy Serie A/B** low-block defensive conservatism & `0-0`/`1-0` zero-inflation; **UEFA UCL/UEL/UECL** heavy-tail cross-border mismatches; **Japan J1/J2** parity & summer humidity).
>    - Therefore, **every league trains and selects its own winning combination of models and parameters** from [`encyclopedia_of_predictive_models.md`](file:///d:/Project/Desk/sports/soccer/research/reference/encyclopedia_of_predictive_models.md) — including Two-Stage Zero-Inflated Hurdle GLMs (`hurdle`), `LGBM-Poisson` (`lgbp`), `XGBoost-Poisson` (`xgbp`), `CatBoost` (`catb`), `ExtraTrees` (`et`), `RandomForest` (`rf`), `RBF-Kernel SVM` (`svm_rbf` / `svmf`), `Tabular Neural MLP` (`mlp_net` / `mlpf`), `ElasticNet GLM` (`enet`), `Kalman Recursive State-Space` ratings, `Karlis-Ntzoufras` shared-tempo shocks, and `Factorized BTTS` (`lgbf`, `xgbf`, `etf`, `logf`) — across league-specific recency half-lives `hl`, Dixon-Coles decay `dc_xi`, correlation `rho`, Negative-Binomial overdispersion `dispersion`, pooling weights `w_SDC`, temperature `T`, and EV/odds gates!
>    - **Custom Per-League Training Plugins (`LeagueCustomConfig`)**: Any league may define its own custom training configuration in `sports/soccer/leagues/<region>/<league>/scripts/league_custom_config.py` (auto-discovered by `vnext2_pipeline.py`) or a custom per-league script `run_<league>_champion.py` passing `custom_config=LeagueCustomConfig(...)` into `run_turnkey_league_pipeline(...)`.
>    - **Shared Safety & Reporting Rails (Always Imported, Never Rewritten From Scratch)**: Always route data extraction through [`data_sanitizer.py`](file:///d:/Project/Desk/sports/soccer/engine/data_sanitizer.py) and Excel/HTML output generation through [`workbook_standardizer.py`](file:///d:/Project/Desk/sports/soccer/engine/workbook_standardizer.py) and [`visualizer_builder.py`](file:///d:/Project/Desk/sports/soccer/engine/visualizer_builder.py). Never write custom `openpyxl` workbook formatters from scratch so column schemas, formulas, and green/red `WON`/`LOST` fills stay 100% bug-free across every league.
> 2. **100% ZERO `football-data.co.uk` (`FDUK`)**: All historical and live predictions run strictly from [`sports/soccer/data/soccer_historical.csv`](file:///d:/Project/Desk/sports/soccer/data/soccer_historical.csv) (cached to `soccer_historical.parquet`) and [`sports/soccer/data/soccer_upcoming.csv`](file:///d:/Project/Desk/sports/soccer/data/soccer_upcoming.csv). `sports/soccer/data/football_data_uk/` is retained on disk **for human browsing ONLY** — automated CI ([`tests/test_soccer_v4_engine.py`](file:///d:/Project/Desk/tests/test_soccer_v4_engine.py)) fails immediately if any active `.py` file references `football_data_uk`.
> 3. **LIVE METRICS SSOT**: Never quote hardcoded numbers from prose. Always read [`sports/soccer/reports/oracle_champions_registry.json`](file:///d:/Project/Desk/sports/soccer/reports/oracle_champions_registry.json) and [`sports/soccer/research/01_LIVE_STATE_CHECKPOINT.md`](file:///d:/Project/Desk/sports/soccer/research/01_LIVE_STATE_CHECKPOINT.md).

---

## ⚖️ 1. The Eleven Immutable Quantitative Laws

### Law 1: The 3-Way Chronological Walk-Forward Vault (`Train -> 3-Fold Val -> Blind Test 300`)
* **Strict Temporal Chronology**: Every competition dataset is sorted chronologically and split into:
  1. **`train_slate.csv`**: Initial historical foundation (`[:val_start]`).
  2. **`val_slate.csv`**: `3` expanding chronological validation folds (`3 x 300` matches when $N \ge 1,800$; `3 x 225` when $N \ge 1,350$; `3 x 150` when $N \ge 750$). **ALL** feature selection, `(rho, dispersion)` grid fitting, specialist ranking, `w_SDC` pooling weights, temperature scaling, scoreline thresholds, and EV/probability gates are fitted **strictly on `Train` / `Val`**.
  3. **`test_slate_300.csv`**: Latest `300` sanitized completed matches, touched **strictly ONCE** for blind out-of-sample evaluation.

### Law 2: League-Adaptive Multi-Paradigm Encyclopedia Tournament (Zero Target-Market Leakage)
* Every league empirically profiles its own physical DNA on `Train` (`nordic_turf`, `low_block_attrition`, `continental_mismatch`, `east_asia_parity`, `high_press_open`, `balanced_elite` — or loads its custom `league_custom_config.py` plugin) and evaluates **8 Totals × 8 BTTS = 16 regime-tailored specialists** drawn from [`encyclopedia_of_predictive_models.md`](file:///d:/Project/Desk/sports/soccer/research/reference/encyclopedia_of_predictive_models.md):
  - **GLMs & Zero-Inflated Hurdle Models**: `HurdleGLM` (Cragg 1971 / Lambert 1992 two-stage `P(G>=1) * E[G|G>=1]`), `ElasticNet` ($L_1+L_2$ GLM).
  - **Sports Generative & State-Space Physics**: Time-Decayed Dixon-Coles MLE (`dc_xi`), Negative-Binomial overdispersion, `Kalman` recursive latent goal filter, and `Karlis-Ntzoufras` shared-tempo shock covariance.
  - **Tree & GBDT Ensembles (Dual-Speed Fast & Slow Half-Lives)**: `LGBM-Poisson`, `XGB-Poisson`, `CatBoost` Ordered Boosting, `ExtraTrees`, `RandomForest`.
  - **Kernel & Deep Tabular Specialists**: `RBF-Kernel SVM` (`svm_rbf`, `svmf`) and Regularized `Tabular Neural MLP` (`mlp_net`, `mlpf`).
  - **Factorized Two-Team Hurdle Classifiers**: `P(H>=1) * P(A>=1)` adjusted by Dixon-Coles $\tau_{00}$ across GBDT, SVM, Neural MLP, Bagged-Tree, and Logistic backbones.
* **Strict Target-Market Partitioning**:
  - `X_totals` (`98` features) contains **ZERO** `OU0.5..5.5` Totals-ladder odds.
  - `X_btts` (`100` features) contains **ZERO** `BTTS` (`FT`, `1H`, `2H`) odds.
  - `X_dc` (`86` features) contains **ZERO** `1X2` / `DC` / `DNB` odds.
* Top-4 validation specialists per league are combined with the multi-period cross-market `StructDC` solver via **Logarithmic Opinion Pooling** (`w_SDC >= 0.25` whenever cross-market coverage $\ge 50\%$) and **Slope-Protected 1-Parameter Temperature Scaling** (`sigmoid(z / T)`).

### Law 3: The Strict Flat 1.0 Unit Staking Policy & Unified Single-Brain Invariant
* **Flat `1.0u` Stake**: Zero compounding, zero multi-unit scaling, zero parlays.
* **Unified Single-Brain Invariant**: The exact calibrated probability displayed on Sheet 1 (`Over 2.5 Prob %`, `BTTS Yes Prob %`) and audited under Law 11 on Sheet 3 is the **ONLY** probability permitted to fire bets. Hidden side-models are strictly forbidden.
* **Independent Streams**: `Totals (Over/Under 2.5)` and `BTTS (Yes/No)` represent distinct event-space derivatives; if both independently clear their `3/3` Val-fold gates on a fixture, each places an independent `1.0u` flat ticket. `Double Chance` is gated OFF against closing retail vig unless explicitly cleared under Law 11, while 1X2 Dutching vs. retail DC execution odds (`compute_executable_dc_odds`) are displayed on every row for reference.

### Law 4: The Metabolic Rest Saturation & Ring-Rust Law (9-Day Cap)
* Physical recovery saturates at **9.0 days** ($\text{Rest}_{\text{eff}} = \min(\text{DaysRest}, 9.0)$), tracked across **all** domestic league, domestic cup, and continental fixtures via `build_metabolic_rest_index()` in `data_sanitizer.py` so midweek UCL/UEL/Cup fatigue is captured inside domestic leagues without contaminating league rating state.

### Law 5: Strict Zero-Imputation & Mathematical Odds Hygiene
* `sanitize_odds_dataframe()` enforces `[2.0%, 18.0%]` 2-way overrounds (`[2.0%, 20.0%]` on extreme `OU0.5/4.5` & half-time `BTTS`), `[1.5%, 22.0%]` 3-way overrounds (`FT`, `1H`, `SH`), strict ladder monotonicity (`OU0.5 < OU1.5 < OU2.5 < OU3.5 < OU4.5` Over odds; `BTTS_1H_Yes > BTTS_Yes`), and tab-bleed nulling (`BTTS == DNB/1X2`).
* Any match missing valid closing odds for a stream is strictly logged as `PASS (No Closing Odds)` (`0.0u` stake, `0.0u` PnL). Never impute synthetic odds.

### Law 6: Coherent Overdispersed Bivariate Scoreline Distribution
* Goals follow a single league-native **Gamma-Poisson (Negative Binomial) + Dixon-Coles (1997)** bivariate distribution (`build_dixon_coles_matrix(..., rho, dispersion)` with $\text{Var}(G) = \lambda + \kappa \lambda^2$), eliminating the Poisson equidispersed misspecification that previously forced contradictory positive vs. negative $\rho$ across Totals and BTTS.

### Law 7: 2D IPFP Harmonization & Flip-Protected Empirical-Mirror Scoreline Projection
* Every match's `9x9` scoreline grid is harmonized via **2D Biproportional IPFP (RAS)** (`harmonize_scoreline_matrix`) to match calibrated `Over 2.5` and `BTTS` marginals simultaneously, folded cleanly into exact `100.0%` `6x6` (`5+`) matrices on Sheet 2.
* **Flip-Protected Empirical-Mirror Projector** (`derive_league_native_scoreline_thresholds` + `project_league_native_scoreline`):
  1. Fits `(FavThr, GapThr)` strictly on `val_df` with a `-3.3x` Opposite-Winner Flip penalty (`FavThr >= 0.46`, `WSGuard = 6.0` `+0.06` bump) so tight coin-flip games stay in the Draw regime instead of flipping (`target <= 8–10%` Flips).
  2. Fits league-native empirical intra-regime quantiles strictly on `val_df` so the predicted slate mirrors actual football reality across **all 13 core scorelines** (`0-0 / 1-1 / 2-2` in Draw; `1-0 / 2-0 / 3-0 / 2-1 / 3-1` in Home Win; `0-1 / 0-2 / 0-3 / 1-2 / 1-3` in Away Win) — permanently eliminating both `1-1` draw spam and `2-1` MAP spam.

### Law 8: 3-Dimensional Pre-Match Market Shock Awareness
* Every match computes 100% pre-match `Winner Shock (0..10)`, signed `Tempo Shock (-10..+10)`, signed `BTTS Shock (-10..+10)`, and plain-English `Shock Alert` tags (`Routine Match`, `Goal-Fest Alert`, `Tight Grind Alert`, `Heavy Favorite`, `Bookie Flip (News/Injury)`, `Line Move (Draw Risk)`), applying `+0.06` favorite hurdle protection when `Winner Shock >= 6.5`.

### Law 9: Strict Unified Single-Brain Margin-of-Safety (`EV >= 1.05`) & Anti-Trap Cap
* **Strict Unified Execution**: Every active bet MUST fire directly off `p_display` (`EV >= 1.05`, `Prob >= 0.46–0.52`), plus Anti-Adverse-Selection upper EV/Odds caps (`max_ev in [1.15, 1.32]`, `max_odds in [2.30, 2.85]`).
* **Two-Sided Symmetry**: `_evaluate_single_unified_ticket` always compares `ev_side1` vs `ev_side2` symmetrically (`Over 2.5` vs `Under 2.5`; `BTTS Yes` vs `BTTS No`).
* **Programmatic `3/3` Positive Val-Fold + Law 11 Val Guard**: Requires **strictly positive PnL (`>= +0.20u`) in ALL `3/3` expanding Validation folds** AND `Val Brier <= +4.0 bps` vs closing market; streams failing either gate are automatically gated **OFF**.

### Law 10: The Institutional Minimum Odds Floor (`Odds >= 1.50` Policy A)
* Across **ALL** 54 Green Tier competitions and **ALL** streams, **no bet is ever placed below `Odds = 1.50`**. Selections priced `< 1.50` are logged as `PASS (Odds X.XX < 1.50 Floor)`.

### Law 11: The Market-Beating Calibration & Statistical Significance Deployment Gate
* Sheet 3 (`Executive Scorecard`) reports **Paired Diebold-Mariano Brier `t-stat` & `p-value`** (`_paired_brier_dm_test`) comparing per-match squared error against Power-devigged closing odds, alongside 1-sample PnL `t-stat` & `p-value`.
* A competition is cleared as **`CLEARED FOR LIVE / PAPER DEPLOYMENT`** ONLY when it has active `3/3` Val-fold stream(s), positive Blind-300 PnL, and beats devigged closing market Brier & Log-Loss on an active stream. Otherwise it is classified honestly as **`RESEARCH / PAPER-TRACK HOLD`** or **`CAPITAL PROTECTED — ALL STREAMS GATED OFF (0 BETS)`**.

---

## 🛠️ 2. Standard Turnkey Execution Workflow (For Humans & Smaller Models)

### A. Onboarding or Upgrading One Competition (1 Command)
```powershell
# By Country + Competition name (resolves all 54 Green Tier specs automatically):
d:\Project\Desk\.venv\Scripts\python.exe -m sports.soccer.engine.vnext2_pipeline --country "Norway" --competition "Eliteserien"

# Or by canonical league_key:
d:\Project\Desk\.venv\Scripts\python.exe -m sports.soccer.engine.vnext2_pipeline --league premier_league
```

What this single command automatically executes and verifies:
1. Resolves the competition against the 54-league Green Tier registry (blocking Non-Green competitions immediately).
2. Loads `soccer_historical.parquet` (`<0.2s`, auto-synced to `soccer_historical.csv`), canonicalizes club names, collapses `±2d` timezone duplicates, purges `/h2h/` cross-competition & cup bleed via two-pass graph-core connectivity + round-robin matchday density scoring, restores 90-minute regulation scores on shootout rows, and sanitizes all odds markets.
3. Locks `data/<league>_clean.csv`, `train_slate.csv`, `val_slate.csv`, and `test_slate_300.csv`.
4. Fits coherent `(rho, dispersion)` on `Train/Val`, builds the cross-competition metabolic rest calendar, and replays `OracleFeatureBuilder` chronologically.
5. Runs the 3-fold expanding validation tournament, fits `w_SDC` + temperature `T`, locks `3/3` positive-fold `EV >= 1.05` stream gates (gating OFF noisy streams), and calibrates league-native scoreline thresholds.
6. Evaluates `test_slate_300.csv` **strictly ONCE**, runs the 4-Point Director Eyeball Audit, saves `models/champion_bundle.joblib`, generates the 3-sheet Excel workbook (`reports/<league>_season_audit_300_matches.xlsx`), HTML visualizer, actionable CSV, and refreshes `sports/soccer/reports/oracle_champions_registry.json` + `global_syndicate_interactive_equity_visualizer.html`.

### A2. Customizing Models & Parameters for a Specific League (`league_custom_config.py`)
Whenever a league's unique turf, climate, or tactical structure warrants custom model families, recency half-lives, or Dixon-Coles decay `dc_xi`, create or edit `sports/soccer/leagues/<region>/<league>/scripts/league_custom_config.py` (see [`norway/eliteserien/scripts/league_custom_config.py`](file:///d:/Project/Desk/sports/soccer/leagues/norway/eliteserien/scripts/league_custom_config.py) and [`france/ligue_1/scripts/league_custom_config.py`](file:///d:/Project/Desk/sports/soccer/leagues/france/ligue_1/scripts/league_custom_config.py)):
```python
from sports.soccer.engine.vnext2_pipeline import LeagueCustomConfig

LEAGUE_CUSTOM_CONFIG = LeagueCustomConfig(
    regime_mode="nordic_turf",  # or "low_block_attrition", "continental_mismatch", "east_asia_parity", "high_press_open", "balanced_elite"
    regime_description="Custom League Physical Regime",
    dc_xi=0.0023,
    top_k_features=44,
    tot_model_specs=[("HurdleGLM-Fast", "hurdle", 1.5), ("LGBPois-Fast", "lgbp", 1.1), ("MLPNet-Med", "mlp_net", 2.2), ("RBFSVM-Med", "svm_rbf", 2.4)],
    bt_model_specs=[("SVMFact-RBF", "svmf", 2.2), ("MLPFact-Med", "mlpf", 2.2), ("XGBFact-Fast", "xgbf", 1.1), ("ETFact-Slow", "etf", 3.2)],
)
```
`vnext2_pipeline.py` auto-discovers `league_custom_config.py`, validates every candidate strictly on the 3 expanding Validation folds (`Train / Val` only — zero `test_slate_300` snooping!), and renders outputs via the shared `workbook_standardizer.py` rails.

### B. Refreshing All Onboarded Competitions
```powershell
d:\Project\Desk\.venv\Scripts\python.exe -m sports.soccer.engine.vnext2_pipeline --all-onboarded
```

### C. Scoring Live Upcoming Fixtures (`soccer_upcoming.csv`)
```powershell
# 1. Scrape upcoming fixtures with deep multi-period odds:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\soccer_upcoming.py --days 3

# 2. Score all fixtures across all serialized champion_bundle.joblib leagues (<2s):
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\predict_marquee_upcoming_master.py
```

### D. Running Full Codebase, Zero-FDUK & 10-Point Test Verification
```powershell
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\engine\verify_codebase_integrity.py
```

---

## 📋 3. Copy-Paste Prompt for Onboarding Any New Green Tier League (Optimized for Lightweight Models)

```text
Onboard [Country] / [Competition] using our canonical Zero-FDUK Unified Single-Brain pipeline:
1. Check `competition_registry.py` and inspect `soccer_historical.parquet` coverage for [Country] / [Competition]. If unhealed/corrupt (>20% missing core markets), stop and output the exact `heal_corrupt_odds.py --country "[Country]" --competition "[Competition]"` command.
2. Otherwise, run:
   `d:\Project\Desk\.venv\Scripts\python.exe -m sports.soccer.engine.vnext2_pipeline --country "[Country]" --competition "[Competition]"`
   (DO NOT write custom training scripts, DO NOT touch `football_data_uk`, and DO NOT lower `EV < 1.05` or override `<3/3` Val-fold gates.)
3. Run `d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\engine\verify_codebase_integrity.py`.
4. Update `sports/soccer/research/01_LIVE_STATE_CHECKPOINT.md` and `sports/soccer/reports/README.md` from `sports/soccer/reports/oracle_champions_registry.json`, and report the verified 3-fold Val, Blind-300 Holdout, Law 11 DM p-values, and 4-Point Eyeball Audit concisely.
```
