# 📘 Soccer Model Research Playbook & Prompt Cheatsheet

> **The Human + AI Quant Collaboration Guide for Football (Soccer)**  
> *Use this document whenever starting a new chat in Antigravity to instantly restore full context, maintain research discipline, and guide model improvement.*

---

## 🧭 Why This Document Exists

When you click **`+` (New Chat)** in the Antigravity IDE, all previous conversational history resets. 

This playbook acts as your permanent memory bridge. Whenever you start a fresh chat for soccer, copy and paste one of the starter prompts below. The AI will immediately recognize your exact architecture, dataset state, mathematical philosophy, and audit rules.

> [!TIP]
> **Turnkey League Research Blueprint**: For the definitive 5-stage quantitative operating system to research any new league (from raw historical data, 23 physical features, and the 4-phase tournament of Trees, Academic Copulas, State-Space, and Tabular Deep Learning, to +60u actionable betting portfolios), refer directly to the **[Master Soccer Quantitative Workflow & Operating System](file:///d:/Project/Desk/sports/soccer/MASTER_LEAGUE_RESEARCH_WORKFLOW.md)** (also in [`research/`](file:///d:/Project/Desk/sports/soccer/research/02_OPERATING_SYSTEM_11_LAWS.md)).

---

## 🏛️ The StarLizard / Tony Bloom Quantitative Doctrine

> ***"Our goal is not to predict the unpredictable; it is to ensure our process is mathematically sound, selective, and accountable."***

Our institutional benchmark is the operational standard set by world-class syndicates (such as Tony Bloom's **Starlizard** / Brighton & Hove Albion, and Matthew Benham's **Smartodds** / Brentford):

### 1. The Power of the Pass (Discipline is the Alpha)
* **Retail punters want action on every match on television.** Syndicates don't care about the match; they care about **market mispricing**.
* In our Brazil testbed, passing on 223 out of 233 candidate bets was not a limitation—**it was the entire reason the portfolio delivered an 80% win rate and +166% ROI in Série B.** 
* If a syndicate reviews 1,000 matches on a Saturday, finding an actionable edge on only **8 to 15 of them** is where multi-million-dollar compounding occurs.
* **Cold-Blooded Telemetry (The Ledger):** Every prediction, unit of risk, closing line movement (CLV%), and projection error is tracked in an immutable ledger. We never fool ourselves by confusing bad process with bad luck.

### 2. Generative Modeling of the Event Space
* Syndicates never predict "Team A wins" or "Team B draws" directly. They build proprietary physics models that simulate the **data-generating process** (expected goals, defensive friction, pitch fatigue, tactical speed).
* We replicate this exact philosophy: modeling joint Poisson goal distributions ($\lambda_h, \lambda_a$) first, and deriving market fair values analytically.

### 3. Hunting Where the Bookmaker is Weak (Asymmetric Liquidity)
* Bookmaker trading desks dedicate 90% of their risk models to the English Premier League and UEFA Champions League. 
* In secondary tiers—**Brazilian Série B, Japan J2, Korea K-League, Scandinavian leagues, South American domestic cups**—bookmakers use crude, copy-pasted pricing models anchored to European scoring baselines. That is where retail money bets blindly, and where systematic syndicates extract consistent double-digit yield.

### 4. The Division of Labor: Flight Recorder vs. Engineering Team
* **The Python Code is the "Flight Recorder":**
  * Automatically collects odds, logs predictions to `betting_audit_ledger.csv`, records Closing Line Value (CLV%), and grades outcomes against actual box scores.
  * The code **never autonomously rewrites its own betting logic**—unsupervised self-modification leads to fatal overfitting and chasing short-term noise.
* **You & Antigravity are the "Engineering Team":**
  * **You (The Domain Expert):** Bring tactical football understanding (managerial setups, fixture congestion, travel fatigue, relegation desperation, derby rivalry dynamics, and sanity checks).
  * **Antigravity (The Quant Engineer):** Provides probability distributions (Poisson / Dixon-Coles / Negative Binomial), cross-market covariance modeling, neural net alpha classifiers, and out-of-sample backtesting.

### 5. The 30–40 Match Sample Size Rule (Anti-Knee-Jerk Guardrail)
* Soccer is a **low-scoring, high-variance sport** (~2.7 goals per match). A single 89th-minute deflected goal or an early soft red card can flip a bet.
* **Never tweak the model based on 2 or 3 bad matches.**
* In soccer, wait until **at least 30 to 40 bets have settled** in `data/betting_audit_ledger.csv` before performing a statistical retrospective.

---

## 🔬 Empirical Quantitative Realities (Ground Truth from 243,000+ Matches)

Before designing any model, these mathematical truths—derived from our historical database—must govern all predictions:

### 1. The "Scoreline Monopoly" (The 62% Rule)
Football is fundamentally a **$4 \times 4$ probability grid** (0 to 3 goals per side). Out of thousands of possible scorelines, **just 8 scores account for 62.0% of every match in world football history**:
* `1 – 1`: **10.4%** *(The single most common outcome in world football)*
* `1 – 0`: **10.3%**
* `2 – 1`: **8.3%**
* `0 – 1`: **7.5%**
* `0 – 0`: **7.3%**
* `2 – 0`: **7.3%** *(The "Game-State Freeze" — once a quality side goes up 2–0, they shut down the game)*
* `1 – 2`: **6.3%**
* `0 – 2`: **4.6%**

### 2. The 1st Half vs. 2nd Half Goal Uncoupling ($\rho \approx 0.1288$)
In basketball, 1st half and full game totals correlate at $\rho \approx +0.80$. In soccer, the correlation between 1st half goals and 2nd half goals is **virtually zero ($\rho = +0.1288$)**:
* **1st Half (44.6% of goals | 1.26 avg):** A disciplined tactical chess match with fresh legs and rigid defensive blocks.
* **2nd Half (55.4% of goals | 1.56 avg):** Fatigue sets in, tactical structures break down, managers make attacking substitutions, and trailing teams leave counter-attack space.
* **Key Rule:** A $0\text{–}0$ first half tells you almost nothing about whether the second half will explode with goals.

### 3. The Both Teams to Score (BTTS) "Draw Trap"
* Overall historical draw rate: **23.1%**.
* When **BTTS = NO** (one or both teams fail to score): Draw probability is only **14.9%** (must be $0\text{–}0$).
* When **BTTS = YES** (both teams score): Draw probability jumps to **31.1%**!
* **Betting Pitfall:** Public bettors love betting *Favorite to Win + BTTS Yes*. Mathematically, both teams scoring dramatically doubles the probability that the match ends in a draw ($1\text{–}1$ or $2\text{–}2$).

### 4. Aggregation Bias Warning (Simpson's Paradox across Leagues)
Never pool all competitions into a single global scoring model:
* **Argentina / Colombia / Brazil Série B:** Averages $2.15\text{–}2.35$ goals/game | $63\%$ Unders | High travel fatigue and clean sheet frequency.
* **Germany Bundesliga / Austria / Netherlands:** Averages $3.25\text{–}3.50$ goals/game | $65\%\text{–}70\%$ Overs | Gegenpressing and high defensive lines.
* **The Rule:** Every country and competition tier requires independent calibration while preserving interconnected ratings for promotion/relegation tiers.

### 5. The Post-2022 Regulatory Shift (Era Non-Stationarity)
Modern top-flight football (post-2022) has experienced a deliberate regulatory push for higher scoring:
* **Stoppage Time Expansion:** FIFA's 2022 directive adds 8–14 minutes of extra time per match (+8–10% active playing time).
* **Permanent 5-Substitutions Rule (IFAB 2022):** 50% of outfield players can be refreshed, keeping pressing intensity high into the 90th minute.
* **VAR Penalties:** Handballs and micro-contacts in the box award higher penalty rates (~80% conversion).
* **The Rule:** Historical training sets must apply **exponential time-decay weighting** ($\lambda \approx 0.0035$) so recent matches carry greater weight than decade-old matches.

### 6. The "Rest Paradox" vs. Match Rhythm & Selection Bias (Study of 27,000 Matches)
Retail bettors and public models naively assume that "more rest = better performance." Our empirical analysis of **26,999 team match appearances** completely disproved this:

| Rest Days Category | Match Volume | Win Rate | Avg Points/Game | Goal Differential | Tactical Implication |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **2–3 Days (Extreme / Midweek)** | 5,761 | **38.3%** | **1.38** | **+0.035** | **Highest win rate & performance** (Peak rhythm) |
| **4 Days (Short Turnaround)** | 4,995 | 36.8% | 1.34 | -0.004 | Stable competitive output |
| **5–6 Days (Normal Rest)** | 3,576 | 36.4% | 1.33 | +0.006 | Standard baseline |
| **7–8 Days (Full Week Rest)** | 7,165 | 36.5% | 1.34 | +0.014 | Standard baseline |
| **9–14 Days (Extended Rest)** | 3,862 | 35.7% | 1.31 | -0.033 | Noticeable drop in sharpness |
| **15–30 Days (Extended Layoff / Break)**| 1,640 | **32.9%** | **1.23** | **-0.109** | **Worst performance** ("Match Rustiness") |

#### The Rest Disparity Anomaly (Complete 3-Way 1X2 Breakdown):
In football, every match is a 3-way discrete outcome ($\text{Home} + \text{Draw} + \text{Away} = 100\%$). When we examine the full 3-way distribution across 12,830 matches with verified rest disparity:

| Rest Disparity Scenario | Matches | Home Win % | Draw % | Away Win % | Total % | Home PPG | Away PPG |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Away Major Rest Adv (Away +4d+)** | 1,936 | **50.8%** | **27.2%** | **22.1%** | 100.1% | **1.80** | **0.93** |
| **Away Slight Rest Adv (Away +2-3d)**| 2,547 | **49.9%** | **26.0%** | **24.1%** | 100.0% | **1.76** | **0.98** |
| **Equal Rest ($\pm$1 Day)** | 5,494 | **49.3%** | **26.5%** | **24.2%** | 100.0% | **1.74** | **0.99** |
| **Home Slight Rest Adv (Home +2-3d)**| 1,539 | **46.1%** | **29.4%** | **24.4%** | 99.9% | **1.68** | **1.03** |
| **Home Major Rest Adv (Home +4d+)** | 1,314 | **45.7%** | **27.1%** | **27.2%** | 100.0% | **1.64** | **1.09** |

* **Draws are completely steady ($\approx 26\%\text{–}29\%$):** Notice that draws do not collapse. When Home has a slight rest advantage, draws actually increase to **29.4%**.
* **Points Per Game (PPG) Proves the Paradox:** In football scoring ($3\text{ pts for win, } 1\text{ pt for draw, } 0\text{ for loss}$), the Home team on a short 3-day turnaround earns **1.80 PPG**, whereas a Home team resting for a full week off drops to **1.64 PPG**!

#### Why the "Rest Paradox" Exists (The 3 Quantitative Mechanisms):
1. **Cognitive Match Rhythm & Tactical Automatism:** Elite footballers maintain aerobic fitness regardless of calendar days. Playing every 3–4 days keeps passing lanes, spatial decision-making, and pressing triggers automated at game speed. Teams with 10–20 days off suffer **"match rustiness"** (slow micro-reactions, heavy first touches).
2. **The "Quality Selection Bias":** Why do teams play every 3 days? **Because they are winning.** Superpowers compete across multiple tournaments (Champions League, Copa Libertadores, domestic cups). Teams resting 7 days a week are bottom-half sides already eliminated from everything. Backing the "rested" team is often accidentally backing the inferior team.
3. **The 5-Substitutions Buffer:** With 5 subs allowed, managers rotate 3–5 starters for midweek games. The eleven players on the pitch on 3 days rest are physically fresh, yet psychologically locked into winning momentum.

#### Where Fatigue *Actually* Matters:
* **Circadian & Travel Disruption:** A 3-day turnaround within the same region has zero negative impact. A 3-day turnaround involving a 3,500 km flight across time zones or playing at 3,600m altitude (e.g. La Paz) severely degrades physical output.
* **Squad Depth Depletion:** Small clubs with shallow squads collapse when forced into 3 games in 7 days because the manager cannot rotate without a steep quality drop.
* **Late-Game Defensive Lapses (75'+):** Fatigue does not stop teams from scoring; it causes mental lapses in the final 15 minutes (tracking back-post runners, conceding set-piece fouls).
* **The Rule:** **Never apply a naive linear penalty for short rest.** Replace raw calendar rest with **Travel Mileage, Squad Rotation Depth Index, and 75'+ Defensive Decay.**

---

## ⚡ The Two-Stage Quant Engine & Deep Neural Net Edge Detector

> [!IMPORTANT]
> **Testbed & Extensibility Note:**
> This 2-Stage Neural Net and Dual Consensus framework was rigorously prototyped and backtested on **Brazilian Football (Série A & Série B)** as our primary proof-of-concept testbed. 
> While the specific parameters ($\lambda_{\text{tot}} \le 2.25$, Série B dominance) reflect Brazilian grinding dynamics, **this exact architectural blueprint will be extended across every marquee competition globally** once the 2,084-competition master dataset finishes scraping. Each marquee league will receive its own calibrated regime and Neural Net weights.

In our empirical research on Brazilian football (14,175 historical matches; 186 out-of-sample walk-forward test matches), we uncovered a critical divergence:

```
┌────────────────────────────────────────────────────────────────────────┐
│ TOTALS & BTTS MARKETS ONLY (Over/Under 2.5 + BTTS No)                  │
│ Out-of-sample Walk-forward: +18.09 units | +8.11% to +25.53% ROI       │
├────────────────────────────────────────────────────────────────────────┤
│ 1X2 MATCH WINNER MARKETS ONLY (Home / Draw / Away)                     │
│ Out-of-sample Walk-forward: -31.58 units | -17.94% ROI (The Vig Trap)  │
└────────────────────────────────────────────────────────────────────────┘
```

### 1. Why 1X2 Fails vs. Why Totals & BTTS No Delivers High Alpha
* **The 1X2 Trap:** Bookmaker margins (vig) on 1X2 in domestic leagues are tight (3–4%), and actual draw rates vary wildly (from 16% to 28%). Dixon-Coles models often overestimate draw probabilities and away underdogs, triggering adverse selection.
* **The Goal Suppression Alpha:** Bookmakers price totals by anchoring to European high-scoring baselines. In defensive, grinding leagues (like Brazilian Série B), clean sheets occur in over 50% of matches, yet bookmakers price BTTS No at **$3.10\text{–}4.70$**.
* **The High-Odds Illusion:** Odds of $3.20$ or $4.70$ are not "wild longshots" in defensive matchups—they are often the single most probable outcome. At $3.30$ average odds, you only need to win $>30.3\%$ to break even; winning 60–80% creates massive asymmetric compounding.

### 2. Complete Neural Net & Hybrid Quant Architecture

```
                       ┌────────────────────────────────────────────────────────┐
                       │ Raw Match Features & Rolling Dynamic Tracker           │
                       │ (Elo, Decay Attack/Defense λ=0.0035, Rest Days, L5)   │
                       └──────────────────────────┬─────────────────────────────┘
                                                  │
                                                  ▼
                       ┌────────────────────────────────────────────────────────┐
                       │ STAGE 1: Bivariate Poisson Physics Engine (Dixon-Coles)│
                       │ Computes λ_home, λ_away, P(Under), P(BTTS No), Base EV │
                       └──────────────────────────┬─────────────────────────────┘
                                                  │
                                                  ▼
                       ┌────────────────────────────────────────────────────────┐
                       │ STAGE 2: Deep MLP Neural Network (Edge Detector)       │
                       │ Multi-Layer Perceptron (15 Inputs -> 64 -> 32 -> 1)    │
                       │ Features: Odds, Implied Prob, Base EV, Def Product,    │
                       │ Rest Diff, Momentum Diff, Serie A vs B Indicator       │
                       │ Target: P(Bet Wins | Multi-Dimensional Match Dynamics) │
                       └──────────────────────────┬─────────────────────────────┘
                                                  │
                                                  ▼
                       ┌────────────────────────────────────────────────────────┐
                       │ DUAL CONSENSUS EXECUTION ENGINE                         │
                       │ Triggers bet IF Odds >= 1.80 AND Physics EV >= 10%     │
                       │ AND Neural Net EV >= 5%                                │
                       └────────────────────────────────────────────────────────┘
```

#### Detailed Architecture Specifications:
* **Corpus Base:** 8,132 historical candidate bets with $\text{Odds} \ge 1.80$ from 14,175 matches.
* **Model Type:** Multi-Layer Perceptron (`MLPClassifier`), 2 hidden layers `(64, 32)` with ReLU activations.
* **Optimizer & Loss:** Adam optimizer, log-loss objective with L2 regularization ($\alpha = 0.01$).
* **Input Features (15 Dimensions):** Market Odds, Market Implied Probability, Generative Model Probability ($P_{\text{Dixon-Coles}}$), Generative EV, League Indicator, Elo Differential, Home/Away Attack Ratings, Home/Away Defense Ratings, Joint Defensive Product ($\text{def}_h \times \text{def}_a$), L5 Momentum Disparity, Rest Days Disparity, and Expected Game Pace ($\lambda_{\text{tot}}$).
* **Overfitting Safeguards:** 15% validation split with early stopping (`n_iter_no_change = 10`), standard z-score feature scaling.

---

### 3. The 5-Gate Dual Consensus Decision Pipeline

```
                       MATCH INGESTION & ODDS SCRAPE
                                    │
                  [Gate 1: Target Market & League]
                       Is League == Série B?
                       Is Market == Under 2.5 OR BTTS: No?
                         /                     \
                      NO                        YES
                     /                            \
           ❌ REJECT / PASS                 [Gate 2: Minimum Odds]
                                            Is Odds >= 1.80 (ideally >= 2.00)?
                                              /                     \
                                           NO                        YES
                                          /                            \
                                ❌ REJECT / PASS             [Gate 3: Physics Engine]
                                                             Is Generative EV >= +10.0%?
                                                             (λ_home + λ_away <= 2.25)
                                                               /                     \
                                                            NO                        YES
                                                           /                            \
                                                 ❌ REJECT / PASS             [Gate 4: Neural Net]
                                                                              Is NN EV >= +5.0%?
                                                                              (Dual Consensus)
                                                                                /             \
                                                                             NO                YES
                                                                            /                    \
                                                                 🟡 TIER 2 (LEAN)       🟢 TIER 1 (BET 1.0u)
```

| Gate | Filter Rule | Condition to GO (PASS) | Condition to NO-GO (REJECT) |
| :---: | :--- | :--- | :--- |
| **1** | **Target Market** | **BTTS: No** OR **Under 2.5 Goals** | 1X2 Match Winner, Draw, Over 2.5, BTTS: Yes |
| **2** | **League Scope** | **Secondary/Defensive Tiers (e.g. Série B)** | Elite tiers with hyper-efficient lines (unless $\ge 2.50$ odds + extreme EV) |
| **3** | **Minimum Odds** | **$\text{Odds} \ge 2.00$** (ideally $2.10\text{–}4.70$) | $\text{Odds} < 1.80$ (Avoid low-margin chalk) |
| **4** | **Physics Engine** | **$\text{EV}_{\text{phys}} \ge +10.0\%$** ($\lambda_{\text{tot}} \le 2.25$) | $\text{EV}_{\text{phys}} < +8.0\%$ |
| **5** | **Neural Net** | **$\text{EV}_{\text{NN}} \ge +5.0\%$** AND $P_{\text{NN}} \ge 40.0\%$ | $\text{EV}_{\text{NN}} < 0\%$ OR Model Disagreement |

**Out-of-Sample Result:** Across 186 test matches, the Dual Consensus portfolio isolated **10 Série B bets: 8 Wins, 2 Losses (80.0% strike rate) at 3.28 average odds, generating +16.60 units (+166.0% ROI)**.

---

## 🌍 League Specialization & Marquee Competition Hierarchy

### 1. The Interconnected National Tier Principle
* **Do NOT treat leagues in a vacuum:** Promotion and relegation link domestic tiers (e.g. Série A $\leftrightarrow$ Série B; Premier League $\leftrightarrow$ Championship; Bundesliga 1 $\leftrightarrow$ Bundesliga 2).
* **The Rule:** Replay team ratings across interconnected tiers so newly promoted teams carry their true historical power ratings, but **segment betting execution by tier** because market liquidity and bookmaker sharpness differ dramatically between Tier 1 and Tier 2.

### 2. Distinct Global Tactical Regimes
* **The South American Grinder Regime (Brazil Série B, Argentina Primera Nacional, Colombia):**
  * Extreme travel distances, high tactical friction, physical low-block defending.
  * *Primary Alpha:* **BTTS No** and **Under 2.5 Goals** at mispriced high odds ($2.20\text{–}4.70$).
* **The German Bundesliga "Superpower Paradox":**
  * League-wide baseline is European "Chaos Ball" (3.30+ goals/game; 65%+ Over 2.5; 61%+ BTTS Yes).
  * *The Anomaly:* When dominant superpowers (**Bayern Munich**, Bayer Leverkusen) play at home against lower-half opposition, public models blindly price BTTS Yes as a favorite. In reality, the superpower suffocates possession (75%+), holds the underdog to $<0.30$ xG, and wins 3–0 or 4–0.
  * *Primary Alpha:* **BTTS No**, **Win to Nil**, and **Asian Handicap -2.0 / -2.5** against lower-tier opposition.

---

## 🛡️ Market Integrity, Toxicity & Match-Fixing Detection

### 1. The Reality of Match Manipulation
Match fixing almost never occurs in elite competitions (Premier League, Bundesliga, Champions League) where players earn millions. It is concentrated in unmonitored off-season club friendlies, semi-professional regional cups, and end-of-season dead-rubbers.

### 2. The Single-Snapshot Reality (Operating from Australia / Evening Pulls)
Running a single daily snapshot in the evening (AEST, 10–12 hours before European/American kickoff) does **not** handicap our ability to detect toxic markets:
1. **OddsPortal Stores the Opening Line:** Every match scrape captures both `Opening Odds` and `Current Odds`. A sudden collapse (e.g. $3.50 \to 1.85$) is caught instantly from the single file.
2. **Synthetic Discrepancy (Model-vs-Market Divergence):** Our Physics Engine provides an independent fair value. If market odds trade at an abnormal **$\ge 28\%$ divergence** from our ratings with no confirmed team news, the model flags **Toxicity Warning** and **PASSES**.
3. **The "Biscotto" / Mutual Collusion Filter:** In late-season tournaments or group stages where a draw guarantees advancement for both sides, market draw odds frequently plunge below **$2.05$**. The engine automatically blacklists these matches.

### 2.1 The Overnight (T-12h) Execution Architecture
Operating 10–12 hours prior to kickoff is standard practice among quantitative syndicates for capturing early market liquidity and Closing Line Value (CLV):
* **🟢 Locked Overnight Value:** Selections where system physics dominate individual lineup changes (Under 2.5 in low-scoring regimes, Tactical Parity Draws, High-Exp Over 2.5). Bet these overnight to lock in early odds before bookmaker juice adjusts.
* **🟡 Morning Confirmation Watchlist:** Player-sensitive selections (e.g., heavy 1X2 favorites or BTTS lines where a single striker's injury can sway probability by 10%+). Tagged with `AWAIT_LINEUP` for a quick 60-second review when official team sheets drop 60 minutes before kickoff.

### 2.2 Cross-Competition Ingestion ("The Metabolic Shadow")
When modeling elite leagues (Premier League, La Liga, Serie A), teams play external cup/continental games:
* Keep league directories strictly isolated.
* Extract a lightweight **Metabolic Shadow** from `data/soccer_historical.csv`:
  * `rest_days_universal`: Days since the club played any official competitive match across all tournaments.
  * `squad_rotation_risk`: Flagged when `rest_days_universal < 3.5` following a high-intensity continental/cup fixture.

### 3. The 60–80 Regulated Marquee Whitelist
To guarantee market liquidity and bookmaker solvency without limiting volume:
* Restrict execution to the **top 60–80 professional national championships** across Europe, the Americas, and Asia/Oceania.
* This pool alone generates **400 to 650 liquid matches every weekend**. You never need to touch murky amateur or unmonitored friendly games.

---

## 📊 Canonical Master Excel Audit Template (SSOT)

All league backtests, 300 out-of-sample audits, and model scorecards must strictly conform to our master reference template:
* 📗 **[Populated Reference Template (300 Matches)](file:///d:/Project/Desk/sports/soccer/templates/template_league_season_audit_300_matches.xlsx)** (`619.6 KB`): Populated reference workbook with 300 matches, 26-column Scoreline Matrix, and 3,598 rows of Dixon-Coles 6x6 copula grids with actual score target hits highlighted in emerald (`#86EFAC`).
* 📘 **[Clean Blank Starter Template with Headers & Formulas](file:///d:/Project/Desk/sports/soccer/templates/template_league_season_audit_300_matches_blank.xlsx)** (`512.8 KB`): Clean starter workbook with all 26 standardized column headers, column widths, number formats, header styles, and active cumulative PnL formulas (`=Z{r-1}+SUM(W{r}:Y{r})`).
* 📑 **[Template Schema & Data Dictionary Specification](file:///d:/Project/Desk/sports/soccer/templates/README.md)**: Field-by-field definitions for every column in Sheet 1 and matrix block in Sheet 2.
* ⚙️ **[Automated Workbook Generator Engine](file:///d:/Project/Desk/sports/soccer/engine/workbook_standardizer.py)**: Automated script to standardize any league's audit workbook programmatically from `test_slate_300.csv`.

### Strict Syndicate Staking & Odds Governance:
1. **Flat 1.0 Unit per Unique Qualified Bet**:
   - Zero compounding. Zero multi-unit overlaps.
   - Distinct independent event-space markets: Double Chance (Option C de-duplicated single ticket), Totals (Over/Under 2.5), Both Teams to Score (BTTS).
   - If a single fixture independently qualifies across all three streams, exactly three independent 1.0 unit flat tickets are placed (total fixture stake = 3.0 units).
   - The arbitrary $\le 2.0u$ match exposure cap is removed.
2. **Policy A Institutional Minimum Odds Floor (`Odds >= 1.50`, Target `1.60+`)**:
   - Zero bets below 1.50 across all streams. Micro-odds heavy favorites ($1.10\text{--}1.25$) are strictly logged as `PASS` (0 stake, 0 PnL).

---

## 🏷️ Operational Decision Card Hierarchy

When evaluating any upcoming slate, the model outputs three clear tiers:

* 🟢 **GRADE A+ (TIER 1 DUAL CONSENSUS):** Both Physics ($\text{EV} \ge 10\%$) and Neural Net ($\text{EV} \ge 5\%$) agree on high odds ($\ge 2.00$). **Action: BET 1.0 UNIT FLAT.**
* 🟡 **GRADE B (TIER 2 WATCHLIST / LEAN):** Physics edge present, but Neural Net confidence is borderline. **Action: PASS OR REDUCED 0.25u STAKE.**
* 🔴 **GRADE C (REJECT / NO BET):** 1X2 market, negative EV, low odds $<1.80$, toxic odds swing, or model conflict. **Action: NO BET (PASS).**

---

## 📋 Copy-and-Paste Starter Prompts for New Chats

### 🟢 Prompt 1: Checking Scraping Progress & Historical Data State
*(Use this while building/healing the historical dataset)*

> *"Hey Antigravity, let's check the current state of our soccer historical dataset in `sports/soccer/data/soccer_historical.csv` and `soccer_historical_state.json`. How many valid matches do we currently have across the top leagues, what percentage of odds are fully populated, and do we need to run any healing or missing-league rescrapes?"*

---

### 🔵 Prompt 2: Running the High-Odds Dual-Consensus Predictor (Brazil / Secondary Tiers)
*(Use this to generate the daily betting action card)*

> *"Hey Antigravity, let's run our Two-Stage Soccer Quant Engine (`predict_brazil_slate.py`) on our latest upcoming fixtures. Apply our 5-Gate Dual Consensus filter (Odds >= 1.80, Physics EV >= 10%, Neural Net EV >= 5% on BTTS No and Under 2.5), screen out 1X2 markets and toxic odds shifts, and output our Grade A+ Tier 1 betting selections."*

---

### 🟡 Prompt 3: Transitioning to the Global Master Predictor
*(Use this when the historical dataset is fully scraped and healed)*

> *"Hey Antigravity, our global historical soccer dataset has completed crawling. Let's initialize our cross-league quant models across our 60–80 whitelisted professional leagues. Let's profile league scoring regimes (Grinder vs. Chaos Ball), train our Two-Stage Dixon-Coles + MLP Alpha Classifiers, and wire up `betting_audit_ledger.csv` for automated tracking."*

---

### 🟣 Prompt 4: Retrospective Audit & Scorecard Review
*(Use this once 30–40 bets have settled in the audit ledger)*

> *"Hey Antigravity, let's review the settled bets in `sports/soccer/data/betting_audit_ledger.csv`. Display our Model Scorecard, analyze our strike rate and ROI across Under 2.5 and BTTS No high-odds picks, and check whether our 5-gate filter is maintaining its out-of-sample edge without slippage."*

---

### 🔴 Prompt 5: Outlier Game Post-Mortem & Integrity Review
*(Use this when a high-conviction play failed under unusual circumstances)*

> *"Hey Antigravity, look at the settled bet for [Matchup] on [Date]. The model had Tier-1 consensus, but the match failed. Let's inspect the box score and odds movement: Did the line suffer an extreme pre-match shift (toxicity), was there an early red card/penalty shock, or did our underlying expected goals projection miss a tactical shift?"*

---

## 🗂️ File Directory & Storage Map

* **`data/soccer_historical.csv`**: Master historical match & odds database (580k+ rows, continuously scraped and concurrently healed).
* **`data/soccer_historical_state.json`**: Real-time crawling checkpoint state (2,084 catalogued competitions).
* **`data/competitions_catalog.json`**: Verified global competition dictionary with parent URLs.
* **`data/competitions_catalog.csv`**: CSV mirror of competition catalog.
* **`data/competition list.csv`**: Legacy competition mapping.
* **`data/soccer_upcoming.csv`**: Daily scraped upcoming fixtures and closing lines.
* **`templates/template_league_season_audit_300_matches.xlsx`**: Canonical 300-match reference audit template.
* **`templates/template_league_season_audit_300_matches_blank.xlsx`**: Blank starter audit template with 26 headers & formulas.
* **`templates/README.md`**: Template data dictionary and schema specification.
* **`engine/`**: Reusable production engine (`dixon_coles_mle.py`, `data_sanitizer.py`, `clean_walkforward_auditor.py`, `scoreline_harmonizer.py`, `probability_gates.py`, `visualizer_builder.py`, `universal_tracker.py`, `workbook_standardizer.py`, `verify_codebase_integrity.py`).
* **`reports/README.md`**: Global Master Reports Hub (verified zero-snooping ground truth).
* **`reports/clean_audit_summary.json`**: Machine-verified 6-league clean audit metrics & calibration vs. market.
* **`reports/global_syndicate_interactive_equity_visualizer.html`**: Master 6-League Clean Interleaved Dual Visualizer.
* **`scripts/soccer_historical.py`**: Hardened OddsPortal historical scraper (expanded OU bookmaker extraction, active-tab DOM verification, scrape-time overround validation).
* **`scripts/heal_corrupt_odds.py`** & **`heal_corrupt_odds.bat`**: Concurrent-safe corrupt-odds healing engine (runs safely alongside `soccer_historical.py`).
* **`scripts/rescrape_missing_odds.py`**: Targeted missing-odds & `--mode corrupt-odds` healing engine.
* **`scripts/heal_all_european_competitions.py`**: European continental master healer.
* **`archive/scratch/`**: Non-destructive archive of 95 exploratory/scratch research scripts.
