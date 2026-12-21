# 📋 Canonical League Season Audit Excel Template: Data Dictionary & Specification

This directory houses the **Single Source of Truth (SSOT) Master Excel Audit Templates** governing all competition backtests, model audits, and production scorecards across the global soccer syndicate.

---

## 📥 Downloadable Master Templates

1. **Populated Reference Template (300 Matches)**:
   - File: [`template_league_season_audit_300_matches.xlsx`](file:///d:/Project/Desk/sports/soccer/templates/template_league_season_audit_300_matches.xlsx)
   - Size: `619.6 KB`
   - Purpose: Complete, fully styled reference workbook populated with 300 out-of-sample matches, 26-column Scoreline Matrix, and 3,598 rows of Dixon-Coles 6x6 Full-Time and Half-Time copula matrices with target hits highlighted in emerald (`#86EFAC`).

2. **Clean Blank Starter Template (Header-Only & Formulas)**:
   - File: [`template_league_season_audit_300_matches_blank.xlsx`](file:///d:/Project/Desk/sports/soccer/templates/template_league_season_audit_300_matches_blank.xlsx)
   - Size: `512.8 KB`
   - Purpose: Clean starting template with all 26 standardized column headers, column widths, number formatting, header styles, and active cumulative PnL formulas (`=Z{r-1}+SUM(W{r}:Y{r})`), ready for direct population on any new league.

3. **Automated Generation Engine**:
   - Generator: [`sports/soccer/engine/workbook_standardizer.py`](file:///d:/Project/Desk/sports/soccer/engine/workbook_standardizer.py)
   - Generates this exact structure programmatically for any competition from `test_slate_300.csv` and trained model outputs.

---

## 📊 Sheet 1 Specification: `Scoreline Matrix & Totals` (26 Columns)

| Col # | Header Name | Type | Format / Style | Description |
| :---: | :--- | :---: | :---: | :--- |
| **A (1)** | `Match #` | Int | Centered `0` | Sequential match index ($1 \dots 300$). |
| **B (2)** | `Date` | Date | `YYYY-MM-DD` | Kickoff date in UTC/local time. |
| **C (3)** | `Home Team` | String | Left-aligned | Name of the home club. |
| **D (4)** | `Away Team` | String | Left-aligned | Name of the away club. |
| **E (5)** | `Exp xG H (λH)` | Float | `0.00` | Model expected goals for Home team ($\lambda_H$). |
| **F (6)** | `Exp xG A (λA)` | Float | `0.00` | Model expected goals for Away team ($\lambda_A$). |
| **G (7)** | `Attack Threat Balance Bar` | String | Centered | Text/Unicode balance bar indicating relative attacking threat (e.g. `◄ 58% [██████|░░░░] 42% ►`). |
| **H (8)** | `Most Likely Score` | String | Centered Bold | Mode of the 2D IPFP harmonized scoreline distribution (e.g. `2-1`). |
| **I (9)** | `Actual Score` | String | Centered Bold, Fill `#FFF8DC` (Cornsilk) | Verified actual final scoreline (e.g. `2-0`). |
| **J (10)** | `Over 2.5 Prob %` | Float | `0.0%` | Model probability of Over 2.5 goals. |
| **K (11)** | `Under 2.5 Prob %` | Float | `0.0%` | Model probability of Under 2.5 goals ($1 - P_{\text{Over}}$). |
| **L (12)** | `BTTS Yes Prob %` | Float | `0.0%` | Model probability of Both Teams To Score (Yes). |
| **M (13)** | `P(DC 1X)` | Float | `0.0%` | Model probability of Double Chance 1X ($P_{\text{Home}} + P_{\text{Draw}}$). |
| **N (14)** | `P(DC X2)` | Float | `0.0%` | Model probability of Double Chance X2 ($P_{\text{Away}} + P_{\text{Draw}}$). |
| **O (15)** | `Odds 1X` | Float | `0.00` | Closing bookmaker odds for Double Chance 1X. |
| **P (16)** | `Odds X2` | Float | `0.00` | Closing bookmaker odds for Double Chance X2. |
| **Q (17)** | `Option A Bet` | String | Centered | Sniper tier selection (Odds $\ge 1.60$, $P \ge 0.55$, EV $\ge 12\%$, Law 8 scoreline filter) or `PASS`. |
| **R (18)** | `Option B Bet` | String | Centered | Balanced tier selection (Odds $\ge 1.50$, $P \ge 0.50$, EV $\ge 8\%$) or `PASS`. |
| **S (19)** | `Option C Bet` | String | Centered | Grand Double Chance consensus bet (De-duplicated 1.0u ticket) or `PASS`. |
| **T (20)** | `Option A Result` | String | Centered | `WON`, `LOST`, or `PASS`. |
| **U (21)** | `Option B Result` | String | Centered | `WON`, `LOST`, or `PASS`. |
| **V (22)** | `Option C Result` | String | Centered | `WON`, `LOST`, or `PASS`. |
| **W (23)** | `Option A PnL` | Float | `+0.00` / `-0.00` | Net profit in flat units ($1.0 \times (\text{Odds} - 1)$ on win, $-1.00$ on loss, $0.00$ on pass). |
| **X (24)** | `Option B PnL` | Float | `+0.00` / `-0.00` | Net profit in flat units for Option B. |
| **Y (25)** | `Option C PnL` | Float | `+0.00` / `-0.00` | Net profit in flat units for Option C. |
| **Z (26)** | `Cumulative PnL` | Formula | `+0.00` / `-0.00` | Running cumulative portfolio PnL across the 300-match sequence. |

---

## 📈 Sheet 2 Specification: `Dixon Coles Matrix` (3,598 Rows)

Each of the 300 matches occupies exactly **12 consecutive rows** (total: $300 \times 12 - 2 = 3,598$ rows):
1. **Row 1 (Header)**: Merged cells `A:Q` styled with dark navy fill (`#0F172A`), sky blue text (`#38BDF8`), bold 11pt:
   `⚽ Match #N | HomeTeam vs AwayTeam (YYYY-MM-DD) — Actual FT: X-Y 🎯 | Actual HT: A-B 🎯`
2. **Rows 2 to 9 (Dual 6x6 Probability Grids)**:
   - **Columns A to H**: **Full-Time Copula Matrix** (Goals 0 to 5+ Home vs Goals 0 to 5+ Away).
     - Column Headers: `FT H\A`, `0`, `1`, `2`, `3`, `4`, `5+`, `Row Sum`.
     - Target Hit: Cell matching the actual full-time scoreline is highlighted in vibrant emerald (`#86EFAC`) with bold dark green text.
   - **Column I**: Empty divider column.
   - **Columns J to Q**: **Half-Time Copula Matrix** (Goals 0 to 5+ Home vs Goals 0 to 5+ Away at HT).
     - Column Headers: `HT H\A`, `0`, `1`, `2`, `3`, `4`, `5+`, `Row Sum`.
     - Target Hit: Cell matching the actual half-time scoreline is highlighted in vibrant emerald (`#86EFAC`).
3. **Row 10 (Column Sums)**: Marginal sums for FT and HT goal totals.
4. **Rows 11 to 12**: Clean blank spacing between consecutive match matrices.

---

## ⚖️ Syndicate Staking & Governance Rules

1. **Strict Flat 1.0 Unit Policy per Unique Qualified Bet**:
   - Zero compounding. Zero multi-unit overlaps.
   - Option A, Option B, and Option C Double Chance picks stake exactly 1.0u flat on the de-duplicated ticket.
   - Totals (Over/Under 2.5) and Both Teams to Score (BTTS) are distinct, independent event-space markets. When qualified, each receives an independent flat 1.0u ticket.
   - The arbitrary $\le 2.0u$ match exposure cap is removed. Total match exposure is strictly governed by the number of independent markets clearing their respective mathematical edge and probability floor gates.
2. **Policy A Institutional Minimum Odds Floor (`Odds >= 1.50`, Target `1.60+`)**:
   - Zero bets below 1.50 across all streams. Micro-odds heavy favorites ($1.10\text{--}1.25$) are strictly logged as `PASS` (0 stake, 0 PnL).
