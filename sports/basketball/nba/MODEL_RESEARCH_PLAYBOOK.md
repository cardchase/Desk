# 📘 NBA Model Research Playbook & Prompt Cheatsheet

> **The Human + AI Quant Collaboration Guide**  
> *Use this document whenever starting a new chat in Antigravity to instantly restore full context, maintain research discipline, and guide model improvement.*

---

## 🧭 Why This Document Exists

When you click **`+` (New Chat)** in the Antigravity IDE, the previous conversation window is cleared. 

To ensure **zero context is ever lost**, this playbook acts as the permanent bridge. Any time you start a fresh chat, you can copy-paste one of the starter prompts below. The AI will immediately recognize the exact architecture, file paths, philosophy, and current model status.

---

## 🏛️ The Core Philosophy: "Flight Recorder vs. Engineering Team"

1. **The Python Code is the "Flight Recorder"**:
   * Scripts like `settle_bets.py` and `nba_master_predictor.py` dispassionately log the truth: predictions, units, actual scores, win/loss, projection errors, and Closing Line Value (CLV%).
   * The code **does not autonomously rewrite itself**—autonomous self-modification causes dangerous overfitting to short-term variance.

2. **You & Antigravity are the "Engineering Team"**:
   * **You (The Domain Expert):** Provide human sanity checks, spot schedule friction, question counterintuitive recommendations, and define risk appetite.
   * **Antigravity (The Quant Engineer):** Provides statistical modeling, joint covariance theory, backtesting rigor, and automated code implementation.

3. **The 20–25 Game Sample Size Rule (Anti-Knee-Jerk Guardrail)**:
   * **Never tweak the model based on 1 or 2 bad games.** One blowout or cold shooting night is aleatory noise (random variance).
   * **Always wait until at least 20–25 bets have settled** in `data/betting_audit_ledger.csv` before performing a statistical retrospective.

---

## 📋 Copy-and-Paste Starter Prompts for New Chats

Whenever you start a fresh conversation, simply copy and paste the prompt that matches your current goal:

### 🟢 Prompt 1: The Retrospective Review & Loss Pattern Analysis
*(Use this every 1–2 weeks once 15–25 bets have settled)*

> *"Hey Antigravity, let's review the settled bets in `sports/basketball/nba/data/betting_audit_ledger.csv`. Run `settle_bets.py`, display our current Model Version Scorecard, and let's analyze the diagnostic flags (`BLOWOUT`, `NEGATIVE_CLV`, `HIGH_PROJ_ERROR`). What systematic patterns are appearing in our losses, and where is our edge strongest?"*

---

### 🟡 Prompt 2: The Daily Pre-Betting Sanity Check
*(Use this at night when running predictions for the next day's slate)*

> *"Hey Antigravity, I'm about to run tomorrow's NBA betting card. Let's run `run_nba_predictions.py`, check the generated Actionable Checklist in `data/actionable_betting_checklist.csv`, and do a human sanity check on the picks. Please look out for any subtle schedule traps, rest discrepancies, or conflicting game scripts before I place any bets."*

---

### 🟣 Prompt 3: Proposing & Backtesting a Model Tweak
*(Use this when you have an idea to improve the model)*

> *"Hey Antigravity, based on our audit ledger data, I want to test a hypothesis to improve the predictor: [e.g. increase the penalty on road back-to-backs / adjust first-half totals]. Let's run a strict out-of-sample backtest on `nba_historical.csv` strictly before [Date], compare the new metrics against the baseline, and if it shows true statistical edge without overfitting, let's bump the model version to v5.2."*

---

### 🔴 Prompt 4: Investigating a Specific Bad Miss (Game Post-Mortem)
*(Use this when a specific high-confidence pick failed unusually hard)*

> *"Hey Antigravity, look at the settled bet for [Insert Matchup, e.g. Atlanta @ New Orleans] on [Date] in `betting_audit_ledger.csv`. The model missed by [X] points. Let's pull the actual box score and quarter progression from `nba_historical.csv` and do a post-mortem: Was this an unpreventable blowout/shooting anomaly, or did the model miss an underlying structural matchup factor?"*

---

## 🏷️ Audit Ledger Diagnostic Flag Cheat-Sheet

When reviewing `data/betting_audit_ledger.csv`, each settled bet carries automated telemetry:

| Diagnostic Flag | What It Means | What Action to Take |
| :--- | :--- | :--- |
| **`BEAT_CLV_+X.X%`** | You beat the sportsbook closing line! (Odds were higher when you bet than at tip-off). | **Great process.** Long-term mathematical profitability is confirmed, regardless of win/loss. |
| **`NEGATIVE_CLV_-X.X%`** | Market odds moved against you before tip-off. | Check if late injury news broke or if the scrape was placed too early. |
| **`BLOWOUT_MARGIN_>18`** | Game was decided by $\ge 18$ points (pace collapsed in Q4 garbage time). | Full-game total overs often fail in blowouts. Check if underdog rest was a factor. |
| **`HIGH_PROJ_ERROR`** | Model projected score was off by $\ge 16$ points from actual. | Investigate extreme shooting variance (e.g. team shot 20% from three-point range). |
| **`[JOINT COVARIANCE]`** | Conflicting script neutralized (e.g. Q1 Under prevented from conflicting with FT Over). | Guardrail succeeded: Bankroll saved from self-cannibalization. |

---

## 🗂️ File & Architecture Quick Reference

* **`sports/basketball/nba/scripts/run_nba_predictions.py`**: Daily interactive launcher (scrapes, predicts, syncs).
* **`sports/basketball/nba/scripts/nba_master_predictor.py`**: Core ML engine (`v5.1_joint_covariance` + SHA-256 fingerprint).
* **`sports/basketball/nba/scripts/settle_bets.py`**: Settlement engine, CLV calculator, and scorecard generator.
* **`sports/basketball/nba/scripts/update_nba_history.py`**: OddsPortal scraper that appends finished matches and auto-calls `settle_bets.py`.
* **`sports/basketball/nba/data/betting_audit_ledger.csv`**: **The immutable flight recorder.** Never gets overwritten.
* **`sports/basketball/nba/data/actionable_betting_checklist.csv`**: The daily top executive picks ready for bet placement.

