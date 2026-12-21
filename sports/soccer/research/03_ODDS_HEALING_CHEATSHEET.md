# 🩺 Soccer Odds Healing & Audit Cheatsheet

> ***"Never guess the health of your dataset. Audit first, heal concurrently with zero data loss, retry skips, and merge atomically."***

For the full plain-English operations manual covering the entire project, see [`sports/soccer/OPERATIONS_AND_COMMANDS_GUIDE.md`](file:///d:/Project/Desk/sports/soccer/OPERATIONS_AND_COMMANDS_GUIDE.md).

---

## ⚡ The Easiest Way (Zero-Memory Control Center)

Double-click **[`sports/soccer/heal_corrupt_odds.bat`](file:///d:/Project/Desk/sports/soccer/heal_corrupt_odds.bat)** or run:

```powershell
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --menu
```

This opens the 5-option Control Center:
```text
  [1] START / RESUME Healing   (Safe while main scraper is running; picks up where you left off)
  [2] RETRY Skipped Matches    (Gently retries only matches that timed out earlier)
  [3] CHECK Progress & Health  (Refresh live stats without scraping)
  [4] MERGE into Master CSV    (Run ONLY when main scraper is stopped; auto-backups first)
  [5] Exit
```

- **Interactive Workers (`1–20` tabs)**: Options `[1]` and `[2]` prompt directly in the terminal for how many concurrent browser tabs to launch.
- **Pause anytime**: Press `Ctrl + C`. Flushes O(1) WAL every 10 matches and full atomic CSV + JSON + `.bak` checkpoints every **50 matches** (and on exit).
- **Partial (`None OU/BTTS`) Auto-Retry**: Option `[1]` auto-retries once inline if both `OU25` and `BTTS` time out; Option `[2]` automatically retries **both** `⚪ Skipped` AND `🟡 Partial (None OU/BTTS)` rows.
- **Daily Rolling Sync**: Use **[`sports/soccer/sync_latest_matches.bat`](file:///d:/Project/Desk/sports/soccer/sync_latest_matches.bat)** (or `5_SYNC_LATEST_MATCHES.bat` on the OptiPlex) to keep `soccer_historical.csv` fresh via global date feeds (`1–30` days) or current-season `/results/` catch-up.

---

## 📋 Copy-Paste Commands (`heal_corrupt_odds.py`)

### 1. Start or Resume Full Healing (All Legacy Rows, All Markets)
```powershell
# Default (4 tabs — safe while soccer_historical.py is running):
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py

# Gentler (3 tabs — lowest timeout/skip rate while main scraper runs):
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --workers 3

# Faster (6–8 tabs — use ONLY when main scraper is stopped):
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --workers 8
```

### 2. Check Live Progress & Skip Reasons (No Scraping)
```powershell
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --status
```

### 3. Full Database Corruption & Duplicate Audit (No Scraping)
```powershell
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --audit
```

### 4. Retry ONLY Previously Skipped / Timed-Out Matches
```powershell
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --retry-skipped --workers 3
```

### 5. Merge Healed Patches into Master CSV (Main Scraper MUST Be Stopped)
```powershell
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --merge
```
*(Automatically refuses if `soccer_historical.py` is active, creates `soccer_historical.csv.bak_pre_corrupt_merge`, applies healed rows, nulls confirmed-unrecoverable corrupt cells, and deduplicates.)*

### 6. Targeted Filters (Optional)
```powershell
# Only the 55 Green Tier marquee leagues:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --green-only --workers 4

# Only matches from 2018 onwards:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --min-year 2018 --workers 4

# Single league:
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --country england --competition "premier league" --workers 4
```

---

## 🎛️ Complete Flag Reference (`heal_corrupt_odds.py`)

| Flag | Default | What It Does |
| :--- | :---: | :--- |
| `--menu` | Off | Opens the simple 5-option interactive Control Center. |
| `--mode all` | **Default** | Re-verifies **100% of rows** across all markets, **including all `[Landing Fallback]` rows** (4-tier priority: Green Corrupt -> Green All -> Other Corrupt -> All Legacy, newest years first). |
| `--mode fallback` | — | Re-scrapes **ONLY `[Landing Fallback]` & missing-market rows** (missing 1X2, OU2.5, or BTTS caused by throttling/timeouts). |
| `--mode full-ou` | — | Re-scrapes all legacy Over/Under 2.5 rows + all corrupt rows. |
| `--mode corrupt` | — | Re-scrapes only blatant mathematical anomalies (`~126k` rows). |
| `--workers N` | `4` | Number of concurrent browser tabs (`3–4` while main scraper runs; `6–8` when stopped). |
| `--status` | Off | Prints live progress, patch count, skip reasons, and scraper lock status. |
| `--audit` | Off | Prints full corruption & duplicate census across `soccer_historical.csv`. |
| `--retry-skipped` | Off | Re-queues ONLY previously skipped/unrecoverable URLs for a gentle retry. |
| `--merge` | Off | Atomically merges patches into `soccer_historical.csv` (requires scraper idle). |
| `--green-only` | Off | Restricts healing strictly to the 55 Green Tier marquee competitions. |
| `--min-year YYYY` | None | Only heals matches from year `>= YYYY`. |
| `--country "NAME"` | None | Case-insensitive substring filter on Country. |
| `--competition "NAME"` | None | Case-insensitive substring filter on Competition. |
| `--limit N` | None | Stops after checking `N` matches. |
| `--headed` | Off | Shows the Chromium browser window (useful for debugging). |

---

## 🗂️ Legacy Missing-Odds Tool (Archived)

The older `rescrape_missing_odds.py` script has been archived to `sports/soccer/scripts/archive/rescrape_missing_odds.py`. For all database healing, partial-market recovery, and corrupt-odds repair, always use **`heal_corrupt_odds.py` / `heal_corrupt_odds.bat`** above.
