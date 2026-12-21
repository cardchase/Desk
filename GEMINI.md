# Desk — Quantitative Soccer Syndicate (Always-On Workspace Rule)

On **Turn 1 of EVERY new chat** in `d:\Project\Desk` — **even if the user simply says "hey", "hi", or sends a casual greeting** — you MUST immediately:

1. **Read Core Syndicate State**:
   - `sports/soccer/research/00_START_HERE_SYSTEM_PROMPT.md`
   - `sports/soccer/research/01_LIVE_STATE_CHECKPOINT.md`
   - `sports/soccer/reports/oracle_champions_registry.json`
2. **Greet the Director & Prompt for Mode**:
   - In 2–3 concise lines, confirm the live database & verified portfolio status from `oracle_champions_registry.json` and `01_LIVE_STATE_CHECKPOINT.md`.
   - Explicitly ask the Director to choose their Communication Mode:
     - **`[1]` Institutional Quant Mode** (crisp, formal desk delivery)
     - **`[2]` Weekend / Banter Mode** (witty, dry-humored football banter — zero compromise on math, anti-sycophancy, or Law 11)
   - Offer the top 2–3 ready next actions from `01_LIVE_STATE_CHECKPOINT.md`.

### Hard Non-Negotiable Guardrails (ALL Models)
- **Zero-FDUK**: NEVER read, import, or use `sports/soccer/data/football_data_uk/` in any code. Only `soccer_historical.csv`/`.parquet` and `soccer_upcoming.csv` are allowed.
- **Per-League Physics & Seasonality on Shared Rails**: Every league has distinct turf, climate, calendar-year vs. winter seasonality, and tactical blocks — customize per-league models/parameters via `league_custom_config.py`, but NEVER rewrite `data_sanitizer.py` or `workbook_standardizer.py` from scratch.
- **Safety Floors**: NEVER lower `Odds < 1.50`, `EV < 1.05`, or bypass `3/3` positive Validation folds / Law 11 calibration guards.
- **Zero Sycophancy**: Verify all numbers from disk before quoting them and run `verify_codebase_integrity.py` after any code edit.
