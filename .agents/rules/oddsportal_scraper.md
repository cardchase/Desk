# OddsPortal Scraper Engineering Rules

When working on the OddsPortal scraper (`odds_portal_historical.py`, `BaseNode`, or any batch runners), you MUST adhere to these hard-learned rules to prevent breaking the ETL pipeline:

### 1. React DOM Hydration (The "Jiggle")
OddsPortal is a heavily obfuscated React SPA. Simply waiting for network requests is not enough. If the DOM stalls while polling for odds, you MUST use "Jiggle Physics" — programmatically clicking an adjacent sub-tab (like "1st Half") and then immediately clicking back to the target tab (like "Full Time") to force React to re-render the market table.

### 2. Accordion Expansion Safety
When expanding markets like Over/Under, strictly target `[data-testid="over-under-collapsed-row"]`. NEVER use broad selectors like `.cursor-pointer`, as this will accidentally click and close accordions that OddsPortal has already opened, resulting in zero extracted odds.

### 3. Micro-Timeouts for Historical Data
Historical matches frequently lack granular markets (e.g., 2010 matches may not have "2nd Half" odds). You must keep Playwright `wait_for()` timeouts for sub-tabs extremely short (e.g., `2500ms`). If you use long timeouts (like 25 seconds), the headless browsers will sleep indefinitely on missing tabs, causing CPU utilization to plummet and the scrape to freeze.

### 4. Hardcore Ad-Blocking
OddsPortal aggressively spawns hidden pop-under tabs for casinos (e.g., n1-bet). You must maintain a `context.on("page")` event listener that immediately inspects all new tabs. If the URL does not contain `oddsportal.com/football`, the tab must be forcefully and instantly closed before it loads.

### 5. Cross-Season State Isolation
When iterating backward through historical seasons, pagination states (like counting how many pages are fully scraped) MUST be completely reset to `0` at the start of every new season. Failing to isolate this state will cause the scraper to skip older seasons if a newer season was already completed.

### 6. Terminal Telemetry & Timestamps
Because the nodes run asynchronously in background ThreadPools or Pools, `sys.stdout` logging is easily lost. The root runner (e.g., `run_batch_scraping.py`) must explicitly configure `logging.basicConfig` pointing to `sys.stdout`. Furthermore, the base logger (`BaseNode.log`) must explicitly generate and inject its own `[{timestamp}]` tag into the string, as the background multiprocessing can strip standard log formats.

### 7. Dual-Resolution Catalog & State Fallbacks
Scrapers extracting competition URLs (`extract_competition_links`) MUST first scan active candidate files in `sports/soccer/data/` (`competitions_catalog.json`, `competitions_catalog.csv`, `competition list.csv`) and automatically fall back to `sports/soccer/data/archive/`. Never trigger a 45-second live web crawl fallback when local catalog files exist on disk.

### 8. Atomic CSV Flushes & Background Scraper Protection
Background workers (PIDs tracked via `tasklist`) may be actively hydrating `soccer_historical.csv` and `soccer_historical_state.json`. Never delete, lock, or overwrite central files non-atomically. Always write to `.tmp` files first and use atomic file replacement (`os.replace`) or flush through intermediate patch files (`soccer_historical_healed_patches.csv` or `soccer_historical_corrupt_healed_patches.csv`).

### 9. Mandatory Expanded Over/Under Extraction & Active-Tab DOM Verification
Never extract Over/Under odds from collapsed accordion summary headers (which contain aggregate average/best odds and produce negative-vig arbitrage corruption). Always expand each target line (prioritizing `2.5`) and extract from an active single-bookmaker row (`Bet365` priority, skipping `Average` / `Highest` summary rows). For `BTTS`, `Double Chance`, and `Draw No Bet`, explicitly verify the active tab / column header labels in the DOM (`Yes`/`No`, `1X`/`12`/`X2`, exact column count) before extracting odds so slow tab switches never cause cross-market bleed (`BTTS == DNB` or `BTTS == 1X2`).

### 10. Hard Scrape-Time Overround Sanity Validation & Concurrent Healing
Every scraped match row MUST pass `validate_and_sanitize_odds()` before disk persistence:
- 2-way markets (`OU`, `BTTS`, `DNB`): overround strictly in `[1.0%, 18.0%]`, zero cross-market equality (`BTTS != DNB`, `BTTS != 1X2`), FT `BTTS <= 6.50`.
- 3-way `1X2`: overround strictly in `[1.0%, 22.0%]`.
- 3-way `Double Chance`: `sum(1/odds)` strictly in `[2.01, 2.38]`.
To heal legacy corrupted rows concurrently while `soccer_historical.py` is running, use `sports/soccer/scripts/heal_corrupt_odds.py` (writes strictly to `soccer_historical_corrupt_healed_patches.csv`; run `--merge` only when `soccer_historical.py` is idle).
