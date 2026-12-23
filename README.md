# Dual-Market AI Investment Research & Risk Copilot (POC, US-first)

Decision-support research & risk copilot for US equities: deterministic Python
engines own every number (ratios, accounting identity checks, technicals, risk,
operating trends and valuation scenarios), LLM agents (via Google AI Studio or OpenRouter) interpret the structured evidence, and a
deterministic auditor verifies every figure in the final memo against the
computed payload.

> Research and risk diagnostics only. No order execution, no regulated
> investment advice, no custom ML training. Prediction calls are directional
> expectations recorded for research evaluation, not buy/sell advice.

## Status

US-only POC (Phases 0–5 plus the autonomous virtual paper-trading loop,
memory/calibration feedback loop, indexed case store and custom HUD). Bundled
SEC EDGAR / price / 8-K fixtures let the full pipeline, golden replay, prediction
loop and dashboard run offline with a deterministic stub LLM — **no API key or
network access needed for tests or the demo**.

| Phase | Scope | State |
|---|---|---|
| 0 | Scaffold, settings, Pydantic schemas, OpenRouter client + stub mode | done |
| 1 | Deterministic engines: ratios/accounting checks, technicals, risk/sizing | done |
| 2 | EDGAR / XBRL ingestion, tag map, yfinance + CSV prices, news aggregator, golden fixtures | done |
| 3 | LangGraph workers → optional bull/bear debate → CIO → deterministic auditor | done (stub and live Gemini path verified) |
| 4 | Prediction contract, runner CLI, SQLite log, scoring/baselines/CI, event triggers | done |
| 5 | Golden replay scorecard, Streamlit UI, README | done |
| 6 | As-of-safe memory, deterministic post-mortems, calibration gates, indexed case store | done |
| 7 | Autonomous daily/weekly virtual paper loop, reports, custom HUD | done (paper only) |

Known gaps before calling it production-ready: peer coverage is a curated
operating comparison, not a sector taxonomy; earnings transcripts, company
guidance extraction and segment-level history are not implemented; the DCF has
no point-in-time diluted share count and therefore reports enterprise value
only. `yfinance` is a free, unofficial, possibly delayed placeholder for a
licensed market-data feed. Memory currently covers indexed as-of resolved-case
statistics/recent cases and digest lineage; feature-snapshot analog retrieval
and full-text memory are deferred.

## Quick start (WSL)

The canonical repo lives in the native WSL filesystem at `~/trading` (avoid
running it from `/mnt/c`). Python 3.11+ is required (built with 3.12).

```bash
cd ~/trading
python3 -m venv .venv          # or: uv venv
source .venv/bin/activate
pip install -e ".[dev]"        # or: uv pip install -e ".[dev]"
```

Everything below works offline with the bundled fixtures:

```bash
pytest                         # 280 tests, no API keys needed (addopts is already -q)
ruff check src tests scripts
mypy src

# Golden point-in-time replay scorecard (exit 0 = targets met, 1 = missed, 2 = bad input)
python -m copilot.eval.golden_runner --cases data/golden_cases.json

# Prediction loop on fixtures + stub LLM (use a scratch DB so demo data stays separate)
python -m copilot.predict.runner --mode weekly  --offline --db data/demo.sqlite
python -m copilot.predict.runner --mode event   --offline --db data/demo.sqlite
python -m copilot.predict.runner --mode resolve --offline --db data/demo.sqlite

# Queue any older discovery_ideas rows as series='discovery' predictions (idempotent)
python -m copilot.predict.discovery --backfill --offline

# Move stub/demo rows out of the live DB into data/demo.sqlite (dry run by default)
python scripts/split_demo_data.py --apply

# Daily outcome resolver + post-mortems + memory-case sync + scorecards on the live DB
# (scheduled Mon-Fri 23:45)
bash scripts/daily_resolve.sh

# Memory maintenance: backfill reviews/case cards and print a digest for one ticker
python -m copilot.predict.memory --backfill-reviews
python -m copilot.predict.memory --show NVDA --as-of 2026-12-22

# Autonomous post-close paper-trading research loop (virtual only; fixed 161-name pool)
# Live: bash scripts/daily_loop.sh   (requires market data after the US close)
# Scratch smoke test with fixtures + stub LLM (never against the live DB):
bash scripts/daily_loop.sh --offline --db data/scratch_loop.sqlite --as-of 2026-12-18 --report-dir data/scratch_reports

# Streamlit dashboard (sidebar has a one-click "Run offline demo (stub LLM)" button)
streamlit run src/copilot/ui/app.py

# HUD web app (custom HTML HUD on http://localhost:8502)
python -m copilot.ui.web --host 0.0.0.0 --port 8502
```

For live runs, copy `.env.example` to `.env`, replace `SEC_USER_AGENT` with
your contact info, and add at least one model credential: `GEMINI_API_KEY` for
the default `LLM_PROVIDER=google`, or `OPENROUTER_API_KEY` with
`LLM_PROVIDER=openrouter`. Pin the cheap/strong model slugs as needed; optional
extra keys in `GEMINI_API_KEYS` / `OPENROUTER_API_KEYS` enable automatic
rotation. Then drop `--offline` / `--stub-llm` from the runner commands. Live
mode uses SEC EDGAR, Yahoo Finance via `yfinance`, and Google News RSS. Without
an API key (or with `LLM_STUB_MODE=true`) the client automatically falls back to
the deterministic stub.

## Configuration

All settings come from environment variables or `.env` (the full list with
comments is in `.env.example`):

| Setting | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | unset | Required when `LLM_PROVIDER=openrouter` |
| `LLM_PROVIDER` | `google` | `google` (AI Studio) or `openrouter` |
| `GEMINI_API_KEY` | unset | Primary Gemini API key from Google AI Studio |
| `GEMINI_API_KEYS` | unset | Optional extra Gemini keys (comma-separated, other accounts/projects); rotated per request |
| `OPENROUTER_API_KEYS` | unset | Same optional key-pool support for OpenRouter |
| `GEMINI_MODEL_CHEAP` | `gemini-3.5-flash-lite` | Model for research workers |
| `GEMINI_MODEL_STRONG` | `gemini-3.5-flash-lite` | Model for CIO synthesis |
| `LLM_RPM_LIMIT` | `14` | Client-side requests/minute cap per key (`0` disables) |
| `LLM_TPM_LIMIT` | `240000` | Client-side input-tokens/minute cap per key (`0` disables) |
| `LLM_RPD_LIMIT` | `495` | Client-side requests/day cap per key, resets midnight PT (`0` disables) |
| `LLM_RATE_LIMIT_RETRIES` | `8` | HTTP 429 responses one call may ride through (key rotation / `Retry-After`) |
| `LLM_MAX_WAIT_SECONDS` | `90` | Longest client-side wait for an RPM/TPM slot before failing the call |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter-compatible endpoint |
| `OPENROUTER_MODEL_CHEAP` | unset | Model for workers, extraction, routing, news triage, and optional debate |
| `OPENROUTER_MODEL_STRONG` | unset | Model for CIO synthesis |
| `LLM_DENY_DATA_COLLECTION` | `true` | Sends OpenRouter's `provider.data_collection = "deny"` option |
| `LLM_STUB_MODE` | `false` | Forces the deterministic stub LLM (no network) |
| `DEBATE_ENABLED` | `false` | Enables bull/bear debate (extra LLM calls) |
| `SEC_USER_AGENT` | placeholder | Descriptive User-Agent with contact info, required by SEC |
| `DATA_DIR` | `data` | Root for `cache/`, `fixtures/`, `logs/` |
| `DB_PATH` | `data/copilot.sqlite` | SQLite store for predictions, outcomes, research runs |
| `ACCOUNT_EQUITY` | `100000` | Illustrative account equity for risk-sizing arithmetic |
| `RISK_PER_TRADE` | `0.01` | Fraction of equity risked per trade in the sizing example |
| `MAX_POSITION_PCT` | `0.10` | Position cap as a fraction of equity |

## What is implemented

### Deterministic engines (`engines/`)

- **Accounting checks & ratios** — balance-sheet identity
  (`assets = liabilities + parent equity + NCI + temporary equity`, tolerance
  `max(1% of assets, 1)`), cash-flow identity
  (`CFO + CFI + CFF + FX = Δcash`), and FCF consistency (`OCF − capex`).
  Warns on look-ahead (`as_of_date < filed_date`), restatements
  (`detect_restatement`) and missing/derived tags (derived values carry a
  `derived:` prefix). Ratios cover margins, ROE, liquidity, leverage and cash
  conversion; fields that do not exist for a bank (e.g. JPM current assets) stay
  `None` instead of being fabricated.
- **Technicals** — EMA(9/20/50/200), RSI Wilder 14, MACD(12,26,9),
  Bollinger(20,2), ATR Wilder 14, swing highs/lows, weekly resample (`W-FRI`),
  all implemented in-house.
- **Risk** — trailing 252-session annualized volatility, max drawdown, beta vs
  SPY (≥30 aligned observations), historical and parametric 95/99% 1-day VaR,
  ATR-based stops (1.5× default / 2×) and position sizing
  (`min(shares_by_risk, shares_by_cap)`, default 10% cap). Sizing is
  illustrative arithmetic, never an order or recommendation.
- **Operating trends** — revenue, operating income and free-cash-flow growth,
  plus gross and operating margin changes, computed from current and prior
  point-in-time annual SEC statements.
- **Valuation** — editable deterministic DCF assumptions with a sensitivity
  grid. ROIC and CAPM cost of equity / book-weighted illustrative WACC are shown
  with their assumptions. Saved scenarios retain their assumptions and source
  research run. DCF output is enterprise value, not a per-share target.

### Ingestion (`ingest/`)

- **EDGAR provider** — SEC ticker→CIK map with alias support (XOM currently
  resolves financials through CIK 0000034088), companyfacts and submissions,
  annual 10-K/10-K/A facts only, strict point-in-time selection (`filed <=
  as_of`, latest filed wins), 10-Q comparative fallback for instant fields
  (labelled in `raw_tags`), 8-K item classification with a materiality
  heuristic, and full-text search parsing. `offline=True` reads only cached
  fixtures; transient network errors retry and then fall back to stale cache.
- **Market data** — `YFinanceProvider` (live, `auto_adjust=True`) and
  `CSVProvider` (fixtures/tests), both point-in-time truncated at `as_of`.
- **News** — `NewsAggregator` merges SEC 8-K items with RSS headlines, tags
  materiality, and enforces `published_at <= as_of`.
- **Operating peer comparison** — an on-demand curated ticker map loads same-date
  SEC annual filings and compares revenue growth and margins. Missing filings
  remain visible as unavailable.

### Ownership (`ownership/`) — narrow Form 4 / 4/A

- **Fetch & snapshot** — `Form4Provider` reuses the existing `EdgarClient` /
  `EdgarProvider` stack, resolves the raw ownership XML from the filing index
  (preferring the raw file over the rendered XSL path), and enforces
  `acceptance_datetime <= as_of`. Each filing is cached as an immutable envelope
  with ticker, issuer CIK, accession, form, acceptance datetime, source URL,
  retrieval timestamp, SHA-256 and raw XML; offline fixtures replay without
  network access. No third-party SEC parser is required at runtime.
- **Parser** — stdlib-XML parsing for issuer, reporting owners/relationships,
  non-derivative and derivative transactions, amounts, ownership nature and
  footnotes; malformed/missing fields produce explicit warnings and raw values
  are retained alongside normalized numbers.
- **Classification & amendments** — only non-derivative open-market `P`
  (acquired) and `S` (disposed) are signals; grants, option exercises, tax
  withholding, gifts, conversions and derivative rows stay as context and are
  never counted as open-market buys/sells. `resolve_form4_filings` keeps the
  latest accepted `4/A` per issuer + owner + period and marks earlier originals/
  amendments superseded so restatements are not double-counted.
- **Deterministic `insider_v1` metrics** — 90-day open-market buy/sell counts
  and values, net buy value, 30-day cluster buyer count, CEO/CFO buy value,
  latest buy age and buy/sell value ratio, computed point-in-time from accepted
  filings with per-metric provenance and omitted undefined metrics. This module
  is deliberately not yet wired into `EvidencePacket`; evaluate it as research
  before integration.

### Agents & graph (`agents/`, `graph.py`)

`LLMClient` wraps Google AI Studio and OpenRouter (OpenAI-compatible) with retry-on-validation,
JSON/Pydantic enforcement, per-attempt logging (`calls` + JSONL) and the
`data_collection: deny` guardrail. It also enforces a client-side throttle per
API key (RPM/TPM/RPD sliding windows, defaults sized for the Gemini free tier)
and rotates across a key pool (`GEMINI_API_KEYS`, least-recently-used so
parallel workers spread out). HTTP 429s mark that key for cooldown using
`Retry-After` / `retryDelay` (or the rest of the Pacific day for daily-quota
errors) and retry on the next key; the Gemini SDK's hidden retries are disabled
so rotation is deterministic. Pool counters and cooldowns persist to
`data/llm_key_pool.json` (atomic writes under a file lock; only key
fingerprints and masked suffixes, never raw keys), so the HUD, Streamlit app,
CLI batches and scheduled jobs share the same automatic rotation and budget.
Both UIs show the active key, the next key in rotation and the remaining
client-tracked RPM/TPM/RPD budget, refreshed every 10 s (the HUD polls
`/api/llm_budget`). Usage records `key_index` (never the key) for
diagnostics. LangGraph fans out four cheap-model workers
(fundamentals, technicals, risk, news) over the `EvidencePacket`, optionally
runs a bull/bear debate, then a strong-model CIO writes a memo. The
**deterministic auditor** (`agents/auditor.py`) re-checks every structured
claim and prose number (signs, `$`, thousands, `%`, `B/M/K`, word suffixes)
against packet values, rejects ungrounded numbers, invalid/uncited/missing
citations and metadata mismatches, and forces a rewrite when the pass rate is
below 99% (`max_audit_attempts`, default 2). Rejected drafts are stored with
`status=rejected_audit` and never become predictions.

### Prediction loop (`predict/`)

A pre-registered, frozen evaluation contract (no cherry-picking after the fact):

- **Primary series `weekly_primary`** — one call per watchlist name after the
  Friday close (from the `as_of` session close), scored at **5 trading days**
  (primary) and at **1 day** (diagnostic, same call, no extra LLM cost). The
  weekly cadence is pinned to the most recent Friday on/before `as_of`, so an
  ad-hoc deep-analysis click on a Monday–Thursday returns the existing
  same-cycle call instead of recording a second `weekly_primary` prediction.
- **Event series `event`** — a separate call when a high-materiality disclosure
  lands (e.g. 8-K Item 2.02 results), tagged with its trigger news IDs and
  scored at 1 and 5 days. Entry is the first session after publication, or the
  same session if published before the 20:00 UTC close.
- **Daily series `daily_primary`** — the autonomous paper-trading loop's 1-day call
  series. Each session it ranks the fixed pre-registered 161-name pool
  (`DAILY_TRADING_POOL` = 10 watchlist + 151 large caps, version `us-large-cap-161-v1`)
  with the frozen deterministic screener rule `(-abs(score), -score, ticker)`, takes
  the top 25 as the audited call slate (`series="daily_primary"`,
  `horizon_primary_days=1`, no secondary horizon, frozen 1-day deadband) and appends a
  `pool_scans` snapshot with the full ranking/selection/exclusion reasons. Every
  selected slot gets one `call_attempts` row (`recorded`, `duplicate`,
  `rejected_audit`, `rejected_contract`, `missing_price`, `error`); missing or
  audit-rejected calls are logged coverage misses and never backfilled or retried
  (an audit rejection is a deterministic verdict on the draft, not an infrastructure
  fault). After the initial slate finishes, the loop rescans that session's selected
  attempts and retries **only** `error` rows whose stored error is an LLM HTTP `503`,
  sleeping 60 seconds between each retried ticker (`--retry-503-delay`, default 60;
  each ticker is retried at most once per loop invocation). Other errors, contract
  rejections and audit rejections are left untouched; a completed retry replaces its
  `error` attempt row with the final status. Re-running a session is idempotent
  (existing scan + attempts are returned, any remaining 503 rows get another spaced
  retry pass, no duplicate accepted calls). Existing `weekly_primary` history is
  untouched.
- **Discovery series `discovery`** — one call per audited exploratory trade idea
  from a Discovery scan. Discovery scans only **untracked** names: the fixed
  watchlist and any ticker that already has a `weekly_primary` call are excluded
  before screening (custom lists are filtered too, with a scan-note warning), so
  Discovery never duplicates names already in the prediction log. Clicking
  **Deep Analyze** on a discovery idea records its `weekly_primary` call and
  promotes that ticker into the tracked stocks (HUD left rail under **Tracked
  from Discovery**, Streamlit sidebar list), so it stays visible in Today and is
  excluded from future Discovery scans; discovery-only calls never change
  tracked stocks. Live scans use
  a pre-registered universe of 151 liquid US large caps outside the watchlist
  (`UNTRACKED_DISCOVERY_UNIVERSE` in `engines/screener.py`), so Discovery keeps
  surfacing fresh names even after earlier ideas are deep-analyzed into weekly
  calls; offline scans replay the 12 fixture-backed names
  (`FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE`). If every name in the selected
  universe is already tracked the scan reports 0 scanned and proposes nothing
  (an empty report is not a grounding failure). Ideas are logged in `discovery_ideas` and, when the
  deterministic grounding audit passes and price history exists, queued as
  deterministic `pred-<TICKER>-discovery-<entry-session>` predictions with
  `series="discovery"`, the idea's bias/conviction and a frozen 5-day deadband.
  There is no secondary horizon. Discovery calls are scored automatically at
  **5 trading days** and kept separate from weekly/event calls; the scorecard
  slice reports accuracy/Brier/log loss/CI against the same-sample baselines,
  including `momentum_20d`. Re-running a scan for the same ticker/session is
  idempotent (the first frozen call is kept). `python -m copilot.predict.discovery
  --backfill` queues any ideas logged before prediction persistence existed.
- **Labels** `{up, flat, down}` with a volatility-scaled deadband frozen at
  prediction time: `max(floor, 0.25 × trailing-20d daily vol × √h)` (0.25% for
  1d, 0.75% for 5d). Returns are split/dividend-adjusted close-to-close.
  Boundaries are inclusive (`>= deadband` is up).
- **Persistence** — SQLite tables for predictions, outcomes, research runs,
  human report reviews, and saved valuation scenarios; duplicate prediction IDs
  are skipped without an LLM call.
  Every prediction stores ticker, session, series, direction, confidence,
  deadbands, horizons, evidence IDs, payload hash, prompt version, model slugs
  and generation IDs. The deterministic grounding audit is **recomputed** at the
  persistence boundary for research memos and Discovery reports (never trusting a
  stale/tampered `passed` flag); accepted predictions commit atomically with their
  `research_runs` snapshot. SQLite triggers reject `UPDATE`/`DELETE` on append-only
  ledger/audit tables, while `call_attempts` permits only the bounded `error`-row
  retry replacement.
- **What persists from the UI** — every analysis (HUD Analyze, Streamlit
  Analyze, runner CLI or scheduled job) writes a snapshot to `research_runs`
  in `DB_PATH` (default `data/copilot.sqlite`), including drafts rejected by
  the auditor or prediction contract. Only accepted calls add a `predictions`
  row. The **Matching Calls** count and **Predictions & Quality** table in the
  HUD (and Streamlit) count/show those accepted predictions after filters;
  rejected or duplicate attempts stay visible under **Run History**. Both UIs
  read the same SQLite file when pointed at the same `DB_PATH`.
- **Scoring** — six reportable slices in a stable order: `weekly_primary` at
  5d and 1d, `event` at 5d and 1d, `discovery` at 5d, and `daily_primary` at 1d. Each slice reports
  accuracy (3-class), signed accuracy, Brier and log loss using the implied
  3-class distribution, 5-bin calibration, per-ticker accuracy, coverage,
  date-clustered bootstrap 95% CI (2000 resamples, seed 20260101; `<2` dates →
  no CI), and baselines on the identical resolved sample: `always_up`,
  `always_down`, `always_flat`, `class_prior_random` and `momentum_20d`.
- **Runner CLI** — `--mode weekly|event|resolve`, `--as-of`, `--tickers`,
  `--db`, `--offline`, `--stub-llm`, `--debate`, `--event-lookback-days`,
  `--max-audit-attempts`. Weekly/event calls stay manual in the runner CLI
  (they spend LLM budget); the paper loop below runs the weekly watchlist batch
  automatically on the last session of each week.
- **Daily resolver** — `scripts/daily_resolve.sh` runs
  `--mode resolve` on the live DB after the US close: it resolves every closed
  horizon, writes the deterministic post-mortems (`outcome_reviews`),
  materializes missing `memory_cases` cards, and prints the refreshed
  scorecards. It is idempotent, so stale or missing price bars are retried on
  the next run. Output appends to `data/logs/resolver.log`.
  On Windows it is scheduled with Task Scheduler as `TradingCopilotDailyResolve`
  (Mon–Fri 23:45 local, `wsl.exe -d Ubuntu -- bash
  /home/muhammad/trading/scripts/daily_resolve.sh`); the equivalent
  crontab line in WSL is `45 23 * * 1-5 /home/muhammad/trading/scripts/daily_resolve.sh`.
- **Demo vs live data** — stub-LLM offline demos live in `data/demo.sqlite`;
  `scripts/split_demo_data.py --apply` moves any stub predictions, outcomes,
  post-mortems and research runs out of the live `data/copilot.sqlite` (with a
  timestamped backup in `data/backups/` first). Stub rows are also excluded
  from memory retrieval and calibration in code.

### Memory, calibration and indexed case store

The model only sees **as-of-safe** memory: a resolved call is eligible only if both its
prediction session and outcome exit session are strictly before the new prediction's
`as_of_session`; series and horizon are never mixed, and `model_slug='stub'` rows are
excluded.

- **Indexed case cards** — `sync_memory_cases()` materializes one immutable
  `memory_cases` row per reviewed resolved `(prediction_id, horizon_days)` from the
  append-only prediction/outcome/review logs. Cards freeze direction, confidence, deadband,
  realised return/label, benchmark/excess return, failure mode, blamed claims and note;
  they are keyed/indexed for as-of queries (`series, horizon_days, exit_session, ticker`)
  and protected by append-only triggers. Only outcomes that already have a deterministic
  post-mortem are materialized; `review_pending_outcomes()` and the resolver sync missing
  cards idempotently. Maintenance: `python -m copilot.predict.memory --backfill-reviews`
  and `--show TICKER --as-of YYYY-MM-DD`.
- **Digest retrieval** — `build_memory_digest()` reads one indexed as-of slice (no full
  prediction/outcome/review table rescans) and returns series reliability, gate status and
  thresholds, failure-mode counts, ticker stats, recent cases and deterministic guidance.
  Memory may temper confidence in the prompt; it never changes direction, the frozen
  ranking, or virtual order selection.
- **Calibration gates** — `insufficient` (<30 resolved, journal only), `descriptive`
  (30–99), `retrieval` (100–199), `provisional` (200–499, shrinkage recalibration),
  `validated` (>=500, binned calibration). `calibrated_confidence` stays `None` until 200
  prior resolved calls exist for that series/horizon.
- **Digest lineage** — for new non-stub predictions, `prediction_memory` stores the exact
  digest JSON, `schema_version` and canonical SHA-256 hash (`memory_digest_hash`) in the
  same transaction as the prediction/research run. Frozen prediction payload hashes are
  unchanged. Predictions recorded before this migration do not have retroactive snapshots.

### Virtual paper-trading research loop (daily + weekly, no real orders)

`python -m copilot.predict.loop --mode run` (wrapped by `scripts/daily_loop.sh`) is one
idempotent post-close invocation for a trading session, holiday-aware via the NYSE
calendar:

1. **Data readiness** — resolve the latest NYSE session for `--as-of`, prefetch the
   pool + benchmark (forcing a refresh), and abort loudly if the SPY bar for that
   session is missing instead of recording a slate of stale calls. If Yahoo leaves the
   latest completed daily bar with a null Close but exposes a matching 16:00 ET
   `regularMarketPrice`, the provider repairs that last bar from the quote metadata.
2. **Settle the virtual ledger** — fill queued orders at today's open with explicit
   slippage (5 bps) and commission ($0.005/share, $1 minimum), close positions due
   today at today's close, mark remaining positions to market, and append a
   `paper_snapshots` row with NAV, exposure, realized/unrealized P&L, drawdown,
   costs, turnover and benchmark close. Re-running is idempotent; a missed entry
   session becomes a skip and is never filled late.
3. **Scour the fixed pool** — deterministic ranking + top-25 audited 1-day calls,
   logged in `pool_scans` and `call_attempts`; after the slate, rescans and retries
   only LLM HTTP 503 failures with a 60-second gap between retries (audit rejections
   stay final and are never rerun). Up to 10 highest-confidence non-flat passing calls
   (including recovered retries) become virtual `daily` orders for the next open and
   same-day close. Flat calls (`up` → buy, `down` → short, `flat` → no position)
   never trade. Sizing is 4.5% of current NAV per position, integer shares, max 10
   positions.
4. **Weekly cohort** — only on the last session of a week: run the watchlist
   `weekly_primary` calls and queue up to 10 passing non-flat calls as a separate
   `weekly` cohort (signal Friday close → Monday open → planned exit the 5th session
   close, holiday-aware). Mid-week weekly signals never enter the weekly ledger, and
   daily calls never leak into it.
5. **Resolve and report** — resolve due horizons/post-mortems as of the session and
   write deterministic reports to `data/reports/` (override with `--report-dir`):
   `daily_<session>.{md,json,pdf}` every run and `weekly_<friday>.{md,json,pdf}` at
   week end. Reports cover pool scan/selection/exclusions, audited calls and attempt
   coverage, orders/fills/closes, resolved outcomes and what worked/didn't, memory
   gates/progress, calibration curve/bins, Brier/log loss/ECE/CI/baselines, net P&L
   vs SPY, drawdown, turnover, cost drag, audit stats, failure modes, incidents,
   versioned lessons and honest claims. No LLM narrative is generated: every number
   comes from SQLite and the deterministic engines. PDFs use a dependency-free
   pure-Python writer.

Safety and cadence: the ledger is virtual-only (no broker, no order execution code
anywhere), `--offline`/`--stub-llm` is refused against the live DB (`LoopSafetyError`,
exit code 2), and the stub/offline smoke path must use a scratch `--db`. Reports can
be regenerated without recording calls via `--mode daily-report` / `--mode
weekly-report` (with `--db`, `--as-of`, `--offline`, `--report-dir`). Output appends
to `data/logs/paper_loop.log`. Run without `--as-of`, the loop targets the latest
NYSE session whose regular 16:00 ET close has already passed
(`latest_completed_session`, DST-aware): a 23:50 EET run handles that day's session,
and an unattended catch-up the next morning (before 16:00 ET) still handles the
previous session and can queue orders for the upcoming open. On Windows the
`TradingCopilotDailyLoop` task allows starting on battery, starts when available and
requests wake-to-run; a missed entry session is still skipped rather than filled
late. Schedule it after the daily resolver, e.g. crontab
`50 23 * * 1-5 /home/muhammad/trading/scripts/daily_loop.sh` (or a Windows Task
Scheduler task running `wsl.exe -d Ubuntu -- bash
/home/muhammad/trading/scripts/daily_loop.sh`). `--no-weekly` skips weekly calls and
the weekly cohort; `--no-reports` skips file writes.

**Honest sample targets** — 2 weeks ≈ 200–225 resolved calls (provisional
calibration context), 3 weeks ≈ 250–300, and the 500-call validated skill gate ≈
4–5 weeks at 25 calls/session. Forcing 500 resolved calls inside 3 weeks would
require ~40 names/day and only ~13 date clusters, which is not recommended. The
loop is a research harness: at 2–3 weeks it is not proven alpha and not investment
advice.

### Evaluation (`eval/golden_runner.py`)

`data/golden_cases.json` pins 10 watchlist cases (one per name) to exact
accession numbers, 26 canonical statement fields, raw XBRL tags, 11 ratios,
identity-check results, and an earlier-date `pit_case` (e.g. NVDA replayed on
2026-02-24, before its FY2026 10-K was filed, must select the prior-year filing
and revenue). The runner replays each case offline and reports:

| Target | Threshold |
|---|---|
| Statement extraction & identity checks | ≥ 95% of cases |
| Numeric grounding (auditor pass rate, micro-averaged) | ≥ 99% |
| Memos passing deterministic audit | ≥ 99% |
| Citation completeness | 100% |
| `as_of_date` completeness | 100% |
| Point-in-time replay (no look-ahead) | 100% |
| Planted-flaw detection (fabricated `12.34%` + wrong claim) | 100% |

It prints a scorecard with a per-case summary and a line-by-line PIT replay log
(facts `filed <= as_of`, prices truncated at `as_of`, news `published_at <=
as_of`), and can write JSON and log files:

```bash
python -m copilot.eval.golden_runner --cases data/golden_cases.json \
  --out data/reports/golden_eval.json --replay-log data/reports/pit_replay.log
```

Options: `--tickers NVDA,MSFT`, `--fixtures DIR`, `--skip-auditor-stress`. Exit
codes: `0` all targets met, `1` a target was missed, `2` bad input.

### Dashboard (`ui/`)

`streamlit run src/copilot/ui/app.py` opens a dashboard over
`data/copilot.sqlite` with these tabs:

1. **Today** — a plain language prompt to analyze the selected stock, followed
   by the latest accepted forecast and a comparison with Yahoo Finance's latest
   adjusted daily close. Rejected newer runs appear separately.
2. **Predictions & quality** — all recorded predictions with filters and engine
   audit quality summaries.
3. **Discovery** — exploratory scans over the pre-registered untracked universe.
4. **Track record** — prior prediction scorecards (six slices, including the
   1-day `daily_primary` series) and golden replay checks. Human memo-quality
   reviews are summarized separately from forecast outcomes.
5. **Paper loop** — read-only view of the virtual daily/weekly paper-trading
   ledger, recent pool scans, audited call attempts, virtual closes and
   deterministic report bundles (paper only; no broker).
6. **Decision details** — CIO thesis, bull/bear case, conflicts, risk limits,
   directional view/confidence, auditor status and flags (ungrounded numbers,
   unsupported claims, invalid/missing/uncited citations, metadata mismatches),
   supporting evidence, prior-year operating changes, on-demand SEC peer
   comparisons, risk figures, and DCF/ROIC/WACC assumptions.
7. **DCF & scenarios** — saved valuation scenarios.
8. **Run history** — every research run snapshot, including rejected drafts.

The default model is Google AI Studio `gemini-3.5-flash-lite`; a configured
`GEMINI_API_KEY` is required, otherwise the app uses the deterministic stub and
labels it as such. Set `LLM_PROVIDER=openrouter` to use OpenRouter's free router.
Both free services have changing quotas and availability. Use the **Analyze**
button to record a real-model call for the selected ticker and latest
trading session; the deterministic auditor must pass before it is saved as a
prediction. Yahoo Finance daily bars are delayed and may be unavailable.

If the database is empty, click **Run offline demo (stub LLM)** in the sidebar:
it records four recent weekly calls per ticker plus the latest high-materiality
event batch from the fixtures, resolves closed horizons, and populates the
scorecard — idempotently and without network access.

The HUD web app (`python -m copilot.ui.web --port 8502`) adds a Discovery tab
(offline stub over 12 fixture-backed names, or live LLM scan over the
151-name pre-registered US large-cap universe / custom tickers; watchlist and
weekly-tracked names are excluded automatically; deterministic
screener shortlist → grounded trade ideas), a
Track Record tab showing all six scorecards, and a **Paper Loop** tab showing
virtual ledger NAV/exposure/P&L/drawdown/costs, daily and weekly cohort
snapshots, recent pool scans, call attempts, virtual closes, and downloadable
Markdown/JSON/PDF report links (`/api/paper`, `/api/report`). The HUD is
event-driven (SSE at `/api/events`), caches serialized snapshots, trims payloads
and uses a collapsed watchlist rail (HUD-V4.2) so budget and ledger views refresh
without full-page polling. Scanning persists ideas to
`discovery_ideas` and queues audited ideas as `series="discovery"` predictions;
the next `--mode resolve` run fills their 5-day outcomes automatically. Clicking
an idea card, a candidate row or a saved-log row starts a deep analysis in place
without leaving the Discovery tab, so several tickers can be queued and scanned
in sequence; completed names switch to **VIEW … IN TODAY**. Tickers added this
way appear in the HUD left rail under **Tracked from Discovery** (and in the
Streamlit **Tracked stocks** selector), carry a `TRACKED` tag, and are skipped
by later Discovery scans.

Both the HUD and Streamlit headers include an **LLM Budget** strip showing the
active key (masked suffix/key number only), whether automatic rotation is on,
the next key due, and remaining pool RPM/TPM/RPD budget with per-key chips. It
reflects all calls from the HUD, Streamlit, CLI and scheduled jobs, and marks
keys as cooling or exhausted when the provider returns a 429.

## Layout

```text
src/copilot/
  config.py          settings (pydantic-settings)
  storage.py         SQLite: predictions, outcomes, reviews, memory_cases/prediction_memory,
                     research runs/reviews, discovery, paper ledger, valuation scenarios
  schemas/           Pydantic v2 data contracts
  ingest/            SEC EDGAR, Form 4, peer filings, market data, news providers
  engines/           ratios, valuation, technicals, risk, screener
  ownership/         narrow Form 4/4-A ingest, parser, insider metrics (research-only)
  agents/            Gemini/OpenRouter client, workers, debate/CIO, auditor, explorer
  graph.py           LangGraph workflow
  predict/           contract, runner, daily pool, memory/cases, calibration, attribution,
                     paper ledger, loop, reports, scoring, discovery persistence
  eval/              golden point-in-time replay scorecard
  ui/                Streamlit app + custom HUD web server + testable data helpers
scripts/             fixture builders + maintenance (split_demo_data, daily_resolve, daily_loop)
data/fixtures/       cached EDGAR + price fixtures for offline replay (watchlist + untracked discovery leaders)
data/golden_cases.json   pinned golden cases
tests/               pytest suite (offline, no API keys)
```

Rebuild fixtures (needs network/EDGAR access): `python scripts/fetch_watchlist.py`,
`python scripts/fetch_submissions.py`, `python scripts/build_fixtures.py`.

## Adding Tadawul later

The POC is US-only, but the schemas and provider protocols stay multi-market
(`MarketCode`, `CurrencyCode`, `UnitScale`), and the engines operate on
canonical statements rather than SEC-specific tags. A future
`TadawulPdfProvider` implements `StatementProvider` and can ship as an optional
`[pdf-docling]` extra. Canonical statements already carry `market`, `currency`
and `unit_scale` fields, and the engines are market-agnostic, so Saudi calls
can live beside US ones once a provider exists.

Known traps to handle then:

- Arabic-Indic digits (٠–٩) and Arabic decimal/thousands separators (٫ ٬)
- RTL column ordering in mixed Arabic/English tables
- scale headers such as "بآلاف الريالات السعودية" (thousands of SAR)
- current / prior / restated column selection and fiscal-year changes
- scanned PDFs requiring OCR (Docling), vs digital text extraction
- SAR pegged at 3.75/USD (no FX engine needed)
- Tadawul trading calendar/holidays and price-limit rules in the prediction
  contract and risk engine
