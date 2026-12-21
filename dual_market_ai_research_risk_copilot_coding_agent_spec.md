# Coding Agent Build Spec: Dual-Market AI Investment Research & Risk Copilot (POC)

## 1. Objective & Non-Goals
Build a **decision-support research & risk POC** for US equities (`SEC EDGAR`) and Saudi Tadawul equities (bilingual Arabic/English financial statement PDFs + market data) using **LLM orchestration + deterministic Python tooling**.

- **Zero custom ML training:** Do not train or fine-tune neural networks or candlestick forecasting models.
- **Deterministic math first:** All financial ratios, accounting identity checks, technical indicators, and risk metrics must be computed in Python and passed as structured JSON to LLMs.
- **Scope boundary:** Analytical memos and risk diagnostics only; no automated order execution or regulated investment advice.

---

## 2. Recommended Repository Structure

```text
dual-market-copilot/
├── README.md
├── pyproject.toml
├── .env.example
├── src/
│   ├── config.py
│   ├── schemas/
│   │   └── financials.py          # Canonical Pydantic v2 financial statement & ratio schemas
│   ├── ingestion/
│   │   ├── sec_edgar.py           # US XBRL/company-facts & filing fetcher (edgartools / SEC API)
│   │   ├── tadawul_pdf.py         # Bilingual Arabic/English PDF parser (Docling) + unit normalizer
│   │   └── market_data.py         # OHLCV fetcher (yfinance / client-supplied feeds)
│   ├── engines/
│   │   ├── ratios_and_checks.py   # Ratios + balance-sheet & cash-flow identity checks
│   │   ├── technicals.py          # pandas-ta indicators & support/resistance summary
│   │   └── risk.py                # Volatility, drawdown, beta, VaR, ATR stops, position caps
│   ├── agents/
│   │   ├── state.py               # LangGraph TypedDict / Pydantic state
│   │   ├── workers.py             # Fundamental, Technical, News, Risk worker nodes
│   │   ├── debate_and_cio.py      # Bull/Bear debate + CIO memo synthesizer
│   │   └── auditor.py             # Deterministic numeric grounding & citation verifier
│   ├── graph.py                   # Parallel Map-Reduce LangGraph workflow
│   ├── eval/
│   │   └── golden_runner.py       # Point-in-time replay & accuracy scorecard
│   └── ui/
│       └── app.py                 # Streamlit or Chainlit demo UI
└── tests/
    ├── test_accounting_checks.py
    ├── test_risk_engine.py
    └── test_auditor.py
```

---

## 3. Core Data Contracts (`src/schemas/financials.py`)
Implement strict Pydantic v2 models before wiring any agents:

- `MarketCode`: `"US" | "SA"`
- `CurrencyCode`: `"USD" | "SAR"`
- `UnitScale`: `"units" | "thousands" | "millions" | "billions"`
- `CanonicalStatement`:
  - `ticker`, `market`, `currency`, `unit_scale`, `period_end`, `as_of_date`, `source_ref`
  - `revenue`, `gross_profit`, `operating_income`, `ebitda`, `net_income`
  - `operating_cash_flow`, `capex`, `free_cash_flow`
  - `total_assets`, `current_assets`, `cash_and_equivalents`, `inventory`, `receivables`
  - `total_liabilities`, `current_liabilities`, `total_debt`, `total_equity`
- `AuditReport`:
  - `balance_sheet_diff`, `cash_flow_diff`, `passed_checks: list[str]`, `warnings: list[str]`
- `AgentMemo`:
  - `thesis_summary`, `bull_case`, `bear_case`, `conflicts`, `risk_limits`, `citations`, `audit_pass_rate`

---

## 4. Deterministic Engines (No LLM Math)

1. **`ratios_and_checks.py`**
   - Normalize all monetary fields to base currency/units first.
   - Compute liquidity (current, quick), leverage (debt/equity, net debt/EBITDA), profitability (gross/operating/net margins, ROE), and cash conversion (`OCF / Net Income`).
   - Run identity checks: `|Assets - (Liabilities + Equity)|` tolerance check, unit-scaling anomaly flags (e.g., SAR vs. thousands/millions mismatch), and restated-period warnings.
2. **`technicals.py`**
   - Compute EMAs, RSI, MACD, Bollinger Bands, ATR, and recent swing highs/lows via `pandas-ta` (with safe fallbacks).
   - Output a compact JSON summary (never raw multi-thousand-row arrays in prompts).
3. **`risk.py`**
   - Compute annualized volatility, max drawdown, beta (vs. benchmark), historical/parametric VaR, `1.5x–2x ATR` stop levels, and max position size given account/sleeve risk budget.

---

## 5. Multi-Agent Orchestration (`src/graph.py`)

Use **LangGraph** with parallel fan-out and a deterministic audit gate:

1. **Ingest & Normalize** (routes US vs. SA PDF/ticker)
2. **Parallel Workers** (`asyncio` / LangGraph parallel branches):
   - `fundamental_agent`: interprets ratios + `AuditReport`
   - `technical_agent`: interprets multi-timeframe indicator JSON
   - `news_agent`: retrieves/filters recent catalysts & regulatory disclosures with timestamps
   - `risk_agent`: enforces sizing caps, liquidity/concentration warnings, and stops
3. **Adversarial Debate**: `bull_agent` and `bear_agent` critique the same evidence packet.
4. **CIO Synthesizer**: produces structured memo highlighting agreements and conflicts.
5. **Deterministic Auditor (`auditor.py`)**: extracts numeric claims from the memo and verifies them against the computed tool payload; attaches `audit_pass_rate` and flags any ungrounded figures.

---

## 6. Cost & Model Routing Rules
- **Extraction / Routing / Filtering:** Use cheap or free-tier models with structured JSON outputs.
- **Synthesis / Debate:** Use a stronger reasoning model only for the final CIO pass.
- **Privacy Guardrail:** Support toggling off free/logging endpoints via `.env` before loading any proprietary fund documents.

---

## 7. Acceptance Criteria & Verification Commands
- Unit tests pass for balance-sheet checks, RTL/LTR scaling edge cases, ATR/VaR sizing, and the numeric auditor.
- Golden eval runner (`src/eval/golden_runner.py`) outputs a scorecard with:
  - Statement extraction & identity check pass rate (`target >= 95%` post-check)
  - Numeric grounding / audit pass rate (`target >= 99%`)
  - Citation & `as_of_date` completeness (`100%`)
  - Point-in-time replay log (no look-ahead bias)

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q
python -m src.eval.golden_runner --cases data/golden_cases.json
streamlit run src/ui/app.py
```