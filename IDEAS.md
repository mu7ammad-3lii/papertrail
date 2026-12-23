# Worth Pursuing Ideas (Not Yet Pursued)

Ideas discussed during development that were deliberately parked, deferred, or
not yet built. This is an idea register, not a commitment roadmap. Each entry
should keep enough context to evaluate it later without re-deriving the design.

**Last reviewed:** 2026-12-23

## Decision models & AI

### 1. Google Gemini Decisions API as a bounded-decision layer

**Status:** Discussed, not implemented.

Add a separate `DecisionClient` for closed-ended, calibrated decisions
(`noul` yes/no, `choice`, `score`) instead of trying to replace `LLMClient`.
The Decisions API returns probabilities and confidence, not prose or structured
memos, so it cannot replace the existing worker/debate/CIO JSON generation.

Potential integration shape:

- Separate provider settings (`DECISION_PROVIDER=off|google|laya_http`, model,
  timeouts, rate limits).
- Direct REST calls through the existing `httpx` dependency (no mandatory
  `google-genai` SDK dependency).
- Reuse key rotation, masked-key display, and budget tracking patterns, but
  keep decision-model budgets separate from the existing LLM pool.
- Deterministic stub mode for offline tests.
- Append JSONL decision-call logs with model, question-set version, answers,
  confidence, token usage, estimated cost, latency, and masked key index.
- Point-in-time inputs only: news filtered by `published_at <= as_of`, SEC
  filings filtered by acceptance time.
- Provider errors, safety blocks, and unavailability degrade to "no annotation"
  and never break the deterministic daily loop.

Start in shadow mode and keep deterministic ranking, top-25 selection, paper
orders, and the deterministic auditor untouched.

### 2. Laya open-weights decision model as an optional sidecar

**Status:** Discussed, not implemented.

Laya is an Apache-2.0, non-autoregressive decision model that accepts the same
kind of typed questions and returns calibrated probabilities. It could sit
behind the same normalized `DecisionClient` interface as Google Decisions.

Preferred deployment shape:

- Run `laya-serve` (Jev-compatible `POST /v1/systemone`) as an optional external
  service, not as a core dependency.
- Keep `torch`/`transformers` and model downloads out of the main app
  environment; the app talks to the sidecar over HTTP.
- Normalize Laya answers (including confidence and routing/abstain metadata)
  alongside the Google provider.
- Default off; mock the HTTP sidecar in tests and document setup separately.

Open questions for evaluation:

- Whether a local model adds enough value over the hosted Decisions API.
- CPU latency and memory footprint in the WSL/Windows workflow.
- Domain calibration and per-checkpoint threshold differences.
- Model card caveats: base checkpoints can be overconfident and weak zero-shot
  on some structured-decision benchmarks; English context is limited by default.

### 3. Decision-model use cases (shadow pilot first)

**Status:** Candidate use cases; none wired in.

- **News / SEC-item triage:** classify material company events and event types
  (earnings/guidance, M&A, legal/regulatory, management, operations, capital
  markets, other), with an `is_about_ticker` scope check, to reduce noisy news
  passed to workers.
- **Guardrails on untrusted text:** detect instructions aimed at the AI system
  in retrieved news/filings, or direct "buy/sell now" / guaranteed-return
  language in drafts. Advisory first; deterministic checks stay authoritative.
- **Discovery / memo quality routing:** flag vague ideas or duplicates and route
  them for review without changing the frozen 161-name pool or deterministic
  Discovery exclusions.
- **Advisory auditor pre-check:** optional second-opinion flag for claim-text
  consistency or prohibited-advice language; it must never override the
  deterministic auditor's verdict.

### 4. Laya domain calibration / fine-tuning

**Status:** Parked; conflicts with current project rule.

The project currently has a **zero custom ML training** rule. Fine-tuning
Laya or continuous learning on our own labels would require an explicit scope
change. Temperature scaling / threshold calibration on labeled data should
also be treated as a deliberate evaluation decision, not slipped in as part of
integration.

## Ownership / Form 4 research

### 5. Evaluate `insider_v1` before wiring into `EvidencePacket`

**Status:** Metrics module implemented and tested; live integration deliberately
deferred.

`src/copilot/ownership/` computes narrow Form 4 / 4-A open-market signals and
`insider_v1` metrics, but does not yet feed `EvidencePacket`. Next step is to
evaluate the metrics as research (coverage, point-in-time behavior, incremental
value, failure modes) before adding `insider.*` fields to live packets or
worker payloads.

### 6. Use `edgartools` as a dev-time differential oracle only

**Status:** Idea noted; not adopted.

During development, compare our stdlib-XML Form 4 parser against `edgartools`
on real filings as an independent oracle. Keep `edgartools` out of runtime
dependencies and production paths.

## Market expansion

### 7. Tadawul / Saudi market support

**Status:** Deferred; already noted in `README.md` under "Adding Tadawul later".

The POC is US-only, but schemas/providers are multi-market-ready. Future work:
a `TadawulPdfProvider` for bilingual Arabic/English statements, optional
`[pdf-docling]` extra, and handling Arabic-Indic digits, RTL tables, unit
scales, restated columns, OCR, and Tadawul calendars/price limits.

## Branding / product

### 8. PaperTrail rename

**Status:** Unresolved.

Options discussed:

- **Branding-only rename** (recommended earlier): use PaperTrail in docs/UI
  copy while keeping Python package and CLI names stable.
- **Full rename**: rename package, imports, CLI entry points, and docs, with a
  broader compatibility/migration pass.

## Hardening / follow-ups

### 9. Count existing session orders toward the paper-order cap

**Status:** Known caveat, not fixed.

`queue_paper_orders` skips predictions that already have orders but does not
count those orders toward `max_positions`. Rerunning an already-ordered session
after recovering higher-confidence calls can therefore create more than 10
total orders. Count existing session orders first so reruns respect the cap.

### 10. Include `golden_eval.json` in paper report listings

**Status:** Low-priority UI/API improvement.

`/api/paper` report listings currently include only `daily_*` and `weekly_*`
bundles and ignore `golden_eval.json`. Consider surfacing the golden evaluation
bundle alongside periodic reports if it is generated in the same report flow.
