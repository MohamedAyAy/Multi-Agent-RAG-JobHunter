# Changelog

## 2.0.0 (2026-12-20)

### Added
- **Gemini grounding search provider** (`search.provider: gemini`): Google Search through the Gemini API with the
  same `GEMINI_API_KEYS`; sources are read from `groundingMetadata` and redirect links are resolved.
- **Search router**: ordered fallback chain (`search.fallbacks`), retries, per-provider circuit breaker
  (`max_consecutive_failures`, `cooldown_seconds`), relaxed retry of empty queries, daily/monthly caps, usage log.
- **Quota book** (`jobhunter/quota.py`): per-model limits from `llm.limits` or learned from 429 errors,
  usage counts per minute/day, reset times in the provider's time zone; exhausted models are skipped.
- **Quotas & limits panel** in the dashboard (AI models and search providers).
- **Stages / skip**: `run --skip`, `run --only-offers`, *Stages to run* and *Skip phase* in the GUI.
- **Focus mode**: `run --offer-url/--offer-file/--company/--offer-key`, Focus form in the GUI, `kb offers`.
- **Assistant agent** (6th role `assistant`): plan → tools → answer over the knowledge base; `jobhunter chat`,
  *Assistant* tab with conversations, sources and suggestions.
- `results.json` per run, CHANGELOG.
- Course document (LaTeX + PDF) in `docs/course/`.

### Changed
- Default models: Gemini 3.5 Flash / 3.5 & 3.1 Flash-Lite with Gemini 2.5 fallbacks.
- Demo data is neutral: candidate "Ahmad Ahmad", generic ethical rules (gambling, labour-law violations),
  fictional "Nimbus Bet" instead of a bank.
- DuckDuckGo search takes a timeout and engine list (`search.timeout`, `search.ddgs_backend`).

## 1.1.0 (2026-12-19)
- NiceGUI graphical interface (`jobhunter gui`): live dashboard, settings editors, results viewer, knowledge base.

## 1.0.0
- Multi-agent RAG pipeline (orchestrator, searcher, analyser, adapter, evaluator), SQLite knowledge base,
  resumable runs, CLI.
