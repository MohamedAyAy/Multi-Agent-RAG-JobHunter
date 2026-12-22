# MultiRAG Job Hunter

A **multi-agent RAG system** that finds job offers (PFE, pré-embauche, CDI…), investigates the companies behind
them (activity, ethics against *your* rules, work pressure, salary, scam signals, PFE-to-hire chances), and writes
a **tailored CV and cover letter** for each offer. A simulated recruiter panel then attacks each application until
it is good enough. Everything the agents learn is stored in a local knowledge base and reused on the next run.

```
            ┌──────────────┐  plan / review / judge   ┌──────────────┐
            │ ORCHESTRATOR │◄────────────────────────►│   SEARCHER   │──► web search API
            └──────┬───────┘                          └──────┬───────┘
                   │                                  queries│  ▲ feedback
                   │                                         ▼  │
                   │                                  ┌──────────────┐
                   │                                  │   ANALYSER   │──► offers, facts, dossiers
                   │                                  └──────────────┘
                   ▼                                         │
            ┌──────────────┐  draft   ┌──────────────┐       ▼
            │   ADAPTER    │◄────────►│  EVALUATOR   │   ┌───────────────────────────────┐
            │ (CV, letter) │ critique │ HR/Tech/Mgr  │   │ KNOWLEDGE BASE (SQLite)        │
            └──────────────┘          └──────────────┘   │ vectors + BM25 + facts + graph │
                                                         │ + history + checkpoints + cache│
                                                         └───────────────────────────────┘
```

**Outputs** (in `output/<run_id>/`):

| File | Content |
|---|---|
| `SUMMARY.md` | Ranked table of applications: panel score, match score, P(interview), P(acceptance), P(hired after PFE), where to send |
| `applications/<company>__<offer>/` | `cv.md/.html`, `cover_letter.md/.html` (open the .html in a browser → *Print → Save as PDF*), `evaluation.md` (recruiter feedback, targeting strategy), `email.txt` |
| `companies/<company>.md/.html` | Company dossier: overview, sector, ethics verdict, pressure, salary, PFE→hire, scam risk, red/green flags, facts with sources |
| `offers.csv` | Every offer found, with match score and the conditions it violates |
| `usage.json` | LLM calls and tokens per agent and model |
| `results.json` | Everything above in one machine-readable file (used by the GUI's Results tab) |

The "unseen" memory lives in `data/jobhunter.db` (plus `data/traces/<run_id>.jsonl`, a readable log of every
agent request and answer).

## What's new in 2.0

* **Works with a Gemini key only.** Web search no longer depends on DuckDuckGo alone: when it times out or is
  blocked (403), the search falls back to **Google Search through Gemini grounding** (same `GEMINI_API_KEYS`,
  ~500 free grounded searches per day). Retries, a per-provider circuit breaker and an automatic "relaxed" retry of
  queries that return nothing make slow Wi-Fi and anti-bot pages much less painful. Default models are Gemini 3.x
  (3.5 Flash, 3.5 / 3.1 Flash-Lite) with 2.5 models as fallbacks.
* **Quotas & limits panel** for every AI model and search provider: used today / this minute / this month,
  what is left, the limit (yours, or learned from Google's own 429 errors), and **when it resets** (midnight
  Pacific time for Gemini). A model that is out of quota is skipped *before* it fails.
* **Choose the stages**: find offers / investigate companies / write CV & letters. *Only offers* mode, a
  **Skip phase** button during a run, and on a resume you can skip the rest of a stage and work with what was
  already found.
* **Focus mode**: give your own offer links, pasted offers, companies, or offers already in the knowledge base,
  and the system works only on those (no open exploration).
* **Assistant** (a 6th agent): chat about companies, offers and applications; it searches everything stored from
  past runs, shows what it looked up and cites its sources. GUI tab *Assistant* or `jobhunter chat`.
* Neutral demo data (candidate *Ahmad Ahmad*, generic example rules), so the project fits anyone.

See [CHANGELOG.md](CHANGELOG.md) for details. A 75-page course explaining every technique used here is in [docs/course/MultiRAG_course.pdf](docs/course/MultiRAG_course.pdf).

---

## 0. Graphical interface

Everything can be done from a browser window instead of the terminal (the CLI still works exactly as before):

```bash
jobhunter gui                 # opens http://localhost:8080 in your browser
jobhunter gui --port 8090 --no-browser      # other port / do not open a tab
jobhunter gui --workdir ~/jobhunt            # folder that holds .env, config/, my_profile/
```

![Live dashboard during an offline demo run](docs/screenshots/gui_dashboard.png)

| Tab | What you can do |
|---|---|
| **Dashboard** | Choose **Explore** (search the web), **Focus** (only your offers/companies) or the **offline demo**; tick the **stages to run**; resume an interrupted run, override the hyper-parameters for one run, **Stop** (takes effect after the current step, resumable), **Skip phase** (go on with what the current phase already found). Live view of the **6 phases**, the **5 agents** (working / calling a model / waiting for quota / error, current task, model, calls, tokens in/out, cache hits, average latency), **tokens over time** and **per agent**, **CPU and RAM** of the laptop and of the app (+ network speed), the **Quotas & limits** panel (one card per model and per search provider), the latest LLM calls, the workflow steps and the live log. |
| **Settings** | **API keys** (.env, hidden fields with a show button), **models & settings** (fallback chain per agent, rate limits, search, hyper-parameters, RAG; form *or* full YAML editor with validation), **master profile** (Markdown editor with live preview, word/section counter, load from file), **conditions** (chips and text areas, or YAML), **check setup** (same as `jobhunter doctor`, optional model ping). Saves keep your YAML comments and a backup goes to `.backups/`. |
| **Results** | Pick any run (real or demo): candidate summary and counters, ranked applications with probabilities, each **CV and cover letter rendered** (+ printable page → *Save as PDF*), the **recruiter panel** (scores per persona, scores per rewrite round, strengths/weaknesses, *claims not backed by your profile*), targeting strategy, email; **company dossiers** with coloured ethics / scam / pressure / PFE→hire badges; **all offers** in a sortable, filterable grid; summary report; token usage; **download the whole run as a zip**. |
| **Assistant** | Chat with the assistant agent about your results: *“Summarise my best offers”*, *“What are the red flags of Atlas Data Solutions?”*, *“How can I improve my weakest application?”*. Optional focus on some companies/offers, past conversations kept, each answer lists its sources and what was looked up. *Demo data* lets you try it without a run. |
| **Knowledge base** | Counters, every company remembered, **ask a question** to the knowledge base (RAG Q&A), export/import knowledge packs, re-index embeddings. |

| Results: recruiter panel | Settings: models and hyper-parameters |
|---|---|
| ![Results](docs/screenshots/gui_results.png) | ![Settings](docs/screenshots/gui_settings.png) |
| **Assistant** | **Focus mode** |
| ![Assistant](docs/screenshots/gui_assistant.png) | ![Focus mode](docs/screenshots/gui_focus.png) |

About the **Quotas & limits** panel. Each model card shows *requests today*, *requests this minute* and *tokens
this minute*, as bars against the limit, the time of the next reset and a status (available / resting / out of quota
until …). The counts come from the app's own log of calls; the **limits** come from three places, in this order:
1. what you type in *Settings → Models → Per-model limits* (`llm.limits` in settings.yaml; copy them from
   [AI Studio → Usage & limits](https://aistudio.google.com/usage), they differ per account);
2. what Google tells the app when it refuses a call (a 429 error names the quota, its value and the retry delay):
   the app **learns** it, shows it and skips that model until the reset;
3. the remaining requests/tokens that Groq, OpenAI, OpenRouter or Anthropic send in their rate-limit headers
   (Gemini sends none).

Search cards show today's and this month's searches per provider against `search.daily_caps` /
`search.monthly_caps`, failures, and whether a provider is resting after repeated errors. Gemini's daily quotas reset
at **midnight Pacific time** (09:00 in Morocco in winter); the cards show the local time.

Why NiceGUI: it is pure Python (no separate JavaScript project to build), renders a modern web UI (Vue/Quasar +
ECharts + AG Grid) in your browser, and **pushes updates over a websocket**, so the dashboard changes while the
agents work, which Streamlit's “re-run the whole script” model handles poorly. It is light (≈ 150 MB RAM for the
whole app) and the pipeline runs in a background thread of the same process. `jobhunter gui --native` opens it in
its own desktop window instead of a browser tab (needs `pip install -e ".[desktop]"` and, on Ubuntu,
`sudo apt install python3-gi gir1.2-webkit2-4.1`).

The GUI is meant to stay on your laptop: it listens on `127.0.0.1` only and has no login, so do not start it with
`--host 0.0.0.0` on a network you do not trust (it shows your API keys and profile).

## 1. Should you use local models on an i5 8th gen / 16 GB / no GPU laptop?

**Short answer: use cloud APIs for the agents, and a local model only for embeddings.** The project is configured
that way by default.

### Why

An i5 8th gen (e.g. i5-8250U: 4 cores, 15 W, integrated UHD 620 that LLM runtimes cannot really use) runs LLMs on
the CPU. Speed is limited by memory bandwidth (≈ 20–38 GB/s for DDR4), so **token generation ≈ bandwidth ÷ model
size**. Reported measurements on the same class of laptop (Ollama, CPU only, Q4 quantisation):

| Model size | Example | Generation speed | Usable for |
|---|---|---|---|
| 0.6–1 B | Qwen3 0.6B, Gemma 3 1B | 18–35 tok/s | simple classification, query rewriting |
| 3–4 B | Phi-4-mini, Granite 3B, Qwen3 4B | 7–9 tok/s | short structured extraction |
| 7–8 B | Mistral/Llama 8B class | 3–4 tok/s | good quality, but painfully slow |

Source: [It's FOSS, CPU-only tests on an i5 laptop](https://itsfoss.com/testing-local-llms-without-gpu).

The agents in this system read **long prompts** (web pages, dossiers, CVs, ≈ 2–5 k tokens) and a CPU also has to
*read* the prompt before writing (prompt processing, roughly tens of tokens/s for a 4B model on this CPU — measure
yours with `jobhunter bench-local`). A typical call (3 000 tokens in, 700 out) therefore takes **about 3–5 minutes
with a 4B model and 6–10 minutes with an 8B model**. One full run makes **≈ 50–100 calls**:

| Back-end | Time for one run (default settings) | Quality of CV / evaluation |
|---|---|---|
| Cloud API (Gemini / Groq / …) | 5–20 minutes (mostly waiting on rate limits) | high |
| Local 4B on this laptop | ≈ 3–6 hours, laptop hot and busy | weak-to-fair, more invalid JSON |
| Local 8B on this laptop | ≈ 8–15 hours | fair |

Also important: **RAG gives a model knowledge, not reasoning ability.** Retrieval makes a small model accurate
about *facts it is shown*, but judging a CV like a tech lead, merging contradictory reviews or writing a
convincing letter in French depends on the model's own capacity. A 4B model with perfect retrieval will still
write a weaker letter than a large cloud model.

### Where local models *are* worth it here

* **Embeddings (enabled by default):** `fastembed` runs a small multilingual model (≈ 220 MB, French/English/Arabic)
  on the CPU at dozens of chunks per second. It is free, private, unlimited, and fast enough. This is the ideal
  local job.
* **Last-resort fallback / offline mode:** each agent's fallback chain ends with an Ollama model, so a run can
  continue (slowly) when every API quota is exhausted.
* **Short, easy tasks:** if you want, route the `searcher` role (short prompts, short outputs) to a 1.7–4B local
  model in `settings.yaml`.

You can verify all of this on your own laptop: install Ollama (section 6), then run
`jobhunter bench-local --model qwen3:4b`. It prints the measured speeds and an estimate for a full run.

---

## 2. Requirements

* Ubuntu 22.04/24.04 (works on macOS/Windows/WSL too), Python **3.10+** (Ubuntu 24.04 ships 3.12)
* ~1.5 GB free disk (Python packages + embedding model), internet connection
* At least **one LLM API key** (free tiers are enough to start, see section 4)

## 3. Installation (Ubuntu 24.04)

```bash
# 1) system packages
sudo apt update
sudo apt install -y python3-venv python3-pip git unzip

# 2) get the project (unzip the archive, or git clone your copy) and enter it
unzip multi_rag_jobhunter.zip && cd multi_rag_jobhunter

# 3) virtual environment + install
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .            # installs the `jobhunter` command
# (developers: pip install -e ".[dev]"  then  pytest)

# 4) check the installation offline (fake LLM + fake web, takes a few seconds)
jobhunter demo
xdg-open demo_output/*/SUMMARY.md     # or open it in VS Code

# 5) create your own config and profile
jobhunter init              # creates .env, config/settings.yaml, my_profile/

# 6) or do steps 4-5 and everything below in the graphical interface
jobhunter gui               # Dashboard → "Offline demo" → Start; then the Settings tab
```

Then (in the GUI's **Settings** tab, or with a text editor):

1. Put at least one API key in **`.env`** (section 4).
2. Replace the example in **`my_profile/master_profile.md`** with *everything* about you (education, every project
   with numbers and stack, experiences, skills, languages, the profiles you can work as). Use one `### ` heading per
   project or experience. Longer and more detailed is better: the agents select what fits each offer. **Never write
   anything false**: the adapter only uses this file and the evaluator flags unsupported claims.
3. Edit **`my_profile/conditions.yaml`**: offer types, cities, excluded companies/keywords, your ethical rules in
   plain language (whatever matters to you: religion, ecology, sectors you refuse...), dealbreakers.
4. Check everything: `jobhunter doctor --ping`
5. Run: `jobhunter run`

The first run downloads the embedding model (~220 MB) once.

## 4. API keys (free tiers)

Put keys in `.env`. **Several keys for one provider are separated by commas** and rotated automatically when one
hits its rate limit.

| Provider | Get a key | Notes |
|---|---|---|
| Google Gemini | https://aistudio.google.com/apikey | Good default for orchestrator/analyser/adapter. Limits are **per Google Cloud project, not per key**: two keys in the same project share one quota; keys from different accounts add up. See the live limits in AI Studio ([docs](https://ai.google.dev/gemini-api/docs/rate-limits)). |
| Groq | https://console.groq.com/keys | Very fast. Free tier limits are per model, with low tokens-per-minute; check the [Groq limits page](https://console.groq.com/docs/rate-limits) because they change often. |
| OpenRouter | https://openrouter.ai/keys | Many `:free` models with small daily caps. |
| Anthropic / OpenAI | their consoles | Paid, best quality; use them for the adapter/evaluator if you can. |

Free-tier quotas change frequently (several providers cut them in 2025–2026), so do not rely on exact numbers:
spread the roles over several providers (the default config already does), and remember that hitting a daily cap
is not a disaster: the run stops cleanly and `jobhunter run --resume <id>` continues the next day from the last
finished step, with every previous answer served from the cache.

**Only a Gemini key?** That is enough for everything: the agents use Gemini models, and web search uses DuckDuckGo
first and **Google Search through Gemini grounding** as fallback (`search.fallbacks: [gemini]`, the default). You
can also put `provider: gemini` to use it first. Grounding is free for about 500 requests per day on Gemini 2.5
Flash / Flash-Lite (Dec 2026; Gemini 3 models have no free grounding, so `search.gemini_model` stays a 2.5 model).

**Search** works without any key (DuckDuckGo through the `ddgs` library). For more reliable results, use a search
API with a free monthly allowance and set `search.provider` in `config/settings.yaml`
([comparison of free search APIs, Dec 2026](https://costbench.com/best/free-search-apis-for-ai-agents/)):

| `search.provider` | Key in `.env` | Free allowance (Dec 2026, may change) |
|---|---|---|
| `duckduckgo` (default) | none | unofficial, may throttle if you search a lot |
| `gemini` | `GEMINI_API_KEYS` (same key as the models) | ~500 grounded searches / day, resets at midnight Pacific |
| `tavily` | `TAVILY_API_KEYS` | ~1 000 credits / month |
| `brave` | `BRAVE_API_KEYS` | monthly credit ≈ 1 000 searches (card required) |
| `serper` | `SERPER_API_KEYS` | 2 500 queries at sign-up |
| `searxng` | none | self-hosted, unlimited (section 6) |

## 5. Configuration

Everything is in `config/settings.yaml` (commented). The important parts:

### Which model does which job

```yaml
llm:
  roles:            # ordered fallback chains "provider:model"
    orchestrator: ["gemini:gemini-3.5-flash", "gemini:gemini-2.5-flash", "groq:openai/gpt-oss-120b", "ollama:qwen3:4b"]
    searcher:     ["gemini:gemini-3.1-flash-lite", "gemini:gemini-3.5-flash-lite", "groq:llama-3.1-8b-instant", "ollama:qwen3:1.7b"]
    analyser:     ["gemini:gemini-3.5-flash-lite", "gemini:gemini-3.1-flash-lite", "groq:openai/gpt-oss-20b", "ollama:qwen3:4b"]
    adapter:      ["gemini:gemini-3.5-flash", "gemini:gemini-2.5-flash", "groq:openai/gpt-oss-120b", "ollama:qwen3:4b"]
    evaluator:    ["gemini:gemini-3.5-flash", "gemini:gemini-2.5-flash", "groq:openai/gpt-oss-120b", "ollama:qwen3:4b"]
    assistant:    ["gemini:gemini-3.5-flash", "gemini:gemini-3.1-flash-lite", "groq:openai/gpt-oss-120b", "ollama:qwen3:4b"]
  limits:           # optional, per model: copy from AI Studio (else learned from the first 429)
    gemini:gemini-3.5-flash: {rpm: 10, rpd: 250}
```

Google counts free quotas **per model**, so a chain of several Gemini models multiplies what one key can do per
day. Models without a key are skipped automatically.

Model names change: check each provider's model list and edit freely. Any OpenAI-compatible endpoint can be added
under `llm.providers` (base URL + env variable holding the keys). Tip: give the **evaluator a different model family
than the adapter**, so the critic does not share the writer's blind spots.

### Hyper-parameters (the "depths" of the specification)

| Setting | Default | Meaning |
|---|---|---|
| `search_depth` | 2 | searcher ⇄ analyser feedback loops inside one discovery round |
| `queries_per_round` | 3 | queries written per loop |
| `supervision_depth` | 2 | orchestrator review cycles per phase (discovery, and each company) |
| `investigation_depth` | 1 | searcher ⇄ analyser loops per company per supervision cycle |
| `adversarial_depth` | 2 | adapter ⇄ evaluator rewrite rounds per application |
| `target_score` | 80 | stop rewriting once the recruiter panel averages this |
| `max_companies` / `max_applications` | 4 / 4 | how many companies are investigated / applications written |
| `skip_non_compliant` | true | no application for companies failing your ethical rules or with high scam risk |

All of them can be overridden per run: `jobhunter run --search-depth 1 --adversarial-depth 3 --max-companies 6`.
Bigger values = better results, more API calls. Start small (the "second level" of the spec), then scale up.

## 6. Optional components

**Ollama (local models)**

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:4b          # ~2.5 GB, the fallback model used in settings.yaml
ollama pull qwen3:1.7b
jobhunter bench-local --model qwen3:4b
```

To run *fully* offline, set every role to `ollama:...` models and `rag.embedder: fastembed` (or `ollama` with
`ollama pull nomic-embed-text`). Expect hours per run (section 1).

**SearXNG (self-hosted, unlimited search)**

```bash
sudo apt install -y docker.io && sudo usermod -aG docker $USER   # log out/in once
docker run -d --name searxng -p 8888:8080 searxng/searxng
# enable JSON output: add "- json" under search.formats in the container's /etc/searxng/settings.yml, restart it
```
Then set `search.provider: searxng`.

**JavaScript-heavy pages (Playwright)**

```bash
pip install -e ".[browser]" && playwright install --with-deps chromium
```
Then set `fetch.use_playwright: true`. Pages whose static HTML is empty are re-rendered in a headless browser.

## 7. Commands

```bash
jobhunter run                          # full pipeline with my_profile/*
jobhunter run --resume 20261211-1830-ab12   # continue an interrupted/failed run
jobhunter run --only-offers           # find and rank offers, no company investigation, no CV/letters
jobhunter run --skip applications      # stages: discovery | investigation | applications
jobhunter run --resume <id> --skip discovery   # resume, but stop searching and use the offers found so far
jobhunter run --offer-url https://... --offer-url https://...   # FOCUS: only these offers
jobhunter run --offer-file offer1.txt --company "Atlas Data Solutions"  # FOCUS: pasted offer + a company
jobhunter run --offer-key <key>        # FOCUS: offers already in the knowledge base (see kb offers)
jobhunter runs                         # list runs and how many steps are done
jobhunter doctor [--ping]              # check keys, search, embeddings, Ollama
jobhunter kb stats                     # what the knowledge base contains
jobhunter kb companies                 # every company investigated so far + judgements
jobhunter kb offers                    # every offer stored, with its key
jobhunter chat [--focus "Atlas Data Solutions"]   # talk with the assistant about your results
jobhunter kb ask "Do interns get hired at Atlas Data Solutions?"   # RAG Q&A over collected knowledge
jobhunter kb export pack.zip           # share public knowledge with trusted friends
jobhunter kb import friend_pack.zip    # merge a friend's knowledge
jobhunter kb reindex                   # after changing the embedding model
jobhunter bench-local --model qwen3:4b # measure local LLM speed on this laptop
jobhunter demo                         # offline end-to-end demo
jobhunter gui                          # graphical interface (section 0)
```

`Ctrl+C` is safe at any moment: the run is marked *interrupted* and can be resumed.

## 8. How the specification's problems are solved

| Problem in the spec | What the code does |
|---|---|
| 1. Search engines block bots | Official/legal search APIs (DuckDuckGo via `ddgs`, Google Search via Gemini grounding, Tavily, Brave, Serper, self-hosted SearXNG) behind one router: fallback chain, retries, circuit breaker, relaxed retry of empty queries, daily/monthly caps, 7-day cache. No CAPTCHA solving or "undetected" browsers (against search engines' terms of service and an endless arms race). |
| 2. Local vs API LLMs | Measured verdict above; any OpenAI-compatible provider; per-agent fallback chains ending with Ollama. |
| 2/4. API limits, several keys | Key pools per provider, client-side requests-per-minute limiter, per-model limits (set or learned from 429 errors) so exhausted models are skipped until their reset, automatic key rotation, cool-down, fallback to the next model. |
| 3. Context window | Typed, compressed **company dossiers** instead of raw pages; hybrid retrieval (BM25 + vectors + RRF + MMR) with a token budget; contextual compression of long pages; compact JSON schema hints. |
| 4. Same work done twice | Cross-run memory: known companies start from their stored dossier; past queries are never repeated; `kb export/import` shares public knowledge (never your profile or CVs). |
| 5. Wi-Fi/crash/shutdown | Every step is checkpointed in SQLite; LLM and search answers are cached; `--resume` continues from the last finished step. |
| 6. Anti-bot pages, JavaScript | Polite fetching (robots.txt, per-domain delay, honest user-agent), main-content extraction (trafilatura), optional Playwright rendering; blocked pages fall back to the search snippet and are logged. |
| Probabilities | LLM estimate shown next to a transparent heuristic baseline; both are labelled as estimates. |
| Keep context & history | `data/jobhunter.db`: documents, chunks + embeddings, facts with sources, dossiers, knowledge graph, query history, lessons learned per company ("strategy notes"). |

## 9. Project structure

```
jobhunter/
  cli.py                 command-line interface (typer)
  config.py              settings.yaml + .env loading
  models.py              Pydantic data contracts exchanged by agents
  prompts.py             all system prompts
  agents/                orchestrator, searcher, analyser, adapter, evaluator, assistant (chat)
  llm/client.py          LLM router: providers, key rotation, rate limits, cache, JSON self-repair
  quota.py               quota book: limits (set/learned), usage counts, reset times
  llm/json_utils.py      robust JSON extraction + compact schema hints
  llm/mock.py            deterministic fake LLM (demo + tests)
  rag/store.py           SQLite knowledge base (all tables)
  rag/embeddings.py      fastembed / Ollama / hashing embedders
  rag/retriever.py       chunking, hybrid search (BM25 + dense + RRF + MMR)
  search/providers.py    search providers (incl. Gemini grounding) + router (fallbacks, caps, cache)
  search/fetch.py        polite page download + text extraction
  search/mock.py         offline fake web (fictional companies)
  pipeline/runner.py     the workflow and its feedback loops
  pipeline/checkpoint.py resumable steps
  pipeline/scoring.py    heuristic probability baseline
  reporting/writer.py    Markdown/HTML/CSV reports
  kb_tools.py            Q&A, export/import
  gui/app.py             graphical interface (NiceGUI): page layout and tabs
  gui/monitor.py         live state of a run, built from the pipeline's events + CPU/RAM sampling
  gui/dashboard.py       run controls and live dashboard
  gui/settings_page.py   .env / settings.yaml / profile / conditions editors, setup check
  gui/results.py         results viewer
  gui/knowledge.py       knowledge-base page
  gui/assistant_page.py  chat with the assistant
  gui/quota_panel.py     quotas & limits cards
  gui/workspace.py       reading/writing your files (keeps YAML comments, makes backups)
  templates/             settings.yaml, profile and conditions examples, env.example
tests/                   pytest suite (runs offline in ~3 s)
```

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `No model available for role ...` | No key for any model of that role, or all are rate-limited. Run `jobhunter doctor --ping`; add a key or another provider; or wait and `--resume`. |
| `HTTP 404 model not found` in the trace | The model name changed: update `llm.roles` in `config/settings.yaml`. |
| Many `blocked:403` / `robots` in `data/traces/*.jsonl` | Normal for LinkedIn/Indeed: the snippet is used instead. Prefer a search API and company career pages. |
| `search failed ... timed out` / 403 from DuckDuckGo engines | Slow Wi-Fi or anti-bot throttling. The router retries, then uses `search.fallbacks` (Gemini grounding by default). Raise `search.timeout` to 25-30 s on slow connections; try `ddgs_backend: "duckduckgo,bing"`. |
| A Gemini model shows *out of quota until …* | Its free daily quota is used; the next model of the chain is used meanwhile. Add more models to the chain, or wait for the reset time shown. |
| DuckDuckGo returns nothing | It throttles heavy use: wait, or switch to `gemini`/`tavily`/`brave`/`searxng`. |
| Embedder download fails | Check your connection to huggingface.co, or temporarily set `rag.embedder: hashing`. After switching back, run `jobhunter kb reindex`. |
| `jobhunter gui`: “address already in use” | Another program uses port 8080: `jobhunter gui --port 8090`. |
| GUI shows “Connection lost” | The `jobhunter gui` process was stopped (closed terminal). Start it again; finished runs are on disk, an interrupted run can be resumed from the Dashboard. |
| Invalid JSON from small local models | Expected with ≤ 4B models; the router asks the model to fix its answer up to 2 times. Use a cloud model for that role. |

## 11. Responsible use

* Respect websites' terms of service; this tool reads public pages politely and does not bypass protections.
* Job boards such as LinkedIn forbid automated scraping: rely on search snippets, company pages and APIs.
* Your profile, CVs and runs stay on your laptop. They are sent only to the LLM providers you configure (read their
  data policies) and are never included in `kb export`.
* Always proofread generated documents. The probabilities are rough estimates to help you prioritise, not
  predictions.

An in-depth, course-style explanation of the architecture and every technique used is in
[`ACADEMIC_GUIDE.md`](ACADEMIC_GUIDE.md).
