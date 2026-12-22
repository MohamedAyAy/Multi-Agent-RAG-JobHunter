# Building a Multi-Agent RAG System: A Case Study in AI Engineering

*Course notes built around the MultiRAG Job Hunter project.*

> **Who this is for.** AI-engineering students who know Python and have used ChatGPT-like tools, and who want to
> understand how a real LLM application is put together: agents, retrieval-augmented generation (RAG), memory,
> reliability, cost and hardware. Every concept is introduced in three steps: **intuition → formal definition →
> where it lives in the code**. Exercises are at the end of each part and in Part 12.

---

## Table of contents

1. [The problem and why "just ask ChatGPT" is not enough](#part-1)
2. [Background I: large language models as components](#part-2)
3. [Background II: agents and multi-agent systems](#part-3)
4. [Background III: retrieval-augmented generation](#part-4)
5. [System architecture](#part-5)
6. [The five agents in detail](#part-6)
7. [Feedback-action loops: formalising the idea](#part-7)
8. [Context engineering: fitting the world into a window](#part-8)
9. [Reliability engineering for LLM applications](#part-9)
10. [Hardware analysis: can a laptop run this locally?](#part-10)
11. [Evaluating the system](#part-11)
12. [Ethics, law and safety](#part-12)
13. [Limitations, future work and exercises](#part-13)
    * 13b. [Observing a multi-agent system: the GUI's live dashboard](#part-13b)
14. [Glossary and references](#part-14)

---

<a id="part-1"></a>
## Part 1. The problem and why "just ask ChatGPT" is not enough

### 1.1 The task

A final-year engineering student wants to:

1. **find** relevant offers (PFE internships, pré-embauche, CDI…);
2. **know** the companies: what they do, whether they respect the user's personal ethical rules (e.g. no gambling
   companies), work pressure, salary, whether it might be a scam, and how likely an intern is to be hired;
3. **apply well**: a CV and a cover letter tailored to each company, highlighting the right projects;
4. **get honest criticism** of the application from the point of view of HR, a tech lead and a manager;
5. **remember** everything, so the next search starts from what is already known.

### 1.2 Why a single chat with an LLM fails

A chatbot with web search can do each step once, if you write a detailed prompt and supervise it. It struggles
with the *whole* task for four structural reasons:

| Limitation | Consequence | Engineering answer (this project) |
|---|---|---|
| **Finite context window** | Dozens of web pages, a long profile, many companies do not fit; and models use the middle of long contexts poorly (Liu et al., 2023) | Retrieval + compressed structured memory (Parts 4, 8) |
| **No persistent memory** | Every conversation starts from zero | A knowledge base reused across runs (Part 5) |
| **One "voice" does everything** | The same model that writes the letter judges it, with the same blind spots | Specialised agents, including an adversarial critic (Parts 3, 6) |
| **No process guarantees** | No checkpoints, no budget control, no retries, results vary | A deterministic workflow around stochastic components (Parts 7, 9) |

The central idea of this course: **an LLM application is a classical software system in which some functions are
implemented by a language model.** Most of the engineering is around the model, not inside it.

---

<a id="part-2"></a>
## Part 2. Background I: large language models as components

### 2.1 Tokens and the context window

An LLM reads and writes **tokens** (sub-word pieces). As a rule of thumb, 1 token ≈ 4 characters of English or
French text, ≈ 0.75 words. The **context window** is the maximum number of tokens (prompt + answer) a model can
process in one call. Even when windows are large (10⁵–10⁶ tokens), three costs grow with the prompt size:
**money** (you pay per token), **latency** (the model must read the whole prompt), and **quality** (relevant facts
get diluted). Hence the principle used everywhere in this project:

> **Give each call the smallest context that contains everything it needs.**

In code: `rag/retriever.py::approx_tokens` estimates tokens as `len(text) // 4`, and every agent's input is
budgeted (`rag.context_budget_tokens` in the settings).

### 2.2 Sampling and temperature

At each step the model outputs a probability distribution over the next token. **Temperature** *T* rescales it:
$p_i \propto \exp(z_i / T)$. Low *T* (0–0.3) → nearly deterministic, good for extraction and judgement; higher *T*
(0.5–0.8) → more varied, good for writing. The project uses 0.3 by default, 0.5 for the adapter (writing) and 0.2
for the evaluator (judging): see `agents/adapter.py` and `agents/evaluator.py`.

### 2.3 Structured output

Agents must exchange **data**, not prose. We therefore ask the model to answer in JSON that matches a schema, and we
validate it. Three layers make this reliable even with small models (`llm/client.py::structured`):

1. **Schema hint**: a compact description of the expected JSON is appended to the system prompt
   (`llm/json_utils.py::schema_hint`). It is ~3× shorter than a full JSON Schema, which saves tokens and is easier
   for small models to follow.
2. **Robust extraction**: the answer may contain prose, Markdown fences, trailing commas or `<think>` blocks;
   `extract_json` finds the first valid JSON object anyway.
3. **Validation + self-repair**: the JSON is validated with Pydantic (`models.py`). If validation fails, the error
   message is sent back to the model ("your answer was not valid: field `score` must be an integer…") and it tries
   again, up to 2 times.

Pydantic validators also *normalise* typical model mistakes, e.g. a probability given as `45` instead of `0.45`
(`models.py::FinalVerdict._p`).

### 2.4 Choosing models for roles

Models differ in capability, speed, price and rate limits. A useful mental model is a **portfolio**: use strong
models where reasoning quality matters (orchestrator, adapter, evaluator) and fast/cheap ones where the task is
simple (searcher writes short queries). Each role has an **ordered fallback chain** (`templates/settings.yaml`,
`llm.roles`) so that a rate limit or an outage degrades service instead of stopping it.

### Exercises (Part 2)

1. Measure, on three of your own documents, the ratio characters/tokens with a real tokenizer. How wrong is
   `len // 4` for French? For Arabic?
2. Why is it a bad idea to use temperature 1.0 for the evaluator? Design an experiment to show it.

---

<a id="part-3"></a>
## Part 3. Background II: agents and multi-agent systems

### 3.1 What is an agent?

**Definition.** In this course, an *LLM agent* is a component made of (i) a **role** expressed by a system prompt,
(ii) access to **tools or data** (search, a knowledge base), and (iii) a place in a **control loop** in which its
outputs influence what happens next.

A famous single-agent pattern is **ReAct** (Yao et al., 2022): the model alternates *Thought → Action (tool call) →
Observation* until it decides to stop. It is flexible but hard to control: the model decides how many steps to
take, which tools to call, and when to stop.

### 3.2 Multi-agent patterns

| Pattern | Idea | Where in this project |
|---|---|---|
| **Orchestrator–workers (supervisor)** | A planner decomposes the task, delegates, reviews results | Orchestrator ↔ searcher/analyser |
| **Pipeline** | Fixed sequence of specialised stages | Profile → discovery → screening → investigation → application → report |
| **Generator–critic (adversarial)** | One agent produces, another criticises, the first revises | Adapter ↔ evaluator |
| **Blackboard** | Agents do not talk directly; they read/write a shared memory | Agents exchange typed objects through the pipeline and the knowledge base |

### 3.3 Design choice: a *workflow with agentic decisions*, not autonomous agents

There is a spectrum between a **fixed workflow** (code decides the control flow) and **autonomous agents** (the
LLM decides everything). This project sits deliberately close to the workflow end:

* **The code decides the structure** (phases, loops, maximum depths, stopping rules).
* **The LLMs decide the content** (which queries, what is relevant, is the dossier sufficient, what to fix).

Why? Because for a long, expensive, multi-hour task the engineering priorities are **predictable cost** (we can
compute the maximum number of calls, see §7.4), **resumability** (every step has a name and can be checkpointed),
**debuggability** (each step has typed inputs/outputs logged to a trace) and **testability** (a fake LLM can drive
the exact same control flow, Part 11). Fully autonomous agents trade these properties for flexibility, which is
rarely worth it in production.

Frameworks such as LangGraph, CrewAI or AutoGen implement these patterns. The project uses **plain Python** so that
every mechanism is visible; porting it to a framework is a good exercise (Part 13).

### 3.4 Why several agents rather than one big prompt?

* **Separation of concerns**: each prompt is short and focused, so it is easier to write, test and improve
  (`prompts.py`).
* **Smaller contexts**: each agent only sees what its job needs.
* **Model specialisation**: cheap models for easy roles, strong models for hard ones.
* **Diversity of judgement**: a critic with a different prompt (and ideally a different model family) catches
  errors the writer cannot see. Using the same model to write and judge risks **self-preference bias** (Zheng et
  al., 2023).

### Exercises (Part 3)

1. Draw the control-flow graph of `pipeline/runner.py::Pipeline.run` as a state machine.
2. Rewrite the discovery phase as a ReAct agent with two tools (`search`, `save_offer`). What do you gain and lose?

---

<a id="part-4"></a>
## Part 4. Background III: retrieval-augmented generation

### 4.1 The idea

**RAG** (Lewis et al., 2020) answers a question by first **retrieving** relevant passages from an external corpus
and then **generating** with those passages in the prompt. It gives the model knowledge it was not trained on
(today's job offers, your own projects) and lets us cite sources.

The canonical pipeline:

```
INGEST          INDEX                         QUERY TIME
documents ──► chunks ──► embeddings ──► index ──► retrieve top-k ──► build prompt ──► LLM
```

In this project, RAG is used in **three places**:

1. **Over the candidate's master profile** — to choose which projects and experiences to show for a given offer
   (`Pipeline._evidence`, used by screening, the adapter and the evaluator). This is the answer to the
   specification's question "which projects should be highlighted?"
2. **Over collected web pages** — for question answering (`jobhunter kb ask`, `kb_tools.py::ask_kb`).
3. **Inside a single long page** — keeping only the passages relevant to the current query before sending them to
   the analyser (contextual compression, `Pipeline._best_passages`).

### 4.2 Chunking

Documents are cut into **chunks** small enough to be precise but large enough to be self-contained.

* Web pages: paragraphs packed into ~220-word windows with ~40 words of overlap (`chunk_text`).
* The profile: **structure-aware** chunking — each Markdown section (one project, one experience) stays together and
  is prefixed with its heading path, e.g. `[Projects > Darija sentiment analysis (NLP)]`
  (`chunk_markdown_sections`). A retrieved chunk then carries its own context. This is why the README asks users to
  write one `###` section per project.

### 4.3 Dense retrieval (embeddings)

An **embedding model** maps a text to a vector $e(x) \in \mathbb{R}^d$ such that texts with similar meaning are
close. With L2-normalised vectors, similarity is the dot product (cosine similarity):

$$\text{sim}(q, c) = \frac{e(q)\cdot e(c)}{\lVert e(q)\rVert\,\lVert e(c)\rVert} = e(q)\cdot e(c).$$

Dense retrieval understands paraphrases: *"stage"* ≈ *"internship"*, *"vision par ordinateur"* ≈
*"computer vision"*. The default model is a small multilingual Sentence-Transformer (Reimers & Gurevych, 2019)
running on CPU through ONNX (`rag/embeddings.py::FastEmbedEmbedder`).

**Why no vector database?** For $N$ chunks of dimension $d$, brute-force search costs $O(Nd)$. With
$N = 50\,000$ and $d = 384$, that is ~19 M multiply-adds, a few milliseconds with numpy. Approximate indexes (HNSW,
IVF) only pay off for millions of vectors. Simplicity wins: vectors are stored as BLOBs in SQLite
(`rag/store.py`).

### 4.4 Sparse retrieval (BM25)

Dense models are weak at **exact tokens**: company names, "Spring Boot", "TOEIC 905". Classical keyword search
handles them. **BM25** (Robertson & Zaragoza, 2009) scores a document $D$ for query terms $q_i$:

$$\text{BM25}(D,Q)=\sum_i \text{IDF}(q_i)\cdot\frac{f(q_i,D)\,(k_1+1)}{f(q_i,D)+k_1\left(1-b+b\,\frac{|D|}{\text{avgdl}}\right)}$$

where $f$ is the term frequency, $|D|$ the document length, and IDF rewards rare words. SQLite's built-in **FTS5**
extension implements it (`chunks_fts` table, `Retriever._sparse`).

### 4.5 Hybrid retrieval with Reciprocal Rank Fusion

Dense and sparse scores live on different scales, so we fuse **ranks**, not scores. **RRF** (Cormack et al., 2009):

$$\text{RRF}(c)=\sum_{r\in\{\text{dense},\text{sparse}\}}\frac{1}{k+\text{rank}_r(c)},\qquad k=60.$$

A chunk ranked well by both lists rises to the top; no calibration is needed (`Retriever.search`).

### 4.6 Diversity with Maximal Marginal Relevance

The top-k results are often near-duplicates (the same offer copied on three job boards). With a limited context
budget, duplicates waste tokens. **MMR** (Carbonell & Goldstein, 1998) picks chunks greedily:

$$\text{MMR}=\arg\max_{c\in C\setminus S}\Big[\lambda\,\text{rel}(c)-(1-\lambda)\max_{s\in S}\text{sim}(c,s)\Big],$$

trading relevance against redundancy with the already selected set $S$ (λ = 0.7 in the code).

### 4.7 Beyond chunks: structured memory and GraphRAG-lite

Pure chunk retrieval answers "find passages like this query". But many questions are **aggregations**: "Is the
work pressure at company X high?" requires reading ten reviews and summarising them. Re-reading raw pages for every
question is expensive. Two complementary ideas:

* **Structured semantic memory: the company dossier.** The analyser *consolidates* all facts about a company into a
  fixed-schema object (`models.py::CompanyDossier`): sector, ethics verdict, pressure level + evidence, PFE→hire
  level + evidence, scam risk, contacts, red/green flags, open questions, sources. It is typically 300–800 tokens
  instead of 20 000+ tokens of pages. Every later agent reads the dossier, not the pages. Individual **facts** are
  kept separately with their source URL, sentiment and confidence (`facts` table) for traceability.
* **A small knowledge graph.** `relations(src, rel, dst)` stores triples such as
  `atlas data solutions —offers→ stage pfe data scientist`, `—located_in→ casablanca`, `—uses→ pytorch`,
  `stage pfe data scientist —requires→ nlp`. Graph neighbours are added to the context for questions about a
  company (`kb_tools.py::ask_kb`). Full **GraphRAG** (Edge et al., 2024) goes further: it extracts an entity graph
  with an LLM, clusters it into communities and pre-summarises each community. Our version is the minimal useful
  subset; extending it is an exercise.

### 4.8 A taxonomy of the system's memory

Borrowing from cognitive science, agent memory is often split into three kinds:

| Memory type | Meaning | Tables / objects |
|---|---|---|
| **Episodic** | what happened, when | `query_log`, `applications`, `runs`, `checkpoints`, traces |
| **Semantic** | what is true about the world | `facts`, `companies.dossier`, `offers`, `relations`, `chunks` |
| **Procedural** | how to act better next time | `companies.strategy_notes` (lessons from past applications), query usefulness statistics |

For example, the searcher sees past queries with their number of useful results, so it learns which phrasings
work, and the adapter sees lessons such as "scores [62, 78]; projects that worked: Darija NLP; remaining weakness:
no cloud experience".

### Exercises (Part 4)

1. Index the example profile and run `Retriever.search("computer vision defect detection", kinds=["profile"])`
   with only dense, only sparse, then hybrid retrieval. Compare the rankings.
2. Show with a small example why fusing *scores* (e.g. `0.5·bm25 + 0.5·cosine`) is fragile while RRF is not.
3. Set λ = 1 and λ = 0.3 in MMR. What happens to the retrieved evidence for an offer requiring "Python, SQL"?

---

<a id="part-5"></a>
## Part 5. System architecture

### 5.1 Component view

```
                         ┌─────────────────────── CLI (cli.py) ───────────────────────┐
                         │ init · run · resume · demo · doctor · kb ask/export/import │
                         └──────────────────────────────┬─────────────────────────────┘
                                                        ▼
┌──────────────────────────────── PIPELINE (pipeline/runner.py) ─────────────────────────────────┐
│ profile ─► discovery ─► screening ─► investigation ─► application ─► report                     │
│              ▲  loops      │            ▲ loops          ▲ adversarial loops                    │
│              │             │            │                │                                      │
│          Checkpoints (pipeline/checkpoint.py): every named step is persisted and skippable      │
└──────┬────────────┬──────────────┬──────────────┬──────────────┬───────────────────────────────┘
       ▼            ▼              ▼              ▼              ▼
  Orchestrator   Searcher       Analyser       Adapter       Evaluator        (agents/*.py)
       └────────────┴──────────────┴──────┬───────┴──────────────┘
                                          ▼
                       LLM ROUTER (llm/client.py): roles → fallback chains → providers
                       key pools · RPM limiter · 429 rotation · cache · JSON self-repair
                                          │
          ┌───────────────────────────────┼──────────────────────────────────┐
          ▼                               ▼                                  ▼
  SEARCH (search/providers.py)   FETCH (search/fetch.py)        KNOWLEDGE BASE (rag/store.py, SQLite)
  ddgs/Tavily/Brave/Serper/      robots.txt, delays,            documents, chunks+vectors, FTS5,
  SearXNG + cache                trafilatura, Playwright        facts, dossiers, offers, graph,
                                                                history, checkpoints, caches
```

### 5.2 Data contracts

Every arrow between agents carries a Pydantic model from `models.py`:

| Producer → consumer | Object |
|---|---|
| Orchestrator → everyone | `CandidateSummary`, `SearchPlan` |
| Searcher → pipeline | `QueryBatch` |
| Analyser → pipeline/KB | `OfferExtraction` (offers + `AnalyserFeedback`), `FactExtraction`, `CompanyDossier` |
| Orchestrator → workers | `PhaseReview` (sufficient?, missing, ignore, feedback, methodology) |
| Orchestrator → screening | `OfferAssessmentBatch` |
| Adapter → evaluator | `ApplicationDraft` |
| Evaluator → adapter/orchestrator | `EvaluationPanel` |
| Orchestrator → report | `FinalVerdict` |

Typed contracts make the system **testable** (a fake LLM just has to return valid objects), **checkpointable**
(`model_dump()` gives JSON) and **token-efficient** (`agents/base.py::dump` drops empty fields).

### 5.3 The workflow, phase by phase

1. **Profile.** The profile is indexed in the RAG store; the orchestrator writes a `CandidateSummary` (target
   profiles with keywords) and a `SearchPlan` (methodology, seed queries, sources, things to avoid), taking past
   queries into account.
2. **Discovery** (nested loops, Part 7). Searcher writes queries → search API → top pages fetched, cleaned,
   indexed and compressed → analyser extracts offers and gives feedback → after `search_depth` iterations the
   orchestrator reviews coverage and either stops or sends instructions for another round.
3. **Screening.** Code applies hard filters (excluded companies/keywords, companies already excluded in previous
   runs). A cheap **embedding pre-ranking** (offer text vs. candidate summary, no LLM) selects the most promising
   offers; the orchestrator scores them in batches of six (`match_score`, `passes_conditions`, violated conditions).
4. **Investigation** (per company, nested loops). Starting from the stored dossier if the company is already known,
   the orchestrator lists missing information; the searcher writes targeted queries; the analyser extracts facts
   with sources and consolidates the dossier. Companies that are non-compliant with the user's rules or have a high
   scam risk are marked `excluded` (and skipped in future runs).
5. **Application** (adversarial loop). The adapter drafts a CV and letter from retrieved profile evidence + dossier
   + lessons learned; the evaluator panel scores it; the adapter revises; the best version is kept. The orchestrator
   then estimates probabilities and a targeting strategy; a lesson is saved for next time.
6. **Report.** Markdown/HTML/CSV documents for the user (`reporting/writer.py`).

### Exercises (Part 5)

1. Which tables does a second run read that a first run does not? Trace them in `runner.py`.
2. Why are hard filters implemented in code rather than by the LLM? Give one advantage of each approach.

---

<a id="part-6"></a>
## Part 6. The five agents in detail

All prompts are in `prompts.py`. They follow the same template: **one role sentence, numbered rules, data in
XML-like tags** (`<offer>…</offer>`, `<sources>…</sources>`). Tags help the model separate instructions from data and
reduce *prompt injection* risks from web pages ("ignore your instructions…" inside a page is just data inside
`<source>`).

### 6.1 Orchestrator — plan, supervise, judge

* **Tasks:** candidate summary, search plan, discovery review, offer assessment, dossier review, final verdict.
* **Why the strongest model:** its decisions steer everything else; errors here propagate.
* **Key design:** reviews return a `PhaseReview` with an explicit boolean `sufficient`. A boolean stopping signal
  is easier to act on than prose.

### 6.2 Searcher — turn goals and feedback into queries

* **Inputs:** plan, feedback from analyser and orchestrator, **past queries with their usefulness**.
* **Output:** `QueryBatch`. The code deduplicates against history (`searcher.py::_dedupe`), so even a weak model
  cannot waste calls repeating itself.
* **Cheap model** is enough: short prompts, short outputs.

### 6.3 Analyser — from raw web to structured knowledge

* Extracts **offers** (title, company, requirements, stack, contact, source URL) and **facts** (category,
  statement, sentiment ∈ [−1,1], confidence ∈ [0,1], source).
* **Feedback channel** to the searcher: `useful_ratio`, `missing`, `suggestions`. This is the inner
  feedback-action loop.
* **Consolidation** merges new facts into the dossier: deduplicate, resolve contradictions by source reliability,
  keep "unknown" when unknown. Rule 3 of `ANALYSER_DOSSIER` is important: the ethics verdict is judged **only
  against the user's written rules**, never against rules the model invents.

### 6.4 Adapter — tailoring with RAG

* **Inputs:** offer, dossier, candidate summary, **retrieved evidence** (top-8 profile chunks for a query built from
  the offer requirements, the offer stack and the company stack), past lessons, and in revision rounds the previous
  draft plus the evaluator's feedback.
* **Anti-fabrication rule:** use only facts from the evidence. The ATS keyword strategy ("mirror the offer's
  keywords") is allowed **only when the candidate really has the skill**.
* Outputs `highlighted_projects` with *why* each project was chosen: the system explains its choices.

### 6.5 Evaluator — the adversarial recruiter panel

* Plays several **personas** (configurable: HR recruiter, Tech Lead, Hiring Manager), each with score, decision,
  strengths, weaknesses, improvements.
* Receives the profile evidence **for verification only** and must list `unsupported_claims`: a guard against the
  adapter's hallucinations. The report shows them prominently.
* Low temperature, and ideally **a different model family** from the adapter, to reduce shared biases.

### Exercises (Part 6)

1. Write a sixth agent, the **Interview Coach**, that produces likely interview questions from the dossier and the
   offer. Which data contract do you need? Where in the pipeline should it run?
2. Find a sentence in `prompts.py` that mitigates hallucination and explain the failure it prevents.

---

<a id="part-7"></a>
## Part 7. Feedback-action loops: formalising the idea

### 7.1 From intuition to known concepts

The project specification invents the term **feedback-action loop**: *"an agent giving feedback to another agent,
so that the other agent can act on the feedback, and then it gives the results of its actions back to the first
agent, and so on."* This is an excellent intuition, and it corresponds to well-studied ideas:

* **Generator–critic / iterative refinement**: Self-Refine (Madaan et al., 2023) has a model critique and revise
  its own output; Reflexion (Shinn et al., 2023) stores verbal feedback in memory to improve later attempts.
* **Hierarchical supervision**: a manager agent evaluates workers' outputs and re-plans (orchestrator–workers).
* In control theory terms: a **closed-loop controller** — measure the output, compare with a goal, correct.

### 7.2 The three loops of the system

```
OUTER (supervision_depth)      ORCHESTRATOR reviews phase result ─► sufficient? stop : feedback
   └── INNER (search_depth)        SEARCHER writes queries ─► search ─► ANALYSER extracts + feedback
ADVERSARIAL (adversarial_depth)  ADAPTER drafts ─► EVALUATOR scores/criticises ─► ADAPTER revises
```

Pseudocode of discovery (`Pipeline.phase_discovery`):

```python
feedback = []
for s in range(supervision_depth):                 # outer loop
    for d in range(search_depth):                  # inner loop
        queries  = searcher(plan, feedback, past_queries)
        results  = search(queries)
        offers, fb = analyser(results)             # action + feedback
        feedback += fb
    review = orchestrator.review(offers, feedback) # supervision
    if review.sufficient:
        break                                      # early stopping
    feedback += review.feedback + review.missing
```

Pseudocode of the adversarial loop (`Pipeline.phase_apply`):

```python
best = None
for r in range(adversarial_depth):
    draft = adapter(offer, dossier, evidence, previous=draft, critique=panel)
    panel = evaluator(draft)
    best  = max(best, (panel.average, draft))       # keep the best, not the last
    if panel.average >= target_score:
        break
```

### 7.3 Two subtleties worth remembering

1. **Refinement is not monotonic.** A revision can be worse than its predecessor (the model over-corrects, or the
   critic is noisy). Always **keep the best** version, not the last one.
2. **Stopping criteria matter more than depth.** Early stopping (`sufficient`, `target_score`) saves most of the
   budget on easy cases while allowing depth on hard ones.

### 7.4 Hyper-parameters as a computational budget

Because the structure is fixed, we can bound the number of LLM calls. Let
$S$ = `supervision_depth`, $D$ = `search_depth`, $Q$ = `queries_per_round`, $I$ = `investigation_depth`,
$A$ = `adversarial_depth`, $C$ = companies investigated, $P$ = applications, $O$ = offers assessed.

$$
\begin{aligned}
N_{\text{profile}} &= 2\\
N_{\text{discovery}} &\le S\,D\,(1+Q) + S\\
N_{\text{screening}} &= \lceil O/6 \rceil\\
N_{\text{investigation}} &\le C\,\big[S\,I\,(1+Q+1) + S\big]\\
N_{\text{application}} &\le P\,(2A+1)
\end{aligned}
$$

With the defaults ($S{=}2, D{=}2, Q{=}3, I{=}1, A{=}2, C{=}P{=}4, O{=}25$):
$2 + 18 + 5 + 4\cdot(10+2) + 4\cdot5 = 93$ calls at most; early stopping usually brings it down to ~50–70 (the
offline demo makes 49). This formula is what lets you choose hyper-parameters **under a quota** (e.g. a free tier
with a daily request cap) — the "second level → third level" scaling of the specification becomes a quantitative
decision.

### Exercises (Part 7)

1. Derive $N_{\text{investigation}}$ from the code of `phase_investigate` (note: the first round of an unknown company
   skips the review).
2. Plot the panel score across rounds for 10 applications with a real model. Is improvement monotonic? After how
   many rounds does it plateau?

---

<a id="part-8"></a>
## Part 8. Context engineering: fitting the world into a window

"Context engineering" is the discipline of deciding **what goes into each prompt**. Techniques used, from the most
to the least aggressive compression:

| Technique | Typical reduction | Where |
|---|---|---|
| **Structured consolidation** (dossier instead of pages) | 20 000 → 600 tokens | `Analyser.consolidate_dossier` |
| **Contextual compression** (keep only passages similar to the query) | 3 000 → 900 tokens per page | `Pipeline._best_passages` |
| **Retrieval with a budget** (top-k + MMR, stop at N tokens) | whole profile → 8 chunks | `format_hits(budget_tokens)` |
| **Compact serialisation** (no empty fields, no whitespace) | −20–40 % | `agents/base.py::dump` |
| **Compact schema hints** | ~3× smaller than JSON Schema | `schema_hint` |
| **Summaries of lists** (titles only for reviews) | 60 offers → 60 lines | `Orchestrator.review_discovery` |

Two principles:

* **Faithfulness over brevity.** A short context that drops the decisive fact is worse than a long one. That is why
  dossiers keep *evidence* next to every judgement and keep `open_questions` for unresolved contradictions, and why
  facts are stored separately with sources.
* **Position matters.** Models attend best to the beginning and end of long prompts (Liu et al., 2023). Instructions
  go in the system prompt; the most important data (the offer) comes first in the user prompt.

---

<a id="part-9"></a>
## Part 9. Reliability engineering for LLM applications

LLM calls are **slow, rate-limited, sometimes failing and non-deterministic**. Production systems handle this with
classical distributed-systems techniques.

### 9.1 Rate limiting and key rotation

Providers limit requests per minute (RPM), tokens per minute (TPM) and requests per day (RPD). The router keeps,
per API key, a **sliding window** of call timestamps; a key with ≥ RPM calls in the last 60 s is skipped
(`ProviderPool.acquire`). On HTTP 429 the key enters a **cool-down** (from the `retry-after` header, or one hour if
the message mentions a *daily* quota) and the next key/model is tried. If every target is cooling down, the router
sleeps until the earliest one is free, within `max_wait_seconds`.

Important detail for students: **quotas are attached to the account/project, not always to the key.** For Gemini,
limits apply per Google Cloud project, so several keys created in the same project share the same quota. Pooling
keys from *different* people (as the specification proposes) does add capacity.

### 9.2 Retries, back-off and fallbacks

Transient errors (timeouts, 5xx) are retried with **exponential back-off with jitter**
(`sleep(2^n + random())`), which avoids synchronised retry storms. Permanent errors (404 model not found, 401
invalid key) skip immediately to the next target in the role's chain.

### 9.3 Caching and idempotency

The cache key is a hash of *(messages, temperature, JSON mode)* (`LLMRouter._cache_key`). Deliberately, **the model
name is not in the key**: if a run resumes on a fallback model, questions already answered are reused. Invalid
answers are removed from the cache so they are not replayed. Search results are cached for 7 days.

### 9.4 Checkpointing

The workflow is cut into **named steps** (`discovery:s0:d1`, `company:atlas:review1`, `apply:<offer>:r0`, …).
`Checkpoints.run(step, fn)` returns the stored result if the step is done; otherwise it runs `fn` and persists the
result. Two rules make this correct:

1. A step's output must be **JSON-serialisable** and contain everything later steps need.
2. Side effects (writing offers/facts to the KB) must be **idempotent** — offers are upserted by key and facts by a
   content hash, so replaying a half-finished step does not create duplicates.

The test `tests/test_pipeline.py::test_crash_and_resume_reuses_finished_work` simulates a crash in the middle of
the application phase and verifies that resuming does not redo discovery or investigation.

### 9.5 Observability

Every agent request/response, LLM call (model, tokens, latency), cache hit, failed fetch and checkpoint is
appended to `data/traces/<run_id>.jsonl`, and token usage per role is summarised in `usage.json`. When results look
wrong, the trace answers "which agent saw what and said what?".

### Exercises (Part 9)

1. Replace the sliding-window limiter by a **token bucket**. When would the two behave differently?
2. Add a **TPM** limiter using `approx_tokens` of each prompt. Test it with the fake client of `tests/test_router.py`.

---

<a id="part-10"></a>
## Part 10. Hardware analysis: can a laptop run this locally?

A recurring question in the specification is whether local models are viable on an **Intel i5 8th gen, 16 GB RAM,
no discrete GPU**. Let us answer it from first principles, then check against measurements.

### 10.1 Quantisation

A model with $N$ parameters stored in 16-bit floats needs $2N$ bytes: 16 GB for an 8B model, too much for this
laptop. **Quantisation** stores weights in ~4–5 bits (e.g. GGUF `Q4_K_M`), about 0.55–0.6 bytes/parameter:
a 4B model ≈ 2.5 GB, an 8B model ≈ 5 GB. Quality loss at 4-bit is small for most tasks.

### 10.2 Two phases with different bottlenecks

**Generation (decode) is memory-bound.** To produce one token, the CPU must read *all* weights once. Hence

$$\text{tokens/s}_{\text{decode}} \approx \frac{\text{effective memory bandwidth}}{\text{model size in bytes}}.$$

Dual-channel DDR4-2400 gives 38 GB/s theoretical, ~20–25 GB/s effective (single-channel laptops: half). For a 4B
Q4 model (2.5 GB): $22/2.5 \approx 9$ tok/s; for an 8B model (5 GB): ≈ 4 tok/s.

**Prompt processing (prefill) is compute-bound.** Reading a prompt of $T$ tokens costs about $2NT$ floating-point
operations. A 4-core AVX2 CPU at ~3 GHz peaks around $4 \times 3\cdot10^9 \times 32 \approx 380$ GFLOP/s in theory,
realistically ~50–150 GFLOP/s with quantised kernels and thermal throttling. For a 4B model:
$2 \times 4\cdot10^9 = 8$ GFLOP per token → roughly **10–20 tok/s** of prompt processing.

### 10.3 Checking against measurements

Published CPU-only tests on an i5 laptop with UHD 620 graphics report: Phi-4-mini (3.8B) 6.9 tok/s, Granite 3B
≈ 8.5–9 tok/s, 7–8B models 3–4 tok/s, 0.6–1B models 18–35 tok/s (It's FOSS, 2026). The memory-bandwidth model
predicts these numbers well. Run `jobhunter bench-local` to measure your own machine.

### 10.4 What this means for the project

A typical agent call: 3 000 prompt tokens + 700 generated tokens. With a 4B model:
$3000/15 + 700/8 \approx 200 + 90 \approx 290$ s ≈ **5 minutes**. With ~70 calls per run → **~5–6 hours**, during which
the laptop is hot and nearly unusable; an 8B model roughly doubles that. A cloud API answers the same call in
2–20 s.

Then **quality**: small models make more JSON errors, follow long multi-rule prompts less faithfully, and write
weaker French prose. RAG cannot fix this — *retrieval supplies knowledge, not reasoning capacity*.

**Engineering decision taken:** cloud models for the five agents; a **local embedding model** (fast, free, private
and good enough at ~220 MB); local LLMs (Ollama) only as the last fallback in each chain and for fully offline
experiments. This is an instance of a general rule: *place each computation where its cost/quality ratio is best.*

### Exercises (Part 10)

1. Using the formulas, predict decode speed for a 1.7B model on your laptop, then measure it. Explain the gap.
2. Why does a GPU with 8 GB of VRAM change the picture so much? Redo the computation with 300 GB/s of bandwidth.

---

<a id="part-11"></a>
## Part 11. Evaluating the system

### 11.1 Testing the plumbing with a fake LLM

LLM outputs vary, so tests that call real models are slow, costly and flaky. The project separates two questions:

* **Does the system work?** (routing, loops, checkpoints, storage, reports) → tested with a **deterministic fake
  LLM** (`llm/mock.py`) and a **fake web** of four fictional companies (`search/mock.py`): a good company, a start-up
  with high pressure, a betting company (fails the example no-gambling rule) and a scam. The suite
  (`pytest`, ~2 s) checks that the betting company and the scam are excluded, that resuming after a crash reuses finished work,
  that a second run starts from memory and never repeats a query, and that knowledge export/import works.
* **Is the output good?** → requires evaluation with real models (below).

### 11.2 Evaluating quality

| Component | Metric | How to build the test set |
|---|---|---|
| Discovery | recall/precision of relevant offers | label 50 search results by hand |
| Fact extraction | % facts supported by their source | sample 100 facts, check the URL |
| Dossier | field accuracy, "unknown" honesty | compare with what you know about 10 companies |
| Adapter | unsupported-claim rate; human preference vs. your own CV | blind comparison by classmates |
| Evaluator | agreement with real recruiters | ask 2–3 professionals to score the same CVs |
| Probabilities | **calibration** (Brier score) | record real outcomes of your applications |

### 11.3 LLM-as-a-judge and its biases

Using an LLM as evaluator (Zheng et al., 2023) is cheap and correlates with human judgement, but has known biases:
**self-preference** (favouring text from its own model family), **verbosity** (longer = better), **position**
(order effects) and **leniency**. Mitigations used: a different model family for the evaluator by default, explicit
rubric and calibration rule ("80+ means you would clearly invite this candidate"), low temperature, and a separate
`unsupported_claims` check.

### 11.4 Calibration of probabilities

LLMs are poorly calibrated when asked for probabilities. The report therefore shows the LLM estimate next to a
**transparent heuristic baseline** (`pipeline/scoring.py`): interview probability grows with the square of panel
quality and with match score; acceptance is a fraction of interviews; PFE-to-hire comes from the dossier level.
Neither is "true". The honest way forward is to log real outcomes and fit a calibration model (e.g. logistic
regression from panel score and match score to the observed interview rate) — a good student project.

---

<a id="part-12"></a>
## Part 12. Ethics, law and safety

* **Scraping and terms of service.** The specification proposed "undetected" browsers and automatic CAPTCHA
  solving. The project deliberately does **not** do this: it violates search engines' and job boards' terms of
  service, can be illegal in some jurisdictions, and is an unwinnable arms race. It uses official search APIs, reads
  public pages politely (robots.txt, delays, an honest user-agent) and falls back to snippets when blocked. This is
  both the ethical and the *engineering* choice: stable APIs beat fragile scrapers.
* **Privacy.** The master profile contains personal data. It stays local and is sent only to the LLM providers you
  choose; read their data-retention policies. `kb export` never includes the profile, CVs or runs.
* **Honesty of applications.** Generated CVs must not contain invented claims; the adapter is constrained to the
  evidence and the evaluator flags unsupported claims. The user remains responsible for proofreading.
* **User-defined ethics.** The ethics verdict applies *only the rules the user wrote* (e.g. avoiding gambling
  or tobacco companies). The system does not impose a moral framework; it makes the user's own criteria checkable
  and shows the evidence.
* **Bias.** A simulated recruiter inherits biases from its training data (names, schools, gender). Its scores are
  advice, not truth.
* **Prompt injection.** Web pages are untrusted input. Wrapping them in data tags and never letting the analyser
  execute instructions found in pages reduces (but does not eliminate) the risk.

---

<a id="part-13"></a>
## Part 13. Limitations, future work and exercises

### 13.1 Known limitations

* Job boards that block bots (LinkedIn, Indeed) are only seen through search snippets.
* Probabilities are uncalibrated estimates.
* Sequential execution: one LLM call at a time (simpler, and friendlier to free-tier limits).
* The knowledge graph is shallow (no community summaries).
* No user interface beyond the CLI and generated documents.

### 13.2 Ideas for the "third level" of the specification

* **Scheduling and MLOps:** a weekly cron job (`jobhunter run`), monitoring of quotas, cost dashboards from the
  `usage` table, alerts for new high-match offers.
* **Parallelism:** investigate companies concurrently with a global rate limiter.
* **A cross-encoder re-ranker** after hybrid retrieval.
* **Full GraphRAG:** LLM-extracted entities, community detection, community summaries.
* **Calibration from outcomes** (§11.4).
* **A web UI** (Streamlit/Gradio) to edit the profile, launch runs and read reports.
* **Port to LangGraph** and compare: what does the framework give you, what does it hide?

### 13.3 Graded exercises

* ★ Add a new search provider (e.g. Exa) by implementing `SearchProvider.search`.
* ★ Add `excluded_locations` to `UserConditions` and enforce it in `_hard_filter`; add a test.
* ★★ Write the Interview Coach agent (§6) and add its output to each application folder.
* ★★ Add a TPM limiter to the router (§9) with unit tests.
* ★★ Implement Brier-score tracking: a command `jobhunter outcome <offer_key> interview|rejected` and a report of
  calibration.
* ★★★ Replace the analyser's per-query calls with a single batched call per round; measure the effect on cost and
  extraction quality.
* ★★★ Implement community summaries over the `relations` graph and use them in `kb ask`.

---

<a id="part-13b"></a>
## Part 13b. Observing a multi-agent system: the GUI's live dashboard

A multi-agent run is a long, mostly invisible process. The graphical interface (`jobhunter gui`) makes it
observable without changing how the agents work, using the **observer pattern**:

* The core code only **emits events**: `Tracer.log()` (already used for the trace file) and a small `emit()` helper
  call every function registered in `utils.TRACE_HOOKS`; `console.log()` also feeds `utils.LOG_HOOKS`. Events
  include `phase`, `step_start`, `agent_request`, `llm_start`, `llm_call` (with tokens), `rate_wait`,
  `key_cooldown`, `ratelimit` (quota headers returned by the provider), `web_search`, `pages_fetched`,
  `company_done`, `application_done`, `run_end`.
* `gui/monitor.py` subscribes to these events and folds them into a **state snapshot** (status of each agent,
  cumulative tokens, counters, quotas), while a separate thread samples **CPU, RAM and network** with `psutil`.
* The browser page reads the snapshot twice per second and NiceGUI pushes only the changes over a websocket.

Three design choices worth discussing in a report:

1. **Loose coupling.** The pipeline does not import the GUI. Removing the GUI, or adding another observer (a
   Prometheus exporter, a Telegram bot…), needs no change in the agents. An observer that raises an exception is
   ignored, so monitoring can never crash a run.
2. **Cooperative cancellation.** Python cannot safely kill a thread. The Stop button sets a flag
   (`utils.CANCEL`); the checkpoint layer checks it before each step, and the rate-limit sleep wakes up on it.
   The run then ends exactly like `Ctrl+C`: marked *interrupted*, resumable, nothing lost. This is only possible
   because the workflow is cut into checkpointed steps (Part 9).
3. **What can and cannot be measured.** Tokens are exact when the provider returns `usage`. The remaining quota is
   exact only for providers that return rate-limit headers (Groq, OpenAI, OpenRouter, Anthropic); for others the
   dashboard shows client-side counts against the limits *you* declare (`rpm`, `rpd`). Being explicit about the
   source of each number is part of honest monitoring.

**Exercise.** Add a cost estimate: put a price per million input/output tokens per model in `settings.yaml`,
compute it in `Monitor.on_event("llm_call")`, and show it next to the token chart.

<a id="part-14"></a>
## Part 14. Glossary and references

### Glossary

| Term | Definition |
|---|---|
| **Agent** | LLM + role prompt + tools/data + a place in a control loop |
| **ATS** | Applicant Tracking System: software that filters CVs, often by keywords |
| **BM25** | Probabilistic keyword-ranking function used by search engines |
| **Checkpoint** | Persisted result of a named step, enabling resumption |
| **Chunk** | A passage of a document indexed for retrieval |
| **Context window** | Maximum tokens a model processes in one call |
| **Dossier** | Here: the consolidated, fixed-schema summary of a company |
| **Embedding** | Vector representation of a text capturing its meaning |
| **Fallback chain** | Ordered list of models tried for a role |
| **Hybrid retrieval** | Combining sparse (keyword) and dense (vector) search |
| **LLM-as-a-judge** | Using an LLM to evaluate outputs |
| **MMR** | Maximal Marginal Relevance: relevance-diversity trade-off for selection |
| **Prefill / decode** | Reading the prompt / generating tokens: compute-bound / memory-bound |
| **Quantisation** | Storing weights with fewer bits to save memory |
| **RAG** | Retrieval-Augmented Generation |
| **RRF** | Reciprocal Rank Fusion: merges rankings by summing 1/(k+rank) |
| **Self-repair** | Sending a validation error back to the model to fix its output |
| **Temperature** | Sampling parameter controlling randomness |

### References

* Carbonell, J., & Goldstein, J. (1998). *The use of MMR, diversity-based reranking for reordering documents and
  producing summaries.* SIGIR.
* Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal rank fusion outperforms Condorcet and
  individual rank learning methods.* SIGIR.
* Edge, D., et al. (2024). *From Local to Global: A Graph RAG Approach to Query-Focused Summarization.*
  arXiv:2404.16130.
* Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
* Liu, N. F., et al. (2023). *Lost in the Middle: How Language Models Use Long Contexts.* TACL 2024.
* Madaan, A., et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback.* NeurIPS.
* Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
* Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and
  Trends in IR.
* Shinn, N., et al. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning.* NeurIPS.
* Yao, S., et al. (2022). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023.
* Zheng, L., et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS.
* It's FOSS (2026). *Can You Run LLMs Locally Without a GPU? I Tested 8 Models on Linux.*
  https://itsfoss.com/testing-local-llms-without-gpu
* Google (2026). *Gemini API rate limits.* https://ai.google.dev/gemini-api/docs/rate-limits
