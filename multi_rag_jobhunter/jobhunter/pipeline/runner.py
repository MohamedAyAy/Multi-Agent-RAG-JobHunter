"""The workflow: how the agents cooperate, phase by phase.

    PROFILE ──► DISCOVERY ──► SCREENING ──► INVESTIGATION ──► APPLICATION ──► REPORT
                (loops)                      (loops / company)  (adversarial loops)

Feedback-action loops (the notion described in the specification):
  * inner loop  : SEARCHER ⇄ ANALYSER       (search_depth / investigation_depth)
  * outer loop  : ORCHESTRATOR ⇄ workers    (supervision_depth)
  * adversarial : ADAPTER ⇄ EVALUATOR       (adversarial_depth)
"""
from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from ..agents import Adapter, AgentContext, Analyser, Evaluator, Orchestrator, Searcher
from ..config import Settings
from ..llm.client import LLMRouter
from ..models import (ApplicationDraft, CandidateSummary, CompanyDossier, CompanyFact, EvaluationPanel,
                      FinalVerdict, FocusTargets, JobOffer, OfferAssessment, PhaseReview, SearchPlan, UserConditions, slugify)
from ..rag.embeddings import make_embedder
from ..rag.retriever import Retriever, chunk_text, format_hits
from ..rag.store import KnowledgeBase
from ..search.fetch import Fetcher
from ..search.providers import SearchResult, make_search
from .. import utils
from ..utils import Tracer, console, emit
from .checkpoint import Checkpoints
from .scoring import heuristic_probabilities


def sha_short(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:10]


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


def load_conditions(path: str | Path) -> UserConditions:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return UserConditions.model_validate(data)


class Pipeline:
    def __init__(self, settings: Settings, profile_path: str | Path, conditions_path: str | Path,
                 run_id: str | None = None, kb: KnowledgeBase | None = None,
                 skip: list[str] | tuple[str, ...] | set[str] = (), targets: FocusTargets | None = None):
        """``skip``: stages not to run (``discovery``, ``investigation``, ``applications``); on a resumed run
        this cuts a phase short and continues with what was already found.
        ``targets``: focus mode, work only on these offers / companies instead of exploring the web."""
        self.s = settings
        unknown = set(skip) - set(utils.STAGES)
        if unknown:
            raise ValueError(f"unknown stage(s) {unknown}; choose among {utils.STAGES}")
        self.skip = set(skip)
        self.kb = kb or KnowledgeBase(settings.data_dir / "jobhunter.db")
        self.profile_path, self.conditions_path = Path(profile_path), Path(conditions_path)
        self.profile_text = self.profile_path.read_text(encoding="utf-8")
        self.cond = load_conditions(self.conditions_path)

        if run_id and self.kb.query("SELECT id FROM runs WHERE id=?", (run_id,)):
            self.run_id = run_id
            console.log(f"[green]Resuming run {run_id}[/]")
        else:
            self.run_id = run_id or new_run_id()
            self.kb.execute("INSERT INTO runs(id, created_at, status, config, profile_path, conditions_path) "
                            "VALUES (?,?,?,?,?,?)",
                            (self.run_id, time.time(), "running", settings.model_dump_json(),
                             str(self.profile_path), str(self.conditions_path)))
        self.run_started = self.kb.query("SELECT created_at FROM runs WHERE id=?", (self.run_id,))[0]["created_at"]

        self.tracer = Tracer(settings.data_dir / "traces" / f"{self.run_id}.jsonl")
        self.ckpt = Checkpoints(self.kb, self.run_id, self.tracer)
        self.embedder = make_embedder(settings.rag, settings.llm.providers.get("ollama").base_url
                                      if "ollama" in settings.llm.providers else "http://localhost:11434")
        self.retriever = Retriever(self.kb, self.embedder, settings.rag)
        self.llm = LLMRouter(settings, self.kb, self.run_id, self.tracer)
        self.search = make_search(settings.search, self.kb)
        page_store = getattr(self.search.provider, "pages", None)
        self.fetcher = Fetcher(settings.fetch, page_store=page_store)

        ctx = AgentContext(settings, self.llm, self.kb, self.retriever, self.tracer)
        self.orchestrator, self.searcher, self.analyser = Orchestrator(ctx), Searcher(ctx), Analyser(ctx)
        self.adapter, self.evaluator = Adapter(ctx), Evaluator(ctx)
        self.h = settings.hyper
        # focus targets are saved with the run so that a resume works on the same targets
        saved = self.ckpt.get("focus:targets")
        if targets is not None and not targets.empty:
            self.targets: FocusTargets | None = targets
            self.ckpt.save("focus:targets", targets.model_dump())
        else:
            self.targets = FocusTargets.model_validate(saved) if saved else None

    def _skipping(self, stage: str) -> bool:
        """True when the user chose not to run ``stage`` (option) or pressed "skip the rest" (GUI)."""
        if stage in self.skip or stage in utils.SKIP_PHASES:
            if stage not in getattr(self, "_announced", set()):
                self._announced = getattr(self, "_announced", set()) | {stage}
                console.log(f"[yellow]Skipping {stage}: continuing with the results gathered so far[/]")
                emit("phase_skipped", name=stage)
            return True
        return False

    # ================================================================== helpers
    def _best_passages(self, text: str, query: str, max_chars: int) -> str:
        """Contextual compression: keep only the parts of a long page relevant to the query."""
        if len(text) <= max_chars:
            return text
        pieces = chunk_text(text, words=120, overlap=0)
        if len(pieces) <= 1:
            return text[:max_chars]
        q = self.embedder.embed_query(query)
        sims = self.embedder.embed(pieces) @ q
        keep, used = [], 0
        for i in np.argsort(-sims):
            if used + len(pieces[i]) > max_chars:
                continue
            keep.append(i)
            used += len(pieces[i])
        return "\n…\n".join(pieces[i] for i in sorted(keep))

    def _gather(self, query: str, results: list[SearchResult], company_key: str | None = None) -> list[dict]:
        """Fetch the top pages of a result list, index them in the RAG store, and build the
        compressed source list given to the analyser."""
        to_fetch = results[: self.s.search.pages_per_query]
        with ThreadPoolExecutor(max_workers=4) as pool:
            fetched = list(pool.map(self.fetcher.fetch, [r.url for r in to_fetch]))
        pages = {f.url: f for f in fetched}
        n_ok = sum(1 for f in fetched if f.status == "ok")
        emit("pages_fetched", ok=n_ok, failed=len(fetched) - n_ok)
        budget_chars = self.s.rag.context_budget_tokens * 4
        per_source = max(800, budget_chars // max(1, len(results)))
        sources = []
        for r in results:
            f = pages.get(r.url)
            text = f.text if f is not None and f.status == "ok" else ""
            if f is not None and f.status != "ok":
                self.tracer.log("fetch_failed", url=r.url, status=f.status)
            if text:
                self.retriever.index_document(r.url, f.title or r.title, text, kind="web", company_key=company_key)
            else:  # keep at least the snippet in memory
                self.retriever.index_document(r.url, r.title, f"{r.title}\n{r.snippet}", kind="snippet",
                                              company_key=company_key)
            sources.append({"url": r.url, "title": r.title, "snippet": r.snippet,
                            "text": self._best_passages(text, query, per_source) if text else ""})
        return sources

    def _evidence(self, query: str, k: int = 8) -> str:
        """RAG over the candidate's own master profile."""
        hits = self.retriever.search(query, k=k, kinds=["profile"])
        return format_hits(hits, self.s.rag.context_budget_tokens, with_source=False) or self.profile_text[:6000]

    def _web_search(self, query: str, phase: str) -> list[SearchResult]:
        results = self.search.search(query, self.s.search.results_per_query)
        emit("web_search", query=query, phase=phase, results=len(results))
        return results

    def _offers_this_run(self) -> list[JobOffer]:
        return [JobOffer.model_validate_json(r["data"]) for r in self.kb.offers(since=self.run_started)]

    # ================================================================== phase 1: profile
    def phase_profile(self) -> tuple[CandidateSummary, SearchPlan]:
        self.retriever.index_document("profile://master", "Master profile", self.profile_text, kind="profile",
                                      markdown=True)
        summary = CandidateSummary.model_validate(self.ckpt.run(
            "profile:summary",
            lambda: self.orchestrator.summarize_candidate(self.profile_text, self.cond).model_dump()))
        history = [dict(r) for r in self.kb.past_queries("discovery", 25)]
        plan = SearchPlan.model_validate(self.ckpt.run(
            "profile:plan", lambda: self.orchestrator.plan_search(summary, self.cond, history).model_dump()))
        return summary, plan

    # ================================================================== phase 2: discovery
    def _discovery_iteration(self, plan: SearchPlan, summary: CandidateSummary, feedback: list[str],
                             first: bool) -> dict:
        past = [dict(r) for r in self.kb.past_queries("discovery", 40)]
        n = self.h.queries_per_round
        if first and plan.seed_queries:
            queries = [q for q in plan.seed_queries if q.lower() not in {p["query"].lower() for p in past}][:n]
        else:
            queries = []
        if len(queries) < n:
            batch = self.searcher.discovery_queries(plan, feedback, past, n - len(queries))
            queries += [q.query for q in batch.queries]
        out_feedback, new_offers = [], 0
        for q in queries:
            results = self._web_search(q, "discovery")
            if not results:
                self.kb.log_query(self.run_id, "discovery", q, 0, 0)
                out_feedback.append(f"Query '{q}' returned no results.")
                continue
            sources = self._gather(q, results)
            ext = self.analyser.extract_offers(q, sources, summary, self.cond)
            for o in ext.offers:
                if not o.company.strip() or not o.title.strip():
                    continue
                o.source_url = o.source_url or results[0].url
                if self.kb.upsert_offer(o.key, o.company_key, o.model_dump()):
                    new_offers += 1
                self.kb.relate(o.company, "offers", o.title, o.source_url)
                if o.location:
                    self.kb.relate(o.company, "located_in", o.location, o.source_url)
                for sk in o.requirements[:8] + o.tech_stack[:8]:
                    self.kb.relate(o.title, "requires", sk, o.source_url)
            self.kb.log_query(self.run_id, "discovery", q, len(results), len(ext.offers))
            fb = ext.feedback
            out_feedback += [f"[{q}] useful={fb.useful_ratio:.0%}"] + fb.suggestions[:3] + \
                            [f"missing: {m}" for m in fb.missing[:2]]
        emit("offers_found", new=new_offers)
        return {"queries": queries, "new_offers": new_offers, "feedback": out_feedback}

    def phase_discovery(self, plan: SearchPlan, summary: CandidateSummary) -> list[JobOffer]:
        feedback: list[str] = []
        for s in range(self.h.supervision_depth):
            if self._skipping("discovery"):
                break
            for d in range(self.h.search_depth):
                if self._skipping("discovery"):
                    break
                res = self.ckpt.run(f"discovery:s{s}:d{d}",
                                    lambda: self._discovery_iteration(plan, summary, feedback, first=(s == d == 0)))
                feedback += res["feedback"]
            offers = self._offers_this_run()
            if self._skipping("discovery"):
                break
            review = PhaseReview.model_validate(self.ckpt.run(
                f"discovery:review{s}",
                lambda: self.orchestrator.review_discovery(plan, self.cond, offers, [{"f": f} for f in feedback],
                                                           s + 1, self.h.supervision_depth).model_dump()))
            console.log(f"Discovery round {s + 1}: {len(offers)} offers, quality {review.quality_score}/10, "
                        f"sufficient={review.sufficient}")
            if review.sufficient:
                break
            feedback.append(f"ORCHESTRATOR: {review.feedback}")
            feedback += [f"ORCHESTRATOR missing: {m}" for m in review.missing]
            feedback += [f"ORCHESTRATOR ignore: {m}" for m in review.ignore]
            if review.methodology:
                plan.methodology = review.methodology
        return self._offers_this_run()

    # ================================================================== phase 2b: focus targets
    def _offers_from_source(self, step: str, source: dict, summary: CandidateSummary) -> list[JobOffer]:
        """Ask the analyser to read one page / pasted text and return the offer(s) it contains."""

        def do() -> list[dict]:
            if source["text"]:
                self.retriever.index_document(source["url"], source["title"], source["text"], kind="web")
            ext = self.analyser.extract_offers("offer chosen by the candidate", [source], summary, self.cond)
            out = []
            for o in ext.offers:
                if o.company.strip() and o.title.strip():
                    o.source_url = o.source_url or source["url"]
                    self.kb.upsert_offer(o.key, o.company_key, o.model_dump())
                    out.append(o.model_dump())
            return out

        return [JobOffer.model_validate(o) for o in self.ckpt.run(step, do)]

    def phase_targets(self, summary: CandidateSummary) -> list[JobOffer]:
        """Focus mode: build the offer list from the user's own links, texts, companies and saved offers."""
        t = self.targets
        assert t is not None
        offers: dict[str, JobOffer] = {}
        for key in t.offer_keys:
            rows = self.kb.query("SELECT data FROM offers WHERE key=?", (key,))
            if rows:
                o = JobOffer.model_validate_json(rows[0]["data"])
                offers[o.key] = o
        for url in t.offer_urls:
            f = self.fetcher.fetch(url)
            src = {"url": url, "title": f.title or url, "snippet": "", "text": f.text[:12000] if f.status == "ok" else ""}
            if not src["text"]:
                console.log(f"[yellow]Could not read {url} ({f.status}); paste the offer text instead[/]")
                continue
            for o in self._offers_from_source(f"focus:url:{sha_short(url)}", src, summary):
                offers[o.key] = o
        for text in t.offer_texts:
            src = {"url": f"user://offer/{sha_short(text)}", "title": "Offer pasted by the candidate",
                   "snippet": "", "text": text[:12000]}
            for o in self._offers_from_source(f"focus:text:{sha_short(text)}", src, summary):
                offers[o.key] = o
        if t.find_company_offers:
            for c in t.companies:
                if self._skipping("discovery"):
                    break
                ctype = " OR ".join(self.cond.offer_types[:2]) or "stage"
                for q in (f'"{c}" {ctype} offre', f'"{c}" recrutement carrières'):
                    def do(q=q, c=c) -> list[dict]:
                        results = self._web_search(q, f"focus:{slugify(c)}")
                        if not results:
                            return []
                        ext = self.analyser.extract_offers(q, self._gather(q, results), summary, self.cond)
                        out = []
                        for o in ext.offers:
                            if slugify(o.company) == slugify(c) and o.title.strip():
                                o.source_url = o.source_url or results[0].url
                                self.kb.upsert_offer(o.key, o.company_key, o.model_dump())
                                out.append(o.model_dump())
                        return out

                    for d in self.ckpt.run(f"focus:company:{slugify(c)}:{sha_short(q)}", do):
                        o = JobOffer.model_validate(d)
                        offers[o.key] = o
        return list(offers.values())

    # ================================================================== phase 3: screening
    def _hard_filter(self, o: JobOffer) -> list[str]:
        why = []
        excluded = {slugify(c) for c in self.cond.excluded_companies}
        if o.company_key in excluded:
            why.append("excluded company")
        blob = f"{o.title} {o.company} {o.summary}".lower()
        why += [f"excluded keyword '{k}'" for k in self.cond.excluded_keywords if k.lower() in blob]
        row = self.kb.get_company(o.company_key)
        if row is not None and row["status"] == "excluded":
            why.append("company previously excluded (ethics/scam)")
        return why

    def phase_screening(self, offers: list[JobOffer], summary: CandidateSummary) -> list[dict]:
        def do() -> list[dict]:
            kept = []
            for o in offers:
                reasons = self._hard_filter(o)
                if reasons:
                    self.kb.set_offer_assessment(o.key, OfferAssessment(
                        offer_key=o.key, passes_conditions=False, violated_conditions=reasons).model_dump())
                else:
                    kept.append(o)
            if not kept:
                return []
            # cheap pre-ranking with embeddings (no LLM call) to choose which offers deserve an LLM look
            profile_vec = self.embedder.embed_query(
                f"{summary.headline} {' '.join(summary.top_skills)} "
                f"{' '.join(p.name for p in summary.target_profiles)}")
            texts = [f"{o.title} {o.summary} {' '.join(o.requirements)} {' '.join(o.tech_stack)}" for o in kept]
            sims = self.embedder.embed(texts) @ profile_vec
            kept = [kept[i] for i in np.argsort(-sims)][: self.h.max_offers_assessed]
            assessments: dict[str, OfferAssessment] = {}
            for b in range(0, len(kept), 6):
                batch = kept[b:b + 6]
                ev = self._evidence(" ".join(o.title + " " + " ".join(o.requirements[:5]) for o in batch), k=6)
                res = self.ckpt.run(f"screening:batch{b // 6}", lambda: self.orchestrator.assess_offers(
                    summary, self.cond, batch, ev).model_dump())
                for a in res["assessments"]:
                    assessments[a["offer_key"]] = OfferAssessment.model_validate(a)
            ranked = []
            for o in kept:
                a = assessments.get(o.key) or OfferAssessment(offer_key=o.key, match_score=0)
                self.kb.set_offer_assessment(o.key, a.model_dump())
                if a.passes_conditions:
                    ranked.append({"offer": o.model_dump(), "assessment": a.model_dump()})
            ranked.sort(key=lambda x: -x["assessment"]["match_score"])
            return ranked

        return self.ckpt.run("screening", do)

    # ================================================================== phase 4: investigation
    def _load_dossier(self, company: str, key: str) -> CompanyDossier:
        row = self.kb.get_company(key)
        if row and row["dossier"] and row["dossier"] != "{}":
            try:
                return CompanyDossier.model_validate_json(row["dossier"])
            except Exception:
                pass
        return CompanyDossier(name=company)

    def _investigate_iteration(self, company: str, key: str, dossier: CompanyDossier, missing: list[str],
                               feedback: str) -> dict:
        past = [dict(r) for r in self.kb.past_queries(f"company:{key}", 40)]
        batch = self.searcher.company_queries(company, dossier, missing, feedback, past, self.h.queries_per_round)
        new_facts: list[CompanyFact] = []
        for pq in batch.queries:
            results = self._web_search(pq.query, f"company:{key}")
            if not results:
                self.kb.log_query(self.run_id, f"company:{key}", pq.query, 0, 0)
                continue
            sources = self._gather(pq.query, results, company_key=key)
            ext = self.analyser.extract_facts(company, pq.query, sources)
            useful = 0
            for f in ext.facts:
                if self.kb.add_fact(key, f.category, f.statement, f.sentiment, f.confidence, f.source_url):
                    new_facts.append(f)
                    useful += 1
            dossier.website = dossier.website or ext.website
            dossier.careers_url = dossier.careers_url or ext.careers_url
            dossier.contact_emails = sorted(set(dossier.contact_emails) | set(ext.contact_emails))
            self.kb.log_query(self.run_id, f"company:{key}", pq.query, len(results), useful)
        if new_facts:
            dossier = self.analyser.consolidate_dossier(dossier, new_facts, self.cond)
        return dossier.model_dump()

    def phase_investigate(self, company: str, seed_offer: JobOffer) -> CompanyDossier:
        key = slugify(company)
        dossier = self._load_dossier(company, key)
        if seed_offer.contact_email and seed_offer.contact_email not in dossier.contact_emails:
            dossier.contact_emails.append(seed_offer.contact_email)
        has_memory = bool(dossier.overview or dossier.sector)
        missing: list[str] = []
        feedback = ""
        for s in range(self.h.supervision_depth):
            if self._skipping("investigation"):
                break  # keep what is known (memory of previous runs + what was found so far)
            if s > 0 or has_memory:  # nothing to review before the first search on an unknown company
                review = PhaseReview.model_validate(self.ckpt.run(
                    f"company:{key}:review{s}",
                    lambda: self.orchestrator.review_dossier(dossier, self.cond, s + 1,
                                                             self.h.supervision_depth).model_dump()))
                if review.sufficient:
                    break
                missing, feedback = review.missing, review.feedback
            for d in range(self.h.investigation_depth):
                if self._skipping("investigation"):
                    break
                dossier = CompanyDossier.model_validate(self.ckpt.run(
                    f"company:{key}:s{s}:d{d}",
                    lambda: self._investigate_iteration(company, key, dossier, missing, feedback)))
        status = "ok"
        if dossier.ethics.status == "non_compliant" or dossier.scam_risk.level == "high":
            status = "excluded"
        self.kb.save_company(key, company, dossier.model_dump(), status)
        if dossier.sector:
            self.kb.relate(company, "in_sector", dossier.sector)
        for t in dossier.tech_stack[:10]:
            self.kb.relate(company, "uses", t)
        return dossier

    # ================================================================== phase 5: application
    def phase_apply(self, offer: JobOffer, assessment: OfferAssessment, dossier: CompanyDossier,
                    summary: CandidateSummary) -> dict:
        tag_ = f"apply:{offer.key}"
        query = " ".join([offer.title, *offer.requirements[:10], *offer.tech_stack[:10], *dossier.tech_stack[:5]])
        evidence = self._evidence(query, k=8)
        notes = self.kb.strategy_notes(offer.company_key)
        draft: ApplicationDraft | None = None
        panel: EvaluationPanel | None = None
        best: tuple[float, ApplicationDraft, EvaluationPanel] | None = None
        scores = []
        for r in range(max(1, self.h.adversarial_depth)):
            if r > 0 and self._skipping("applications"):
                break  # keep the best draft written so far
            res = self.ckpt.run(f"{tag_}:r{r}", lambda: self._apply_round(offer, dossier, summary, evidence, notes,
                                                                          draft, panel, r))
            draft = ApplicationDraft.model_validate(res["draft"])
            panel = EvaluationPanel.model_validate(res["panel"])
            scores.append(round(panel.average))
            console.log(f"  {offer.company} / {offer.title}: round {r + 1} panel score {panel.average:.0f}")
            if best is None or panel.average >= best[0]:
                best = (panel.average, draft, panel)
            if panel.average >= self.h.target_score:
                break
        assert best is not None
        avg, draft, panel = best
        baseline = heuristic_probabilities(avg, assessment.match_score, dossier)
        verdict = FinalVerdict.model_validate(self.ckpt.run(
            f"{tag_}:verdict",
            lambda: self.orchestrator.final_verdict(offer, dossier, panel, assessment.match_score,
                                                    baseline).model_dump()))
        if not verdict.send_to:
            verdict.send_to = (offer.contact_email or (dossier.contact_emails[0] if dossier.contact_emails else "")
                               or offer.apply_url or dossier.careers_url or offer.source_url)
        if not self.ckpt.get(f"{tag_}:noted"):
            weak = [w for e in panel.evaluations for w in e.weaknesses][:3]
            self.kb.add_strategy_note(offer.company_key,
                                      f"{offer.title}: scores {scores}; projects that worked: "
                                      f"{', '.join(p.name for p in draft.highlighted_projects)}; "
                                      f"remaining weaknesses: {'; '.join(weak)}")
            self.ckpt.save(f"{tag_}:noted", True)
        return {"offer": offer.model_dump(), "assessment": assessment.model_dump(), "dossier": dossier.model_dump(),
                "draft": draft.model_dump(), "panel": panel.model_dump(), "verdict": verdict.model_dump(),
                "baseline": baseline, "score_history": scores}

    def _apply_round(self, offer, dossier, summary, evidence, notes, previous, panel, r) -> dict:
        draft = self.adapter.draft(offer, dossier, summary, evidence, notes, previous, panel)
        new_panel = self.evaluator.evaluate(draft, offer, dossier, evidence)
        self.kb.execute("INSERT OR REPLACE INTO applications(run_id, offer_key, round, draft, evaluation, verdict,"
                        " created_at) VALUES (?,?,?,?,?,?,?)",
                        (self.run_id, offer.key, r, draft.model_dump_json(), new_panel.model_dump_json(), None,
                         time.time()))
        return {"draft": draft.model_dump(), "panel": new_panel.model_dump()}

    # ================================================================== main
    def run(self) -> Path:
        from ..reporting.writer import write_report

        t0 = time.time()
        emit("run_start", run_id=self.run_id, started=self.run_started, output_dir=str(self.s.output_dir))
        try:
            emit("phase", name="profile")
            summary, plan = self.phase_profile()
            emit("phase", name="discovery")
            if self.targets is not None:
                offers = self.phase_targets(summary)
                console.log(f"[bold]Focus mode: {len(offers)} offers from your targets[/]")
            else:
                offers = self.phase_discovery(plan, summary)
                console.log(f"[bold]{len(offers)} offers discovered[/]")
            emit("phase", name="screening", offers=len(offers))
            ranked = self.phase_screening(offers, summary)
            console.log(f"[bold]{len(ranked)} offers pass your conditions[/]")
            emit("screened", passing=len(ranked))

            # choose which companies to investigate (best offer per company first)
            focus = self.targets is not None
            max_companies = max(self.h.max_companies, len(self.targets.companies)) if focus else self.h.max_companies
            chosen: list[dict] = []
            companies: list[str] = []
            for item in ranked:
                key = item["offer"]["company"]
                if slugify(key) not in [slugify(c) for c in companies]:
                    if len(companies) >= max_companies:
                        continue
                    companies.append(key)
                chosen.append(item)
            if focus:  # companies you listed are investigated even when no open offer was found
                for c in self.targets.companies:
                    if slugify(c) not in [slugify(x) for x in companies]:
                        companies.append(c)
            emit("phase", name="investigation", companies=companies)
            dossiers: dict[str, CompanyDossier] = {}
            seeds = {slugify(item["offer"]["company"]): JobOffer.model_validate(item["offer"]) for item in chosen}
            for c in companies:
                if slugify(c) in dossiers:
                    continue
                emit("company_start", company=c)
                dossiers[slugify(c)] = self.phase_investigate(c, seeds.get(slugify(c)) or JobOffer(title="", company=c))
                d = dossiers[slugify(c)]
                emit("company_done", company=c, ethics=d.ethics.status, scam=d.scam_risk.level)

            emit("phase", name="application")
            applications = []
            for item in chosen:
                if len(applications) >= self.h.max_applications or self._skipping("applications"):
                    break
                offer = JobOffer.model_validate(item["offer"])
                dossier = dossiers[offer.company_key]
                if self.h.skip_non_compliant and (dossier.ethics.status == "non_compliant"
                                                  or dossier.scam_risk.level == "high"):
                    console.log(f"[yellow]Skipping {offer.company}: ethics={dossier.ethics.status}, "
                                f"scam={dossier.scam_risk.level}[/]")
                    continue
                emit("application_start", company=offer.company, title=offer.title)
                applications.append(self.phase_apply(offer, OfferAssessment.model_validate(item["assessment"]),
                                                     dossier, summary))
                emit("application_done", company=offer.company, title=offer.title,
                     score=applications[-1]["score_history"][-1] if applications[-1]["score_history"] else None)
            emit("phase", name="report")
            out = write_report(self, summary, offers, ranked, dossiers, applications)
            self.kb.execute("UPDATE runs SET status='done' WHERE id=?", (self.run_id,))
            emit("run_end", run_id=self.run_id, status="done", output=str(out))
            console.log(f"[bold green]Done in {time.time() - t0:.0f}s → {out}[/]")
            return out
        except KeyboardInterrupt:
            self.kb.execute("UPDATE runs SET status='interrupted' WHERE id=?", (self.run_id,))
            emit("run_end", run_id=self.run_id, status="interrupted")
            console.log(f"[yellow]Interrupted. Resume with: jobhunter run --resume {self.run_id}[/]")
            raise
        except Exception:
            self.kb.execute("UPDATE runs SET status='failed' WHERE id=?", (self.run_id,))
            emit("run_end", run_id=self.run_id, status="failed")
            console.log(f"[red]Run failed. Fix the problem then resume with: jobhunter run --resume {self.run_id}[/]")
            raise
