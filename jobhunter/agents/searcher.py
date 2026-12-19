"""The SEARCHER: turns goals + feedback into good web-search queries."""
from __future__ import annotations

from .. import prompts
from ..models import CompanyDossier, QueryBatch, SearchPlan
from ..utils import tag
from .base import Agent, dump


class Searcher(Agent):
    role = "searcher"

    def discovery_queries(self, plan: SearchPlan, feedback: list[str], past: list[dict], n: int) -> QueryBatch:
        user = "\n\n".join([
            tag("plan", dump(plan)),
            tag("feedback", "\n".join(f"- {f}" for f in feedback[-8:]) or "none yet"),
            tag("past_queries", "\n".join(f"- {p['query']} (results={p['n_results']}, useful={p['n_useful']})"
                                          for p in past) or "none"),
            f"Write {n} new queries.",
        ])
        batch = self.ask(prompts.SEARCHER_DISCOVERY, user, QueryBatch, "discovery_queries")
        return _dedupe(batch, past, n)

    def company_queries(self, company: str, dossier: CompanyDossier, missing: list[str], feedback: str,
                        past: list[dict], n: int) -> QueryBatch:
        user = "\n\n".join([
            tag("company", company),
            tag("dossier_so_far", dump(dossier)),
            tag("missing_information", "\n".join(f"- {m}" for m in missing) or "everything (first round)"),
            tag("orchestrator_feedback", feedback or "none"),
            tag("past_queries", "\n".join(f"- {p['query']}" for p in past) or "none"),
            f"Write {n} new queries.",
        ])
        batch = self.ask(prompts.SEARCHER_COMPANY, user, QueryBatch, "company_queries")
        return _dedupe(batch, past, n)


def _dedupe(batch: QueryBatch, past: list[dict], n: int) -> QueryBatch:
    seen = {p["query"].strip().lower() for p in past}
    out = []
    for q in batch.queries:
        k = q.query.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(q)
    batch.queries = out[:n]
    return batch
