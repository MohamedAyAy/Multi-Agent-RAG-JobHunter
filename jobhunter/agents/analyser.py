"""The ANALYSER: reads raw pages, extracts structured knowledge, gives feedback to the searcher."""
from __future__ import annotations

from .. import prompts
from ..models import (CandidateSummary, CompanyDossier, CompanyFact, FactExtraction, OfferExtraction,
                      UserConditions)
from ..utils import tag
from .base import Agent, dump


def render_sources(sources: list[dict]) -> str:
    """sources: [{url, title, snippet, text}] -> one prompt block."""
    blocks = []
    for i, s in enumerate(sources, 1):
        body = s.get("text") or ""
        content = ("CONTENT:\n" + body + "\n") if body else ""
        blocks.append(f'<source id="{i}" url="{s["url"]}">\nTITLE: {s.get("title", "")}\n'
                      f'SNIPPET: {s.get("snippet", "")}\n{content}</source>')
    return "\n".join(blocks)


class Analyser(Agent):
    role = "analyser"

    def extract_offers(self, query: str, sources: list[dict], summary: CandidateSummary,
                       cond: UserConditions) -> OfferExtraction:
        user = "\n\n".join([
            tag("search_goal", f"Query: {query}\nTarget profiles: "
                               f"{', '.join(p.name for p in summary.target_profiles)}\n"
                               f"Offer types wanted: {', '.join(cond.offer_types)}\n"
                               f"Locations: {', '.join(cond.locations) or 'any'}"),
            tag("sources", render_sources(sources)),
        ])
        return self.ask(prompts.ANALYSER_OFFERS, user, OfferExtraction, "extract_offers")

    def extract_facts(self, company: str, query: str, sources: list[dict]) -> FactExtraction:
        user = "\n\n".join([tag("company", company), tag("query", query), tag("sources", render_sources(sources))])
        return self.ask(prompts.ANALYSER_FACTS, user, FactExtraction, "extract_facts")

    def consolidate_dossier(self, dossier: CompanyDossier, facts: list[CompanyFact],
                            cond: UserConditions) -> CompanyDossier:
        fl = [{"c": f.category, "s": f.statement, "sent": round(f.sentiment, 1), "conf": round(f.confidence, 1),
               "src": f.source_url} for f in facts]
        user = "\n\n".join([
            tag("current_dossier", dump(dossier)),
            tag("new_facts", dump(fl)),
            tag("candidate_ethical_rules", "\n".join(f"- {r}" for r in cond.ethical_rules) or "none"),
        ])
        new = self.ask(prompts.ANALYSER_DOSSIER, user, CompanyDossier, "consolidate_dossier")
        new.name = dossier.name or new.name
        return new
