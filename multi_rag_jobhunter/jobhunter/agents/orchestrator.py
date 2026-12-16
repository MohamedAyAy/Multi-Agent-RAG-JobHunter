"""The ORCHESTRATOR: plans, supervises, judges. Uses the strongest model."""
from __future__ import annotations

from .. import prompts
from ..models import (CandidateSummary, CompanyDossier, EvaluationPanel, FinalVerdict, JobOffer,
                      OfferAssessmentBatch, PhaseReview, SearchPlan, UserConditions)
from ..utils import tag, truncate
from .base import Agent, dump


class Orchestrator(Agent):
    role = "orchestrator"

    def summarize_candidate(self, profile_text: str, cond: UserConditions) -> CandidateSummary:
        user = "\n\n".join([tag("master_profile", truncate(profile_text, 24000)), tag("conditions", dump(cond))])
        return self.ask(prompts.ORCHESTRATOR_PROFILE, user, CandidateSummary, "candidate_summary")

    def plan_search(self, summary: CandidateSummary, cond: UserConditions, history: list[dict]) -> SearchPlan:
        user = "\n\n".join([
            tag("candidate_summary", dump(summary)),
            tag("conditions", dump(cond)),
            tag("past_queries", dump(history) if history else "none"),
        ])
        return self.ask(prompts.ORCHESTRATOR_PLAN, user, SearchPlan, "search_plan")

    def review_discovery(self, plan: SearchPlan, cond: UserConditions, offers: list[JobOffer],
                         feedback: list[dict], round_no: int, max_rounds: int) -> PhaseReview:
        brief = [f"{o.title} | {o.company} | {o.location} | {o.offer_type}" for o in offers[:60]]
        user = "\n\n".join([
            tag("plan", dump(plan)),
            tag("conditions", dump(cond)),
            tag("offers_found", "\n".join(brief) or "none"),
            tag("analyser_feedback", dump(feedback[-4:])),
            f"Supervision round {round_no} of {max_rounds}. Offers found so far: {len(offers)}.",
        ])
        return self.ask(prompts.ORCHESTRATOR_REVIEW_DISCOVERY, user, PhaseReview, "review_discovery")

    def assess_offers(self, summary: CandidateSummary, cond: UserConditions, offers: list[JobOffer],
                      evidence: str) -> OfferAssessmentBatch:
        items = [{"offer_key": o.key, "title": o.title, "company": o.company, "location": o.location,
                  "type": o.offer_type, "requirements": o.requirements[:10], "stack": o.tech_stack[:10],
                  "summary": o.summary[:400]} for o in offers]
        user = "\n\n".join([
            tag("candidate_summary", dump(summary)),
            tag("candidate_evidence", evidence),
            tag("conditions", dump(cond)),
            tag("offers", dump(items)),
        ])
        return self.ask(prompts.ORCHESTRATOR_ASSESS, user, OfferAssessmentBatch, "assess_offers")

    def review_dossier(self, dossier: CompanyDossier, cond: UserConditions, round_no: int,
                       max_rounds: int) -> PhaseReview:
        user = "\n\n".join([tag("dossier", dump(dossier)), tag("conditions", dump(cond)),
                            f"Supervision round {round_no} of {max_rounds}."])
        return self.ask(prompts.ORCHESTRATOR_REVIEW_DOSSIER, user, PhaseReview, "review_dossier")

    def final_verdict(self, offer: JobOffer, dossier: CompanyDossier, panel: EvaluationPanel,
                      match_score: int, baseline: dict) -> FinalVerdict:
        scores = [{"persona": e.persona, "score": e.score, "decision": e.decision} for e in panel.evaluations]
        user = "\n\n".join([
            tag("offer", dump(offer)),
            tag("dossier", dump(dossier)),
            tag("evaluations", dump(scores)),
            tag("panel_summary", panel.summary or ""),
            f"Match score: {match_score}/100. Heuristic baseline (for reference): {dump(baseline)}",
        ])
        return self.ask(prompts.ORCHESTRATOR_VERDICT, user, FinalVerdict, "final_verdict")
