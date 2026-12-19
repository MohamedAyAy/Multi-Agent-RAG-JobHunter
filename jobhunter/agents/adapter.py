"""The ADAPTER: writes the tailored CV + cover letter (this is where RAG matters most:
it retrieves the candidate's most relevant projects for each offer)."""
from __future__ import annotations

from .. import prompts
from ..models import ApplicationDraft, CandidateSummary, CompanyDossier, EvaluationPanel, JobOffer
from ..utils import tag
from .base import Agent, dump


class Adapter(Agent):
    role = "adapter"

    def draft(self, offer: JobOffer, dossier: CompanyDossier, summary: CandidateSummary, evidence: str,
              strategy_notes: list[dict], previous: ApplicationDraft | None = None,
              panel: EvaluationPanel | None = None) -> ApplicationDraft:
        parts = [
            tag("offer", dump(offer)),
            tag("company_dossier", dump(dossier)),
            tag("candidate_summary", dump(summary)),
            tag("candidate_evidence", evidence),
        ]
        if strategy_notes:
            parts.append(tag("lessons_from_past_applications_to_this_company",
                             "\n".join(f"- {n['note']}" for n in strategy_notes[-5:])))
        if previous is not None and panel is not None:
            parts.append(tag("previous_cv", previous.cv_markdown))
            parts.append(tag("previous_cover_letter", previous.cover_letter_markdown))
            fb = {"evaluations": [e.model_dump() for e in panel.evaluations],
                  "unsupported_claims": panel.unsupported_claims, "keyword_gaps": panel.keyword_gaps}
            parts.append(tag("evaluator_feedback", dump(fb)))
        return self.ask(prompts.ADAPTER, "\n\n".join(parts), ApplicationDraft, "draft_application",
                        temperature=0.5)
