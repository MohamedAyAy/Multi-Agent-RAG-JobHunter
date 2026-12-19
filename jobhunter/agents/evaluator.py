"""The EVALUATOR: an adversarial recruiter panel (HR, Tech Lead, Manager)."""
from __future__ import annotations

from .. import prompts
from ..models import ApplicationDraft, CompanyDossier, EvaluationPanel, JobOffer
from ..utils import tag
from .base import Agent, dump


class Evaluator(Agent):
    role = "evaluator"

    def evaluate(self, draft: ApplicationDraft, offer: JobOffer, dossier: CompanyDossier,
                 evidence: str) -> EvaluationPanel:
        user = "\n\n".join([
            tag("personas", ", ".join(self.hyper.personas)),
            tag("offer", dump(offer)),
            tag("company_dossier", dump(dossier)),
            tag("cv", draft.cv_markdown),
            tag("cover_letter", draft.cover_letter_markdown),
            tag("candidate_evidence", evidence),
        ])
        return self.ask(prompts.EVALUATOR, user, EvaluationPanel, "evaluate_application", temperature=0.2)
