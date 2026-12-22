"""Data contracts shared by every agent.

Every message an agent produces is a Pydantic model. This gives us three things:
1. The LLM is told exactly which JSON shape to return (see ``llm.json_utils.schema_hint``).
2. The answer is validated; a malformed answer is sent back to the LLM with the error.
3. Agents talk to each other through typed objects, not free text, which keeps the
   context small and makes checkpoints trivially serialisable (``model_dump``).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, field_validator


def slugify(text: str) -> str:
    """Stable key used to deduplicate companies/offers across runs."""
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    for suffix in ("-sarl", "-sa", "-sas", "-ltd", "-inc", "-group", "-groupe", "-maroc", "-morocco"):
        if text.endswith(suffix) and len(text) > len(suffix) + 2:
            text = text[: -len(suffix)]
    return text or "unknown"


# --------------------------------------------------------------------------- inputs
class UserConditions(BaseModel):
    """Hard and soft constraints written by the user (examples/conditions.yaml)."""

    offer_types: list[str] = Field(default_factory=lambda: ["PFE"])
    locations: list[str] = Field(default_factory=list)
    remote_ok: bool = True
    languages: list[str] = Field(default_factory=lambda: ["fr", "en"])
    excluded_companies: list[str] = Field(default_factory=list)
    excluded_sectors: list[str] = Field(default_factory=list)
    excluded_keywords: list[str] = Field(default_factory=list)
    ethical_rules: list[str] = Field(default_factory=list)
    dealbreakers: list[str] = Field(default_factory=list)
    min_monthly_salary: str | None = None
    notes: str = ""


class TargetProfile(BaseModel):
    name: str = Field(description="profile the candidate can apply as, e.g. 'Data Scientist'")
    keywords: list[str] = Field(default_factory=list, description="search keywords for this profile")
    seniority: str = Field(default="intern", description="intern | junior | ...")


class CandidateSummary(BaseModel):
    full_name: str = ""
    headline: str = ""
    education: str = ""
    top_skills: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    target_profiles: list[TargetProfile] = Field(default_factory=list)
    key_projects: list[str] = Field(default_factory=list, description="project names only")
    contact: str = ""


class SearchPlan(BaseModel):
    methodology: str = Field(description="short strategy the searcher must follow")
    target_profiles: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    seed_queries: list[str] = Field(default_factory=list)
    preferred_sources: list[str] = Field(default_factory=list, description="job boards / sites to target")
    avoid: list[str] = Field(default_factory=list, description="things to ignore")


# --------------------------------------------------------------------------- searcher
class PlannedQuery(BaseModel):
    query: str
    intent: str = Field(default="", description="what this query is expected to find")


class QueryBatch(BaseModel):
    queries: list[PlannedQuery] = Field(default_factory=list)
    reasoning: str = ""


# --------------------------------------------------------------------------- analyser
class JobOffer(BaseModel):
    title: str
    company: str
    location: str = ""
    offer_type: str = Field(default="", description="PFE | pre-embauche | CDI | CDD | stage | other")
    summary: str = Field(default="", description="2-3 sentence summary of the mission")
    requirements: list[str] = Field(default_factory=list)
    tech_stack: list[str] = Field(default_factory=list)
    salary: str = ""
    contact_email: str = ""
    apply_url: str = ""
    source_url: str = ""
    language: str = Field(default="", description="language of the offer: fr | en | ar")
    posted: str = ""

    @property
    def key(self) -> str:
        return f"{slugify(self.company)}::{slugify(self.title)}"

    @property
    def company_key(self) -> str:
        return slugify(self.company)


class AnalyserFeedback(BaseModel):
    useful_ratio: float = Field(default=0.0, description="0..1 share of results that were relevant")
    what_worked: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list, description="concrete advice for the next queries")


class OfferExtraction(BaseModel):
    offers: list[JobOffer] = Field(default_factory=list)
    feedback: AnalyserFeedback = Field(default_factory=AnalyserFeedback)


FactCategory = Literal[
    "overview", "sector", "size", "culture", "work_pressure", "salary", "pfe_hiring",
    "recruitment_process", "reputation", "scam_signal", "ethics", "tech_stack", "contact", "news", "other",
]


class CompanyFact(BaseModel):
    category: FactCategory = "other"
    statement: str
    sentiment: float = Field(default=0.0, description="-1 negative .. +1 positive")
    confidence: float = Field(default=0.5, description="0..1 how reliable the source seems")
    source_url: str = ""

    @field_validator("sentiment", "confidence", mode="before")
    @classmethod
    def _clip(cls, v):  # LLMs sometimes return strings or out-of-range numbers
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.0
        return max(-1.0, min(1.0, v))

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v):
        allowed = set(FactCategory.__args__)  # type: ignore[attr-defined]
        v = str(v or "other").lower().strip().replace(" ", "_")
        return v if v in allowed else "other"


class FactExtraction(BaseModel):
    facts: list[CompanyFact] = Field(default_factory=list)
    website: str = ""
    careers_url: str = ""
    contact_emails: list[str] = Field(default_factory=list)
    feedback: AnalyserFeedback = Field(default_factory=AnalyserFeedback)


# --------------------------------------------------------------------------- orchestrator
class PhaseReview(BaseModel):
    sufficient: bool = False
    quality_score: int = Field(default=5, description="0..10")
    missing: list[str] = Field(default_factory=list)
    ignore: list[str] = Field(default_factory=list)
    feedback: str = Field(default="", description="instructions for the worker agents' next round")
    methodology: str = ""


class OfferAssessment(BaseModel):
    offer_key: str
    match_score: int = Field(default=0, description="0..100 fit between candidate and offer")
    best_profile: str = ""
    passes_conditions: bool = True
    violated_conditions: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class OfferAssessmentBatch(BaseModel):
    assessments: list[OfferAssessment] = Field(default_factory=list)


Level = Literal["low", "medium", "high", "unknown"]


class Judgement(BaseModel):
    level: Level = "unknown"
    evidence: str = ""

    @field_validator("level", mode="before")
    @classmethod
    def _lvl(cls, v):
        v = str(v or "unknown").lower().strip()
        return v if v in ("low", "medium", "high", "unknown") else "unknown"


class EthicsJudgement(BaseModel):
    status: Literal["compliant", "doubtful", "non_compliant", "unknown"] = "unknown"
    reasoning: str = ""

    @field_validator("status", mode="before")
    @classmethod
    def _st(cls, v):
        v = str(v or "unknown").lower().strip().replace("-", "_").replace(" ", "_")
        return v if v in ("compliant", "doubtful", "non_compliant", "unknown") else "unknown"


class CompanyDossier(BaseModel):
    """The *compressed* memory of a company: what every agent reads instead of raw pages."""

    name: str
    website: str = ""
    careers_url: str = ""
    contact_emails: list[str] = Field(default_factory=list)
    sector: str = ""
    size: str = ""
    locations: list[str] = Field(default_factory=list)
    overview: str = ""
    products: list[str] = Field(default_factory=list)
    tech_stack: list[str] = Field(default_factory=list)
    culture: str = ""
    work_pressure: Judgement = Field(default_factory=Judgement)
    salary_info: str = ""
    pfe_to_hire: Judgement = Field(default_factory=Judgement, description="chance an intern gets hired")
    recruitment_process: str = ""
    scam_risk: Judgement = Field(default_factory=Judgement)
    ethics: EthicsJudgement = Field(default_factory=EthicsJudgement)
    green_flags: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- adapter / evaluator
class HighlightedProject(BaseModel):
    name: str
    why: str = ""


class ApplicationDraft(BaseModel):
    target_profile: str = ""
    language: str = "fr"
    cv_markdown: str
    cover_letter_markdown: str
    email_subject: str = ""
    highlighted_projects: list[HighlightedProject] = Field(default_factory=list)
    changes_made: list[str] = Field(default_factory=list, description="what changed vs previous draft")


class PersonaEvaluation(BaseModel):
    persona: str = Field(description="HR | Tech Lead | Manager")
    score: int = Field(default=50, description="0..100")
    decision: Literal["reject", "maybe", "interview"] = "maybe"
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)

    @field_validator("score", mode="before")
    @classmethod
    def _score(cls, v):
        try:
            return int(max(0, min(100, float(v))))
        except (TypeError, ValueError):
            return 50

    @field_validator("decision", mode="before")
    @classmethod
    def _dec(cls, v):
        v = str(v or "maybe").lower().strip()
        return v if v in ("reject", "maybe", "interview") else "maybe"


class EvaluationPanel(BaseModel):
    evaluations: list[PersonaEvaluation] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list, description="claims not backed by the profile")
    keyword_gaps: list[str] = Field(default_factory=list)
    summary: str = ""

    @property
    def average(self) -> float:
        if not self.evaluations:
            return 0.0
        return sum(e.score for e in self.evaluations) / len(self.evaluations)


class FinalVerdict(BaseModel):
    p_interview: float = Field(default=0.0, description="0..1 chance of getting an interview")
    p_acceptance: float = Field(default=0.0, description="0..1 chance of being accepted (PFE/job)")
    p_hire_after_pfe: float = Field(default=0.0, description="0..1 chance of being hired after the PFE")
    rationale: str = ""
    targeting_strategy: list[str] = Field(default_factory=list, description="how to approach this company")
    send_to: str = Field(default="", description="email or URL where to apply")

    @field_validator("p_interview", "p_acceptance", "p_hire_after_pfe", mode="before")
    @classmethod
    def _p(cls, v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.0
        if v > 1.0:  # model answered in percent
            v = v / 100.0
        return max(0.0, min(1.0, v))


class KBAnswer(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------------- focus mode
class FocusTargets(BaseModel):
    """'Exploit' instead of 'explore': work only on offers / companies the user already chose."""

    offer_urls: list[str] = Field(default_factory=list, description="links to job offers")
    offer_texts: list[str] = Field(default_factory=list, description="offers pasted as plain text")
    companies: list[str] = Field(default_factory=list, description="company names to investigate")
    offer_keys: list[str] = Field(default_factory=list, description="offers already in the knowledge base")
    find_company_offers: bool = Field(default=True, description="search open offers at the listed companies")

    @property
    def empty(self) -> bool:
        return not (self.offer_urls or self.offer_texts or self.companies or self.offer_keys)


# ----------------------------------------------------------------------------- assistant (chat)
class ToolCall(BaseModel):
    tool: Literal["search_knowledge", "company_dossier", "list_offers", "applications", "my_profile",
                  "runs_overview"]
    argument: str = Field(default="", description="query, company name or filter text")


class AssistantPlan(BaseModel):
    tool_calls: list[ToolCall] = Field(default_factory=list, description="0 to 4 lookups to run before answering")
    reasoning: str = ""


class AssistantAnswer(BaseModel):
    answer: str = Field(description="Markdown answer for the candidate")
    sources: list[str] = Field(default_factory=list, description="URLs or record names used")
    suggestions: list[str] = Field(default_factory=list, description="2-3 short follow-up questions")

