"""Transparent heuristic probabilities, shown next to the LLM's estimate.

LLMs are poorly calibrated when asked for probabilities, so we also compute a simple,
explainable baseline. Seeing both helps the user (and students) judge the numbers.
"""
from __future__ import annotations

from ..models import CompanyDossier

HIRE_FACTOR = {"high": 0.7, "medium": 0.45, "low": 0.2, "unknown": 0.35}


def heuristic_probabilities(panel_avg: float, match_score: int, dossier: CompanyDossier) -> dict:
    q = max(0.0, min(1.0, panel_avg / 100.0))
    m = max(0.0, min(1.0, match_score / 100.0))
    # interview chance grows quickly with quality (squared) and is scaled by fit
    p_interview = 0.03 + 0.6 * (q ** 2) * (0.4 + 0.6 * m)
    # roughly half of interviews convert for a well-matched intern
    p_accept = p_interview * (0.35 + 0.3 * m)
    if dossier.scam_risk.level == "high":
        p_accept *= 0.3
    p_hire = HIRE_FACTOR[dossier.pfe_to_hire.level]
    return {"p_interview": round(p_interview, 2), "p_acceptance": round(p_accept, 2),
            "p_hire_after_pfe_given_accepted": p_hire}
