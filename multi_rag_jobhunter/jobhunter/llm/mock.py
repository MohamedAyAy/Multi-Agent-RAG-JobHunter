"""A deterministic fake LLM so the whole system can be run and tested offline.

It does not "understand" anything: for each task it parses the tagged data of the
prompt with regular expressions and builds a plausible JSON answer. This is a classic
testing technique for LLM apps: it checks the *plumbing* (routing, loops, checkpoints,
storage, reports) independently of model quality.
"""
from __future__ import annotations

import json
import re


def _tag(text: str, name: str) -> str:
    m = re.search(rf"<{name}>\n?(.*?)\n?</{name}>", text, flags=re.S)
    return m.group(1) if m else ""


def _json(text: str, default):
    try:
        return json.loads(text)
    except Exception:
        return default


KEYWORDS = ["python", "machine learning", "nlp", "sql", "deep learning", "pytorch", "docker", "git",
            "opencv", "airflow", "spark", "statistics", "power bi", "c++", "huggingface", "fastapi"]


class MockLLM:
    def __init__(self, fail_on: dict[str, int] | None = None):
        self.calls: dict[str, int] = {}
        self.fail_on = fail_on or {}  # task -> raise on the n-th call (tests crash/resume)

    def respond(self, task: str, messages: list[dict]) -> str:
        self.calls[task] = self.calls.get(task, 0) + 1
        if self.fail_on.get(task) == self.calls[task]:
            raise RuntimeError(f"simulated crash during {task}")
        user = messages[1]["content"] if len(messages) > 1 else messages[-1]["content"]
        fn = getattr(self, f"t_{task}", None)
        return json.dumps(fn(user) if fn else {}, ensure_ascii=False)

    # ---------------------------------------------------------------- orchestrator
    def t_candidate_summary(self, u: str) -> dict:
        prof = _tag(u, "master_profile")
        name = re.search(r"^#\s+(.+)$", prof, flags=re.M)
        skills = [k for k in KEYWORDS if k in prof.lower()]
        projects = re.findall(r"^###\s+(.+)$", prof, flags=re.M)
        return {"full_name": name.group(1).strip() if name else "Candidate",
                "headline": "Final-year AI engineering student", "education": "Engineering degree (AI)",
                "top_skills": skills[:10], "languages": ["French", "English", "Arabic"],
                "target_profiles": [
                    {"name": "Data Scientist", "keywords": ["stage PFE data science", "PFE machine learning"]},
                    {"name": "Computer Vision Engineer", "keywords": ["PFE computer vision", "stage vision"]},
                    {"name": "Data Engineer", "keywords": ["data engineer junior", "PFE data engineering"]}],
                "key_projects": projects[:5], "contact": ""}

    def t_search_plan(self, u: str) -> dict:
        return {"methodology": "Cover each target profile on job boards first, then company career pages.",
                "target_profiles": ["Data Scientist", "Computer Vision Engineer", "Data Engineer"],
                "locations": ["Casablanca", "Rabat"],
                "seed_queries": ["stage PFE data science Casablanca", "PFE computer vision Rabat",
                                 "data engineer junior CDI Maroc"],
                "preferred_sources": ["rekrute.com", "linkedin.com/jobs"], "avoid": ["senior positions"]}

    def t_review_discovery(self, u: str) -> dict:
        n = int(re.search(r"Offers found so far: (\d+)", u).group(1))
        ok = n >= 5
        return {"sufficient": ok, "quality_score": 8 if ok else 5,
                "missing": [] if ok else ["computer vision offers in Rabat"],
                "ignore": ["unpaid offers"], "feedback": "Look for computer vision / robotics offers.",
                "methodology": ""}

    def t_assess_offers(self, u: str) -> dict:
        offers = _json(_tag(u, "offers"), [])
        out = []
        for o in offers:
            blob = json.dumps(o).lower()
            score = 30 + 10 * sum(k in blob for k in ["python", "machine learning", "nlp", "sql", "pytorch",
                                                     "opencv", "deep learning"])
            out.append({"offer_key": o["offer_key"], "match_score": min(95, score),
                        "best_profile": "Computer Vision Engineer" if "vision" in blob else "Data Scientist",
                        "passes_conditions": True, "violated_conditions": [],
                        "reasons": ["skills overlap"]})
        return {"assessments": out}

    def t_review_dossier(self, u: str) -> dict:
        d = _json(_tag(u, "dossier"), {})
        missing = [f for f in ("overview", "salary_info", "recruitment_process") if not d.get(f)]
        if (d.get("pfe_to_hire") or {}).get("level", "unknown") == "unknown":
            missing.append("PFE to hire rate")
        return {"sufficient": len(missing) <= 1, "quality_score": 9 - 2 * len(missing), "missing": missing,
                "ignore": [], "feedback": "Search employee reviews and intern salary.", "methodology": ""}

    def t_final_verdict(self, u: str) -> dict:
        ev = _json(_tag(u, "evaluations"), [])
        avg = sum(e["score"] for e in ev) / max(1, len(ev))
        d = _json(_tag(u, "dossier"), {})
        hire = {"high": 0.7, "medium": 0.45, "low": 0.2}.get((d.get("pfe_to_hire") or {}).get("level"), 0.35)
        o = _json(_tag(u, "offer"), {})
        return {"p_interview": round(avg / 130, 2), "p_acceptance": round(avg / 260, 2),
                "p_hire_after_pfe": hire, "rationale": f"Average panel score {avg:.0f}.",
                "targeting_strategy": ["Apply by email to the recruiting address within a week.",
                                       "Mention the NLP project in the first paragraph.",
                                       "Follow up after 7 days."],
                "send_to": o.get("contact_email", "")}

    # ---------------------------------------------------------------- searcher
    def t_discovery_queries(self, u: str) -> dict:
        n = int(re.search(r"Write (\d+) new queries", u).group(1))
        pool = ["PFE vision par ordinateur robotique", "stage PFE NLP Casablanca", "offre PFE deep learning Maroc",
                "site:rekrute.com stage data", "internship machine learning Morocco", "PFE MLOps docker"]
        past = _tag(u, "past_queries").lower()
        qs = [q for q in pool if q.lower() not in past][:n]
        return {"queries": [{"query": q, "intent": "find offers"} for q in qs], "reasoning": "coverage"}

    def t_company_queries(self, u: str) -> dict:
        c = _tag(u, "company").strip()
        n = int(re.search(r"Write (\d+) new queries", u).group(1))
        past = _tag(u, "past_queries").lower()
        pool = [f'"{c}" avis employés', f'"{c}" salaire stage PFE', f'"{c}" embauche après PFE',
                f'"{c}" processus recrutement', f'"{c}" arnaque']
        qs = [q for q in pool if q.lower() not in past][:n]
        return {"queries": [{"query": q, "intent": "investigate"} for q in qs]}

    # ---------------------------------------------------------------- analyser
    def t_extract_offers(self, u: str) -> dict:
        src = _tag(u, "sources")
        offers = []
        for block_url, body in re.findall(r'<source id="\d+" url="([^"]+)">(.*?)</source>', src, flags=re.S):
            for b in re.findall(r"OFFER\n(.*?)\nEND", body, flags=re.S):
                f = dict(re.findall(r"^(\w+): ?(.*)$", b, flags=re.M))
                offers.append({"title": f.get("Title", ""), "company": f.get("Company", ""),
                               "location": f.get("Location", ""), "offer_type": f.get("Type", ""),
                               "summary": f.get("Summary", ""),
                               "requirements": [x.strip() for x in f.get("Requirements", "").split(";") if x.strip()],
                               "tech_stack": [x.strip() for x in f.get("Stack", "").split(",") if x.strip()],
                               "contact_email": f.get("Email", ""), "source_url": block_url, "language": "fr"})
        return {"offers": offers, "feedback": {"useful_ratio": 1.0 if offers else 0.0,
                                               "suggestions": ["target robotics companies"],
                                               "missing": [] if offers else ["no offers on these pages"]}}

    def t_extract_facts(self, u: str) -> dict:
        company = _tag(u, "company").strip()
        src = _tag(u, "sources")
        facts, website, emails = [], "", []
        for url, body in re.findall(r'<source id="\d+" url="([^"]+)">(.*?)</source>', src, flags=re.S):
            if f"Company: {company}" not in body:
                continue
            w = re.search(r"Website: (\S+)", body)
            website = website or (w.group(1) if w else "")
            for cat, sent, conf, stmt in re.findall(r"FACT\|(\w+)\|([-\d.]+)\|([\d.]+)\|(.+)", body):
                facts.append({"category": cat, "statement": stmt.strip(), "sentiment": float(sent),
                              "confidence": float(conf), "source_url": url})
                emails += re.findall(r"[\w.+-]+@[\w.-]+\.example", stmt)
        return {"facts": facts, "website": website, "contact_emails": sorted(set(emails)),
                "feedback": {"useful_ratio": 1.0 if facts else 0.0}}

    def t_consolidate_dossier(self, u: str) -> dict:
        d = _json(_tag(u, "current_dossier"), {})
        facts = _json(_tag(u, "new_facts"), [])
        rules = _tag(u, "candidate_ethical_rules")

        def level(sent):
            return "high" if sent > 0.4 else "medium" if sent > -0.1 else "low"

        for f in facts:
            c, s, sent, src = f["c"], f["s"], f["sent"], f["src"]
            d.setdefault("sources", [])
            if src not in d["sources"]:
                d["sources"].append(src)
            if c == "overview":
                d["overview"] = s
            elif c == "size":
                d["size"] = s
            elif c == "salary":
                d["salary_info"] = s
            elif c == "culture":
                d["culture"] = s
            elif c == "recruitment_process":
                d["recruitment_process"] = s
            elif c == "tech_stack":
                d["tech_stack"] = [t.strip(" .") for t in re.split(r"[:,]| and ", s)[1:] if t.strip(" .")]
            elif c == "pfe_hiring":
                d["pfe_to_hire"] = {"level": level(sent), "evidence": s}
            elif c == "work_pressure":
                d["work_pressure"] = {"level": "high" if sent < -0.3 else "medium", "evidence": s}
            elif c in ("scam_signal", "reputation") and sent < -0.5:
                d["scam_risk"] = {"level": "high", "evidence": s}
                d.setdefault("red_flags", []).append(s)
            elif c == "ethics":
                status = "non_compliant" if (sent < -0.5 and rules.strip() and rules.strip() != "none") \
                    else "compliant"
                d["ethics"] = {"status": status, "reasoning": s}
                d["sector"] = d.get("sector") or s.split(":")[-1].split(";")[0].strip()
            if sent > 0.5:
                d.setdefault("green_flags", []).append(s)
        if d.get("scam_risk", {}).get("level", "unknown") == "unknown" and d.get("overview"):
            d["scam_risk"] = {"level": "low", "evidence": "registered company with public activity"}
        return d

    # ---------------------------------------------------------------- adapter / evaluator
    def t_draft_application(self, u: str) -> dict:
        offer = _json(_tag(u, "offer"), {})
        evidence = _tag(u, "candidate_evidence")
        summary = _json(_tag(u, "candidate_summary"), {})
        fb = _json(_tag(u, "evaluator_feedback"), {})
        skills = list(summary.get("top_skills", []))
        gaps = [g for g in fb.get("keyword_gaps", []) if g.lower() in evidence.lower()]
        skills += [g for g in gaps if g.lower() not in {x.lower() for x in skills}]
        skills = list(dict.fromkeys(skills))
        heads = [h.split(" > ") for h in re.findall(r"\[([^\]]+)\]", evidence)]
        projects = [h[-1].strip() for h in heads if len(h) >= 2 and h[-2].strip().lower() == "projects"]
        projects = list(dict.fromkeys(projects))[:3]
        cv = (f"# {summary.get('full_name', 'Candidate')}\n\n**{offer.get('title', '')}** candidate\n\n"
              f"## Skills\n{', '.join(skills)}\n\n## Projects\n" +
              "\n".join(f"- **{p}**" for p in projects) + "\n\n## Education\n" + summary.get("education", ""))
        letter = (f"Madame, Monsieur,\n\nJe souhaite rejoindre {offer.get('company', '')} pour le poste "
                  f"« {offer.get('title', '')} ». Mes projets ({', '.join(projects)}) correspondent à vos besoins."
                  f"\n\nCordialement,\n{summary.get('full_name', '')}")
        return {"target_profile": "Data Scientist", "language": "fr", "cv_markdown": cv,
                "cover_letter_markdown": letter, "email_subject": f"Candidature - {offer.get('title', '')}",
                "highlighted_projects": [{"name": p, "why": "relevant to the offer"} for p in projects],
                "changes_made": [f"added keyword {g}" for g in gaps]}

    def t_evaluate_application(self, u: str) -> dict:
        offer = _json(_tag(u, "offer"), {})
        cv = _tag(u, "cv").lower()
        wanted = [r.lower() for r in offer.get("requirements", []) + offer.get("tech_stack", [])]
        covered = [w for w in wanted if w in cv]
        cov = len(covered) / max(1, len(wanted))
        base = int(50 + 40 * cov)
        personas = [p.strip() for p in _tag(u, "personas").split(",") if p.strip()]
        evals = [{"persona": p, "score": base + d, "decision": "interview" if base + d >= 75 else "maybe",
                  "strengths": [f"covers {', '.join(covered[:3])}"],
                  "weaknesses": [f"missing {w}" for w in wanted if w not in covered][:3],
                  "improvements": ["quantify project results"]}
                 for p, d in zip(personas, (0, 3, -3))]
        return {"evaluations": evals, "unsupported_claims": [],
                "keyword_gaps": [w for w in wanted if w not in covered], "summary": f"coverage {cov:.0%}"}

    def t_answer_question(self, u: str) -> dict:
        ctx = _tag(u, "excerpts")
        urls = re.findall(r"\((mock://[^)]+|https?://[^)]+)\)", ctx)
        return {"answer": ctx[:500] or "I do not know.", "sources": urls[:3]}

    # ---------------------------------------------------------------- assistant
    def t_assistant_plan(self, u: str) -> dict:
        msg = _tag(u, "message")
        low = msg.lower()
        focus = _tag(u, "focus")
        calls = []
        for c in ("Atlas Data Solutions", "Sahara Robotics", "Nimbus Bet", "QuickCash Recrutement"):
            if c.lower().split()[0] in low or (focus != "none" and c in focus and "it" in low.split()):
                calls.append({"tool": "company_dossier", "argument": c})
        if any(w in low for w in ("offer", "offre", "stage", "pfe", "best", "meilleur")):
            calls.append({"tool": "list_offers", "argument": ""})
        if any(w in low for w in ("cv", "letter", "lettre", "score", "panel", "application")):
            calls.append({"tool": "applications", "argument": ""})
        if not calls:
            calls.append({"tool": "search_knowledge", "argument": msg})
        return {"tool_calls": calls[:4], "reasoning": "keyword routing (mock)"}

    def t_assistant_answer(self, u: str) -> dict:
        looks = _tag(u, "lookups")
        # keep readable fact lines only (skip raw JSON dumps), as short bullets
        lines = []
        for ln in looks.replace(" - [", "\n[").splitlines():
            ln = ln.strip().lstrip("- ")
            if not ln or ln.endswith(":") or ln.startswith("## ") or '{"' in ln or ln.startswith("status:"):
                continue
            lines.append("- " + (ln if len(ln) < 220 else ln[:217] + "..."))
        lines = lines[:8]
        urls = re.findall(r"(mock://[^\s)\"',]+|https?://[^\s)\"',]+)", looks)
        return {"answer": "Here is what the knowledge base says:\n\n" + "\n".join(lines) if lines
                else "I found nothing about that yet.",
                "sources": list(dict.fromkeys(urls))[:4],
                "suggestions": ["Which offer should I apply to first?", "What are the red flags of this company?"]}

