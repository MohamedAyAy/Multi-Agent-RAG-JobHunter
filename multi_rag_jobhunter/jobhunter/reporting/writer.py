"""Turn the run's results into documents for the user (Markdown + printable HTML + CSV)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

from ..models import CandidateSummary, CompanyDossier, JobOffer, slugify

if TYPE_CHECKING:  # pragma: no cover
    from ..pipeline.runner import Pipeline

PRINT_CSS = """<style>
body{font-family:Georgia,'DejaVu Serif',serif;max-width:800px;margin:2em auto;line-height:1.45;color:#222}
h1,h2,h3{font-family:'Helvetica Neue',Arial,sans-serif;margin-bottom:.3em}
h1{font-size:1.6em}h2{font-size:1.15em;border-bottom:1px solid #ccc;padding-bottom:2px}
ul{margin-top:.2em}@media print{body{margin:0}a{color:inherit;text-decoration:none}}
</style>"""


def _html(md_text: str, title: str) -> str:
    try:
        import markdown

        body = markdown.markdown(md_text, extensions=["tables", "sane_lists"])
    except ImportError:  # pragma: no cover
        body = "<pre>" + md_text.replace("<", "&lt;") + "</pre>"
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title>{PRINT_CSS}</head>" \
           f"<body>{body}</body></html>"


def _pct(x: float) -> str:
    return f"{round(100 * x)}%"


def company_markdown(d: CompanyDossier, facts: list) -> str:
    lines = [f"# {d.name}", ""]
    meta = [("Website", d.website), ("Careers page", d.careers_url), ("Contact", ", ".join(d.contact_emails)),
            ("Sector", d.sector), ("Size", d.size), ("Locations", ", ".join(d.locations))]
    lines += [f"- **{k}:** {v}" for k, v in meta if v]
    lines += ["", "## Overview", d.overview or "_unknown_", ""]
    if d.products:
        lines += ["**Products / activities:** " + ", ".join(d.products), ""]
    if d.tech_stack:
        lines += ["**Tech stack:** " + ", ".join(d.tech_stack), ""]
    lines += ["## Assessment for a job seeker", "",
              "| Aspect | Level | Evidence |", "|---|---|---|",
              f"| Work pressure | {d.work_pressure.level} | {d.work_pressure.evidence} |",
              f"| PFE → hire chance | {d.pfe_to_hire.level} | {d.pfe_to_hire.evidence} |",
              f"| Scam risk | {d.scam_risk.level} | {d.scam_risk.evidence} |",
              f"| Ethics (your rules) | {d.ethics.status} | {d.ethics.reasoning} |", ""]
    if d.salary_info:
        lines += [f"**Salary info:** {d.salary_info}", ""]
    if d.culture:
        lines += [f"**Culture:** {d.culture}", ""]
    if d.recruitment_process:
        lines += [f"**Recruitment process:** {d.recruitment_process}", ""]
    if d.green_flags:
        lines += ["## Green flags", *[f"- {x}" for x in d.green_flags], ""]
    if d.red_flags:
        lines += ["## Red flags", *[f"- {x}" for x in d.red_flags], ""]
    if d.open_questions:
        lines += ["## Open questions (ask them in the interview)", *[f"- {x}" for x in d.open_questions], ""]
    if facts:
        lines += ["## Collected facts", ""]
        for f in facts[:60]:
            src = f" ([source]({f['source_url']}))" if f["source_url"] else ""
            lines.append(f"- *{f['category']}* (sentiment {f['sentiment']:+.1f}, confidence {f['confidence']:.1f}):"
                         f" {f['statement']}{src}")
    return "\n".join(lines) + "\n"


def evaluation_markdown(app: dict) -> str:
    p, v, b = app["panel"], app["verdict"], app["baseline"]
    o = app["offer"]
    lines = [f"# Evaluation — {o['title']} @ {o['company']}", "",
             f"Score history across rewrite rounds: {app['score_history']}", "",
             "## Probabilities (estimates, not facts)", "",
             "| | LLM estimate | Heuristic baseline |", "|---|---|---|",
             f"| Interview | {_pct(v['p_interview'])} | {_pct(b['p_interview'])} |",
             f"| Acceptance | {_pct(v['p_acceptance'])} | {_pct(b['p_acceptance'])} |",
             f"| Hired after PFE (if accepted) | {_pct(v['p_hire_after_pfe'])} | "
             f"{_pct(b['p_hire_after_pfe_given_accepted'])} |", "",
             f"**Rationale:** {v['rationale']}", "", "## How to target this company",
             *[f"{i}. {s}" for i, s in enumerate(v["targeting_strategy"], 1)], "",
             f"**Send to:** {v['send_to'] or 'unknown'}", ""]
    for e in p["evaluations"]:
        lines += [f"## {e['persona']} — {e['score']}/100 ({e['decision']})",
                  "**Strengths**", *[f"- {x}" for x in e["strengths"]],
                  "**Weaknesses**", *[f"- {x}" for x in e["weaknesses"]],
                  "**Improvements**", *[f"- {x}" for x in e["improvements"]], ""]
    if p.get("unsupported_claims"):
        lines += ["## ⚠ Claims not backed by your profile (check them!)",
                  *[f"- {x}" for x in p["unsupported_claims"]], ""]
    if p.get("keyword_gaps"):
        lines += ["## Missing keywords", ", ".join(p["keyword_gaps"]), ""]
    d = app["draft"]
    if d.get("highlighted_projects"):
        lines += ["## Why these projects were highlighted",
                  *[f"- **{h['name']}**: {h['why']}" for h in d["highlighted_projects"]], ""]
    return "\n".join(lines)


def write_report(pipe: "Pipeline", summary: CandidateSummary, offers: list[JobOffer], ranked: list[dict],
                 dossiers: dict[str, CompanyDossier], applications: list[dict]) -> Path:
    out = pipe.s.output_dir / pipe.run_id
    (out / "companies").mkdir(parents=True, exist_ok=True)
    (out / "applications").mkdir(parents=True, exist_ok=True)

    # ---- companies
    for key, d in dossiers.items():
        facts = [dict(r) for r in pipe.kb.facts(key)]
        md = company_markdown(d, facts)
        (out / "companies" / f"{key}.md").write_text(md, encoding="utf-8")
        (out / "companies" / f"{key}.html").write_text(_html(md, d.name), encoding="utf-8")

    # ---- applications
    for app in applications:
        o, d = app["offer"], app["draft"]
        folder = out / "applications" / f"{slugify(o['company'])}__{slugify(o['title'])[:50]}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "cv.md").write_text(d["cv_markdown"], encoding="utf-8")
        (folder / "cv.html").write_text(_html(d["cv_markdown"], "CV"), encoding="utf-8")
        (folder / "cover_letter.md").write_text(d["cover_letter_markdown"], encoding="utf-8")
        (folder / "cover_letter.html").write_text(_html(d["cover_letter_markdown"], "Cover letter"),
                                                  encoding="utf-8")
        ev = evaluation_markdown(app)
        (folder / "evaluation.md").write_text(ev, encoding="utf-8")
        (folder / "email.txt").write_text(
            f"To: {app['verdict']['send_to']}\nSubject: {d.get('email_subject') or o['title']}\n\n"
            f"(paste or attach cover_letter + cv exported to PDF from the .html files)\n", encoding="utf-8")

    # ---- offers.csv
    assessed = {r["key"]: r["assessment"] for r in pipe.kb.offers(since=pipe.run_started)}
    with (out / "offers.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["company", "title", "type", "location", "match_score", "passes_conditions", "violations",
                    "apply", "source"])
        for o in offers:
            a = json.loads(assessed.get(o.key) or "{}")
            w.writerow([o.company, o.title, o.offer_type, o.location, a.get("match_score", ""),
                        a.get("passes_conditions", ""), "; ".join(a.get("violated_conditions", [])),
                        o.contact_email or o.apply_url, o.source_url])

    # ---- usage
    usage = [dict(r) for r in pipe.kb.query(
        "SELECT role, target, COUNT(*) AS calls, SUM(prompt_tokens) AS prompt_tokens, "
        "SUM(completion_tokens) AS completion_tokens, ROUND(SUM(seconds),1) AS seconds, SUM(cached) AS cached "
        "FROM usage WHERE run_id=? GROUP BY role, target", (pipe.run_id,))]
    (out / "usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")

    # ---- machine-readable results (used by the GUI)
    results = {
        "run_id": pipe.run_id, "created_at": pipe.run_started, "summary": summary.model_dump(),
        "counts": {"offers": len(offers), "passing": len(ranked), "companies": len(dossiers),
                   "applications": len(applications)},
        "applications": [{**app, "folder": f"applications/{slugify(app['offer']['company'])}__"
                                           f"{slugify(app['offer']['title'])[:50]}"} for app in applications],
        "companies": {k: d.model_dump() for k, d in dossiers.items()},
        "ranked": ranked[:60],
        "usage": usage,
    }
    (out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str),
                                      encoding="utf-8")

    # ---- summary
    lines = [f"# Job hunt report — run `{pipe.run_id}`", "",
             f"Candidate: **{summary.full_name or 'you'}** — {summary.headline}", "",
             f"Target profiles: {', '.join(p.name for p in summary.target_profiles)}", "",
             f"- Offers discovered this run: **{len(offers)}**",
             f"- Offers passing your conditions (assessed): **{len(ranked)}**",
             f"- Companies investigated: **{len(dossiers)}**",
             f"- Tailored applications: **{len(applications)}**", "",
             "## Applications", "",
             "| Company | Offer | Panel score | Match | P(interview) | P(accept) | P(hire after PFE) | Send to | Files |",
             "|---|---|---|---|---|---|---|---|---|"]
    for app in sorted(applications, key=lambda a: -a["verdict"]["p_acceptance"]):
        o, v = app["offer"], app["verdict"]
        folder = f"applications/{slugify(o['company'])}__{slugify(o['title'])[:50]}"
        lines.append(f"| {o['company']} | {o['title']} | {app['score_history'][-1] if app['score_history'] else ''}"
                     f" | {app['assessment']['match_score']} | {_pct(v['p_interview'])} | {_pct(v['p_acceptance'])}"
                     f" | {_pct(v['p_hire_after_pfe'])} | {v['send_to']} | [open]({folder}/) |")
    lines += ["", "## Companies", ""]
    for key, d in dossiers.items():
        flag = "⛔ " if d.ethics.status == "non_compliant" or d.scam_risk.level == "high" else ""
        lines.append(f"- {flag}[{d.name}](companies/{key}.md) — {d.sector or 'sector unknown'}; pressure "
                     f"{d.work_pressure.level}; PFE→hire {d.pfe_to_hire.level}; scam risk {d.scam_risk.level}; "
                     f"ethics {d.ethics.status}")
    lines += ["", "## Other matching offers", ""]
    for item in ranked[:30]:
        o, a = item["offer"], item["assessment"]
        lines.append(f"- **{a['match_score']}** — {o['title']} @ {o['company']} ({o['location']}) "
                     f"{o['apply_url'] or o['source_url']}")
    lines += ["", "> Probabilities are model estimates to help you prioritise, not predictions. "
                  "Always re-read the CV and letter: check the 'claims not backed by your profile' section.", ""]
    (out / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    return out
