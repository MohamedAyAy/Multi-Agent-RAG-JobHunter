"""Offline fake web: four fictional companies, job-board pages and review pages.

Used by ``jobhunter demo`` and the test-suite so the full multi-agent pipeline can run
without internet or API keys. All names, emails and URLs are invented (``.example``).
"""
from __future__ import annotations

import re

from .providers import SearchProvider, SearchResult

COMPANIES = {
    "Atlas Data Solutions": {
        "url": "mock://atlasdata.example",
        "offers": [
            ("Stage PFE Data Scientist - NLP", "Casablanca", "PFE",
             "Python; Machine Learning; NLP; SQL; Git", "Python, PyTorch, HuggingFace, PostgreSQL, Airflow",
             "Build a French/Arabic customer-review classifier and deploy it as an API.", "stages@atlasdata.example"),
            ("Data Engineer Junior (CDI)", "Casablanca", "CDI",
             "Python; SQL; Spark; Docker", "Spark, Airflow, Docker, AWS", "Maintain ETL pipelines.",
             "jobs@atlasdata.example"),
        ],
        "facts": [
            ("overview", 0.3, 0.9, "Atlas Data Solutions is a Moroccan data and AI consultancy founded in 2016 "
                                   "serving retail and telecom clients."),
            ("size", 0.0, 0.8, "About 120 employees, offices in Casablanca and Rabat."),
            ("pfe_hiring", 0.8, 0.7, "Employees report that most PFE interns receive a pre-embauche or CDI offer "
                                     "at the end of their internship."),
            ("salary", 0.4, 0.6, "PFE interns are paid around 4000 MAD per month."),
            ("work_pressure", -0.2, 0.6, "Reviews mention tight deadlines before client deliveries but good "
                                         "work-life balance otherwise."),
            ("culture", 0.6, 0.6, "Mentoring program for interns and weekly tech talks."),
            ("tech_stack", 0.2, 0.8, "Uses Python, PyTorch, HuggingFace, Airflow and PostgreSQL."),
            ("recruitment_process", 0.1, 0.7, "Process: HR call, technical test (Python/SQL), interview with the "
                                              "tech lead."),
            ("ethics", 0.5, 0.8, "Activity: data analytics software and consulting; no gambling or tobacco "
                                 "related products."),
            ("contact", 0.0, 0.9, "Recruiting email: stages@atlasdata.example"),
        ],
    },
    "Sahara Robotics": {
        "url": "mock://sahararobotics.example",
        "offers": [
            ("PFE Computer Vision Engineer", "Rabat", "PFE",
             "Python; OpenCV; Deep Learning; C++", "Python, OpenCV, PyTorch, ROS",
             "Develop a defect-detection model for solar panel inspection drones.", "careers@sahararobotics.example"),
        ],
        "facts": [
            ("overview", 0.4, 0.9, "Sahara Robotics builds inspection drones for solar farms."),
            ("size", 0.0, 0.7, "Start-up of about 35 people based in Rabat Technopolis."),
            ("pfe_hiring", 0.1, 0.5, "Some interns were hired after their PFE, depending on funding."),
            ("work_pressure", -0.5, 0.6, "Several reviews describe high pressure and long hours during "
                                         "product launches."),
            ("salary", 0.0, 0.5, "Intern stipend about 3000 MAD per month."),
            ("tech_stack", 0.2, 0.8, "Stack: Python, OpenCV, PyTorch, ROS, C++."),
            ("ethics", 0.4, 0.8, "Activity: renewable energy robotics; no conflict with common ethical rules."),
            ("contact", 0.0, 0.9, "Careers: careers@sahararobotics.example"),
        ],
    },
    "Nimbus Bet": {
        "url": "mock://nimbusbet.example",
        "offers": [
            ("Stage PFE Data Analyst - Player Retention", "Casablanca", "PFE",
             "Python; SQL; Statistics; Power BI", "Python, SQL Server, Power BI",
             "Increase the retention of online sports-betting players.", "rh@nimbusbet.example"),
        ],
        "facts": [
            ("overview", 0.2, 0.9, "Nimbus Bet runs an online sports-betting platform."),
            ("ethics", -0.9, 0.9, "Core business is online gambling and sports betting."),
            ("pfe_hiring", 0.5, 0.6, "Large PFE program, about 30% of interns hired."),
            ("salary", 0.6, 0.6, "PFE interns paid 5000 MAD per month."),
        ],
    },
    "QuickCash Recrutement": {
        "url": "mock://quickcash.example",
        "offers": [
            ("PFE Data Science - remote - no experience needed", "Remote", "PFE",
             "Motivation", "", "Pay 500 MAD registration fees to access the internship.", "quickcash.hr@gmail.example"),
        ],
        "facts": [
            ("scam_signal", -0.9, 0.7, "Forum users report that QuickCash asks candidates to pay registration fees "
                                       "before any internship."),
            ("reputation", -0.8, 0.6, "No company registration number or office address could be found."),
        ],
    },
}


def _offer_block(company: str, o: tuple) -> str:
    title, loc, typ, req, stack, summ, email = o
    return (f"OFFER\nTitle: {title}\nCompany: {company}\nLocation: {loc}\nType: {typ}\nRequirements: {req}\n"
            f"Stack: {stack}\nEmail: {email}\nSummary: {summ}\nEND")


class MockSearch(SearchProvider):
    name = "mock"

    def __init__(self):
        self.pages: dict[str, str] = {}
        self.board_results: list[SearchResult] = []
        self.company_results: dict[str, list[SearchResult]] = {}
        self.careers: dict[str, SearchResult] = {}
        # job boards: each board lists a different subset of offers
        boards = {
            "mock://jobboard.example/data-pfe": ["Atlas Data Solutions", "Nimbus Bet", "QuickCash Recrutement"],
            "mock://jobboard.example/vision": ["Sahara Robotics", "Atlas Data Solutions"],
        }
        for url, comps in boards.items():
            text = "Job board results\n\n" + "\n\n".join(
                _offer_block(c, o) for c in comps for o in COMPANIES[c]["offers"])
            self.pages[url] = text
            self.board_results.append(SearchResult(title=f"Offres de stage PFE ({url.rsplit('/', 1)[-1]})",
                                                   url=url, snippet="Stages PFE et emplois data / IA au Maroc",
                                                   provider="mock"))
        for c, info in COMPANIES.items():
            res = []
            for i in range(0, len(info["facts"]), 3):
                url = f"{info['url']}/page{i // 3}"
                body = "\n".join(f"FACT|{cat}|{sent}|{conf}|{stmt}" for cat, sent, conf, stmt in
                                 info["facts"][i:i + 3])
                self.pages[url] = f"About {c}\nCompany: {c}\nWebsite: {info['url']}\n{body}"
                res.append(SearchResult(title=f"{c} - avis et informations ({i // 3})", url=url,
                                        snippet=f"Informations sur {c}", provider="mock"))
            self.company_results[c.lower()] = res
            careers = f"{info['url']}/careers"
            self.pages[careers] = f"Careers at {c}\n\n" + "\n\n".join(_offer_block(c, o) for o in info["offers"])
            self.careers[c.lower()] = SearchResult(title=f"{c} - carrières / offres", url=careers,
                                                   snippet=f"Offres d'emploi et de stage chez {c}", provider="mock")

    def search(self, query: str, n: int) -> list[SearchResult]:
        q = query.lower()
        for name, res in self.company_results.items():
            if name in q or name.split()[0] in re.findall(r"\w+", q):
                if "offre" in q or "carrières" in q:  # focus mode: the company's own job page
                    return [self.careers[name], *res][:n]
                return res[:n]
        if "vision" in q or "robot" in q:
            return self.board_results[::-1][:n]
        return self.board_results[:n]
