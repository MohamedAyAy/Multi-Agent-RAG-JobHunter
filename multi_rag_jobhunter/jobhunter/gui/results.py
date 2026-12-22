"""Results tab: one finished run = applications, companies, offers, summary and usage."""
from __future__ import annotations

import csv
import io
import json
import shutil
import tempfile
import time
from pathlib import Path

from nicegui import ui

from . import charts
from .workspace import Workspace

LEVEL_COLOR = {"low": "positive", "medium": "orange-8", "high": "negative", "unknown": "grey-6",
               "compliant": "positive", "doubtful": "orange-8", "non_compliant": "negative"}
# for pressure and scam risk "high" is bad; for PFE→hire chance "high" is good
GOOD_HIGH = {"low": "negative", "medium": "orange-8", "high": "positive", "unknown": "grey-6"}


def pct(x) -> str:
    try:
        return f"{round(100 * float(x))}%"
    except Exception:
        return "–"


def chip(label: str, value: str, palette: dict = LEVEL_COLOR):
    with ui.element("div").classes("inline-flex items-center gap-1 mr-2"):
        ui.label(label).classes("text-xs text-grey-7")
        ui.badge(value or "unknown", color=palette.get(value or "unknown", "grey-6"))


def build_results(ws: Workspace, mounts: dict[str, str]) -> ui.refreshable:
    """``mounts`` maps output folder label -> URL prefix where its files are served."""
    sel_state = {"run": None}

    @ui.refreshable
    def view(selected: str | None = None) -> None:
        runs = ws.runs()
        if not runs:
            with ui.card().classes("w-full").props("flat bordered"):
                ui.label("No finished run yet.").classes("text-lg")
                ui.label("Start one in the Dashboard tab (try the Offline demo first: it takes about a minute).")
            return
        options = {str(r["path"]): f"{r['id']}" + ("  · demo" if r["demo"] else "") +
                   (f"  · {r['counts'].get('applications', '?')} applications" if r["counts"] else "")
                   for r in runs}
        if selected and Path(selected).name not in [r["id"] for r in runs]:
            selected = None
        current = selected or sel_state["run"]
        if current not in options:
            current = str(runs[0]["path"])
        sel_state["run"] = current
        run = next(r for r in runs if str(r["path"]) == current)

        with ui.row().classes("w-full items-center gap-3"):
            ui.select(options, value=current, label="Run",
                      on_change=lambda e: view.refresh(e.value)).classes("w-[420px]")
            ui.space()
            base = f"{mounts[run['mount']]}/{run['id']}"
            ui.button("Open SUMMARY", icon="open_in_new",
                      on_click=lambda: ui.navigate.to(f"{base}/SUMMARY.md", new_tab=True)).props("flat")
            ui.button("Download all (zip)", icon="download", on_click=lambda: download_zip(run["path"])).props("flat")
        _render_run(run, base)

    def download_zip(path: Path):
        tmp = Path(tempfile.mkdtemp()) / path.name
        archive = shutil.make_archive(str(tmp), "zip", root_dir=path)
        ui.download.file(archive, f"jobhunt_{path.name}.zip")

    view()
    return view


def _render_run(run: dict, base: str) -> None:
    path: Path = run["path"]
    res_file = path / "results.json"
    data = json.loads(res_file.read_text(encoding="utf-8")) if res_file.exists() else None

    if data:
        s, c = data.get("summary", {}), data.get("counts", {})
        usage = data.get("usage", [])
        tok_in = sum(u.get("prompt_tokens") or 0 for u in usage)
        tok_out = sum(u.get("completion_tokens") or 0 for u in usage)
        calls = sum(u.get("calls") or 0 for u in usage)
        with ui.card().classes("w-full mt-2").props("flat bordered"):
            with ui.row().classes("items-center w-full"):
                ui.icon("person").classes("text-3xl text-primary")
                with ui.column().classes("gap-0"):
                    ui.label(s.get("full_name") or "Candidate").classes("text-lg font-semibold")
                    ui.label(s.get("headline", "")).classes("text-sm text-grey-8")
                ui.space()
                ui.label(time.strftime("%Y-%m-%d %H:%M", time.localtime(data.get("created_at") or run["mtime"]))) \
                    .classes("text-sm text-grey-7")
            with ui.row().classes("w-full gap-2 mt-2"):
                for label, val in (("Offers found", c.get("offers")), ("Pass your conditions", c.get("passing")),
                                   ("Companies investigated", c.get("companies")),
                                   ("Applications written", c.get("applications")),
                                   ("LLM calls", calls), ("Tokens in / out", f"{tok_in:,} / {tok_out:,}")):
                    with ui.card().classes("p-3 flex-1 min-w-[140px]").props("flat bordered"):
                        ui.label(label).classes("text-xs text-grey-7 uppercase")
                        ui.label(str(val if val is not None else "–")).classes("text-xl font-semibold")
            if s.get("target_profiles"):
                with ui.row().classes("gap-1 mt-2 items-center"):
                    ui.label("Target profiles:").classes("text-sm text-grey-7")
                    for p in s["target_profiles"]:
                        ui.chip(p.get("name", ""), icon="badge").props("dense outline color=primary")

    with ui.tabs().classes("w-full mt-2").props("align=left") as tabs:
        t_apps = ui.tab("Applications", icon="send")
        t_comp = ui.tab("Companies", icon="apartment")
        t_offers = ui.tab("All offers", icon="work")
        t_sum = ui.tab("Summary report", icon="summarize")
        t_use = ui.tab("Usage", icon="bar_chart")
    with ui.tab_panels(tabs, value=t_apps if data else t_sum).classes("w-full").props("keep-alive"):
        with ui.tab_panel(t_apps).classes("px-0"):
            if data:
                _applications(data, base)
            else:
                ui.label("This run was made before the GUI existed: see the Summary report tab.")
        with ui.tab_panel(t_comp).classes("px-0"):
            if data:
                _companies(data, path)
            else:
                for f in sorted((path / "companies").glob("*.md")):
                    with ui.expansion(f.stem).classes("w-full"):
                        ui.markdown(f.read_text(encoding="utf-8"))
        with ui.tab_panel(t_offers).classes("px-0"):
            _offers(path)
        with ui.tab_panel(t_sum).classes("px-0"):
            with ui.card().classes("w-full").props("flat bordered"):
                ui.markdown(_strip_links((path / "SUMMARY.md").read_text(encoding="utf-8")))
        with ui.tab_panel(t_use).classes("px-0"):
            _usage(path)


def _strip_links(md: str) -> str:
    import re

    return re.sub(r"\[open\]\([^)]*\)", "", md)


def _applications(data: dict, base: str) -> None:
    apps = sorted(data.get("applications", []), key=lambda a: -a["verdict"].get("p_acceptance", 0))
    if not apps:
        ui.label("No application was written in this run (no offer passed your conditions, or every company "
                 "failed your ethical rules / scam check). Look at the Companies and All offers tabs.")
        return
    rows = []
    for i, a in enumerate(apps):
        o, v = a["offer"], a["verdict"]
        rows.append({"i": i, "company": o["company"], "title": o["title"], "type": o.get("offer_type", ""),
                     "location": o.get("location", ""),
                     "panel": a["score_history"][-1] if a.get("score_history") else "",
                     "match": a["assessment"].get("match_score", ""), "p_int": pct(v.get("p_interview")),
                     "p_acc": pct(v.get("p_acceptance")), "p_hire": pct(v.get("p_hire_after_pfe")),
                     "send": v.get("send_to", "")})
    ui.table(columns=[
        {"name": "company", "label": "Company", "field": "company", "align": "left", "sortable": True},
        {"name": "title", "label": "Offer", "field": "title", "align": "left"},
        {"name": "type", "label": "Type", "field": "type", "align": "left"},
        {"name": "panel", "label": "Panel score", "field": "panel", "sortable": True},
        {"name": "match", "label": "Match", "field": "match", "sortable": True},
        {"name": "p_int", "label": "P(interview)", "field": "p_int"},
        {"name": "p_acc", "label": "P(accept)", "field": "p_acc"},
        {"name": "p_hire", "label": "P(hire after PFE)", "field": "p_hire"},
        {"name": "send", "label": "Send to", "field": "send", "align": "left"},
    ], rows=rows, row_key="i").classes("w-full").props("flat bordered dense wrap-cells")
    ui.label("Probabilities are model estimates to help you prioritise, not predictions.") \
        .classes("text-xs text-grey-6")

    for a in apps:
        o, v, d = a["offer"], a["verdict"], a["draft"]
        folder = f"{base}/{a.get('folder', '')}"
        score = a["score_history"][-1] if a.get("score_history") else "?"
        with ui.expansion().classes("w-full mt-2 border rounded-lg") as exp:
            with exp.add_slot("header"):
                with ui.row().classes("items-center w-full no-wrap gap-3"):
                    ui.icon("business_center").classes("text-primary text-2xl")
                    with ui.column().classes("gap-0"):
                        ui.label(f"{o['company']} — {o['title']}").classes("font-semibold")
                        ui.label(f"{o.get('location', '')} · {o.get('offer_type', '')} · send to {v.get('send_to')}") \
                            .classes("text-xs text-grey-7")
                    ui.space()
                    ui.badge(f"panel {score}", color="primary")
                    ui.badge(f"accept {pct(v.get('p_acceptance'))}", color="positive")
            with ui.tabs().props("dense align=left") as t:
                tcv, tlet, tpan, tstr, tmail = (ui.tab("CV"), ui.tab("Cover letter"), ui.tab("Recruiter panel"),
                                                ui.tab("Strategy"), ui.tab("Email"))
            with ui.tab_panels(t, value=tcv).classes("w-full"):
                with ui.tab_panel(tcv):
                    with ui.row():
                        ui.button("Printable CV (→ Save as PDF)", icon="print",
                                  on_click=lambda f=folder: ui.navigate.to(f"{f}/cv.html", new_tab=True)).props("flat")
                        ui.button("Copy Markdown", icon="content_copy",
                                  on_click=lambda m=d["cv_markdown"]: (ui.clipboard.write(m),
                                                                       ui.notify("Copied")))\
                            .props("flat")
                    with ui.card().classes("w-full max-w-4xl").props("flat bordered"):
                        ui.markdown(d["cv_markdown"])
                with ui.tab_panel(tlet):
                    ui.button("Printable letter (→ Save as PDF)", icon="print",
                              on_click=lambda f=folder: ui.navigate.to(f"{f}/cover_letter.html", new_tab=True)) \
                        .props("flat")
                    with ui.card().classes("w-full max-w-4xl").props("flat bordered"):
                        ui.markdown(d["cover_letter_markdown"])
                with ui.tab_panel(tpan):
                    _panel_view(a)
                with ui.tab_panel(tstr):
                    ui.label(v.get("rationale", "")).classes("text-sm")
                    if v.get("targeting_strategy"):
                        ui.label("How to approach this company").classes("font-semibold mt-2")
                        for x in v["targeting_strategy"]:
                            ui.label("• " + x).classes("text-sm")
                    if d.get("highlighted_projects"):
                        ui.label("Projects highlighted").classes("font-semibold mt-2")
                        for h in d["highlighted_projects"]:
                            ui.label(f"• {h['name']}: {h.get('why', '')}").classes("text-sm")
                    with ui.row().classes("mt-2"):
                        chip("Match", str(a["assessment"].get("match_score")), {})
                        chip("P(interview)", pct(v.get("p_interview")), {})
                        chip("P(hire after PFE)", pct(v.get("p_hire_after_pfe")), {})
                with ui.tab_panel(tmail):
                    subject = d.get("email_subject") or o["title"]
                    ui.input("To", value=v.get("send_to", "")).props("readonly dense").classes("w-full")
                    ui.input("Subject", value=subject).props("readonly dense").classes("w-full")
                    ui.label("Attach the CV and letter exported to PDF from the printable pages.") \
                        .classes("text-xs text-grey-7")
                    ui.button("Copy subject", icon="content_copy",
                              on_click=lambda x=subject: (ui.clipboard.write(x), ui.notify("Copied"))).props("flat")


def _panel_view(a: dict) -> None:
    panel = a["panel"]
    evs = panel.get("evaluations", [])
    with ui.row().classes("w-full gap-3 items-stretch"):
        if evs:
            ui.echart(charts.bars("Recruiter scores (best round)", [e["persona"] for e in evs],
                                  {"score": [e["score"] for e in evs]}, [charts.BLUE], stacked=False,
                                  horizontal=True)).classes("w-[420px] h-48")
        hist = a.get("score_history") or []
        if len(hist) > 1:
            opt = charts.bars("Panel average per rewrite round", [f"round {i + 1}" for i in range(len(hist))],
                              {"average": hist}, [charts.ORANGE], stacked=False)
            ui.echart(opt).classes("w-[360px] h-48")
    if panel.get("summary"):
        ui.label(panel["summary"]).classes("text-sm mt-1")
    with ui.row().classes("w-full gap-3 items-start mt-2"):
        for e in evs:
            with ui.card().classes("flex-1 min-w-[260px]").props("flat bordered"):
                with ui.row().classes("items-center"):
                    ui.label(e["persona"]).classes("font-semibold")
                    ui.badge(f"{e['score']} · {e['decision']}",
                             color={"interview": "positive", "maybe": "orange-8", "reject": "negative"}
                             .get(e["decision"], "grey-6"))
                for title, items, ic in (("Strengths", e.get("strengths"), "thumb_up"),
                                         ("Weaknesses", e.get("weaknesses"), "thumb_down"),
                                         ("Improvements", e.get("improvements"), "lightbulb")):
                    if items:
                        ui.label(title).classes("text-xs text-grey-7 uppercase mt-1")
                        for x in items:
                            with ui.row().classes("no-wrap gap-1 items-start"):
                                ui.icon(ic).classes("text-grey-6 text-sm mt-1")
                                ui.label(x).classes("text-sm")
    if panel.get("unsupported_claims"):
        with ui.card().classes("w-full bg-red-1 mt-2").props("flat bordered"):
            ui.label("Claims NOT backed by your profile: fix them before sending").classes("font-semibold "
                                                                                           "text-negative")
            for x in panel["unsupported_claims"]:
                ui.label("• " + x).classes("text-sm")
    if panel.get("keyword_gaps"):
        with ui.row().classes("gap-1 mt-2 items-center"):
            ui.label("Keyword gaps:").classes("text-sm text-grey-7")
            for k in panel["keyword_gaps"]:
                ui.chip(k).props("dense outline")


def _companies(data: dict, path: Path) -> None:
    comps = data.get("companies", {})
    if not comps:
        ui.label("No company investigated in this run.")
        return
    with ui.grid(columns=2).classes("w-full gap-3 max-lg:grid-cols-1"):
        for key, d in comps.items():
            bad = d["ethics"]["status"] == "non_compliant" or d["scam_risk"]["level"] == "high"
            with ui.card().classes("w-full" + (" border-red-300" if bad else "")).props("flat bordered"):
                with ui.row().classes("items-center w-full"):
                    ui.icon("block" if bad else "apartment").classes(
                        "text-2xl " + ("text-negative" if bad else "text-primary"))
                    with ui.column().classes("gap-0"):
                        ui.label(d["name"]).classes("font-semibold text-lg")
                        ui.label(" · ".join(x for x in (d.get("sector"), d.get("size"),
                                                        ", ".join(d.get("locations", [])[:3])) if x)) \
                            .classes("text-xs text-grey-7")
                    ui.space()
                    if d.get("website"):
                        ui.link("website", d["website"], new_tab=True).classes("text-sm")
                with ui.row().classes("mt-1"):
                    chip("Ethics", d["ethics"]["status"])
                    chip("Scam risk", d["scam_risk"]["level"])
                    chip("Pressure", d["work_pressure"]["level"])
                    chip("PFE→hire", d["pfe_to_hire"]["level"], GOOD_HIGH)
                if bad:
                    ui.label("Excluded: no application written.").classes("text-sm text-negative")
                ui.label(d.get("overview", "")).classes("text-sm mt-1")
                if d.get("ethics", {}).get("reasoning"):
                    ui.label("Ethics: " + d["ethics"]["reasoning"]).classes("text-xs text-grey-8")
                with ui.row().classes("w-full gap-4 items-start"):
                    if d.get("green_flags"):
                        with ui.column().classes("gap-0 flex-1"):
                            ui.label("Green flags").classes("text-xs uppercase text-positive")
                            for x in d["green_flags"][:5]:
                                ui.label("+ " + x).classes("text-sm")
                    if d.get("red_flags"):
                        with ui.column().classes("gap-0 flex-1"):
                            ui.label("Red flags").classes("text-xs uppercase text-negative")
                            for x in d["red_flags"][:5]:
                                ui.label("− " + x).classes("text-sm")
                md = path / "companies" / f"{key}.md"
                if md.exists():
                    with ui.expansion("Full dossier with sources", icon="menu_book").classes("w-full"):
                        ui.markdown(md.read_text(encoding="utf-8"))


def _offers(path: Path) -> None:
    f = path / "offers.csv"
    if not f.exists():
        ui.label("offers.csv not found")
        return
    rows = list(csv.DictReader(io.StringIO(f.read_text(encoding="utf-8"))))
    for r in rows:
        try:
            r["match_score"] = int(r["match_score"])
        except Exception:
            r["match_score"] = None
    ui.label(f"{len(rows)} offers · click a column header to sort, use the ☰ menu of a column to filter") \
        .classes("text-sm text-grey-7")
    ui.aggrid({
        "columnDefs": [
            {"headerName": "Company", "field": "company", "filter": True, "pinned": "left"},
            {"headerName": "Title", "field": "title", "filter": True, "flex": 2},
            {"headerName": "Type", "field": "type", "filter": True, "width": 110},
            {"headerName": "Location", "field": "location", "filter": True},
            {"headerName": "Match", "field": "match_score", "filter": "agNumberColumnFilter", "width": 100,
             "sort": "desc"},
            {"headerName": "Passes", "field": "passes_conditions", "filter": True, "width": 100},
            {"headerName": "Violations", "field": "violations", "filter": True, "flex": 1},
            {"headerName": "Apply", "field": "apply"},
            {"headerName": "Source", "field": "source"},
        ],
        "rowData": rows,
        "defaultColDef": {"resizable": True, "sortable": True},
        "pagination": True, "paginationPageSize": 20,
    }).classes("w-full h-[560px]")


def _usage(path: Path) -> None:
    f = path / "usage.json"
    if not f.exists():
        ui.label("usage.json not found")
        return
    usage = json.loads(f.read_text(encoding="utf-8"))
    by_role: dict[str, dict] = {}
    for u in usage:
        r = by_role.setdefault(u["role"], {"in": 0, "out": 0, "calls": 0, "cached": 0})
        r["in"] += u.get("prompt_tokens") or 0
        r["out"] += u.get("completion_tokens") or 0
        r["calls"] += u.get("calls") or 0
        r["cached"] += u.get("cached") or 0
    roles = list(by_role)
    ui.echart(charts.bars("Tokens per agent", [r.capitalize() for r in roles],
                          {"input": [by_role[r]["in"] for r in roles], "output": [by_role[r]["out"] for r in roles]},
                          [charts.BLUE, charts.ORANGE])).classes("w-full max-w-3xl h-72")
    ui.table(columns=[{"name": k, "label": k.replace("_", " "), "field": k, "align": "left" if k in
                       ("role", "target") else "right"} for k in
                      ("role", "target", "calls", "prompt_tokens", "completion_tokens", "seconds", "cached")],
             rows=[{**u, "i": i} for i, u in enumerate(usage)], row_key="i").classes("w-full max-w-4xl").props("flat bordered dense")
