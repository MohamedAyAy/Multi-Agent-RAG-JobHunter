"""Run panel + live dashboard: phases, agents, tokens, quotas, CPU/RAM, logs."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from nicegui import ui

from ..config import TEMPLATES
from . import charts
from .monitor import AGENT_META, PHASES, ROLES, get_monitor
from .quota_panel import build_quota_panel
from .workspace import Workspace

STATUS_STYLE = {  # status -> (quasar color, label)
    "idle": ("grey-6", "idle"), "thinking": ("primary", "working"), "calling": ("primary", "calling model"),
    "waiting": ("orange-8", "waiting for quota"), "error": ("negative", "error"), "done": ("positive", "done"),
}
PHASE_ICON = {"pending": ("radio_button_unchecked", "text-grey-5"), "running": ("autorenew", "text-primary"),
              "done": ("check_circle", "text-positive"), "failed": ("error", "text-negative"),
              "stopped": ("pause_circle", "text-orange-8"), "skipped": ("redo", "text-orange-8")}
HYPER_FIELDS = [
    ("search_depth", "Search depth", "searcher ⇄ analyser loops per round"),
    ("supervision_depth", "Supervision depth", "orchestrator review cycles"),
    ("investigation_depth", "Investigation depth", "loops per company per cycle"),
    ("adversarial_depth", "Adversarial depth", "CV rewrite rounds vs recruiter panel"),
    ("queries_per_round", "Queries per round", "web queries the searcher writes"),
    ("max_companies", "Max companies", "investigated in depth"),
    ("max_applications", "Max applications", "CV + letter pairs produced"),
    ("target_score", "Target score", "stop rewriting at this panel score"),
]


def fmt_int(n: float | int | None) -> str:
    if n is None:
        return "–"
    n = float(n)
    if n >= 1e6:
        return f"{n / 1e6:.2f} M"
    if n >= 1e4:
        return f"{n / 1e3:.1f} k"
    return f"{int(n):,}".replace(",", " ")


def fmt_dur(sec: float) -> str:
    sec = int(max(0, sec))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def stat_tile(label: str, value: str = "–", icon: str = "", sub: str = ""):
    with ui.card().classes("p-3 min-w-[130px] flex-1").props("flat bordered"):
        with ui.row().classes("items-center gap-1 no-wrap"):
            if icon:
                ui.icon(icon).classes("text-grey-6 text-base")
            ui.label(label).classes("text-xs text-grey-7 uppercase tracking-wide")
        v = ui.label(value).classes("text-2xl font-semibold leading-tight")
        s = ui.label(sub).classes("text-xs text-grey-6")
    return v, s


def build_dashboard(ws: Workspace, goto_results) -> None:
    mon = get_monitor()
    state = {"log_seq": 0, "kb": None, "kb_path": None, "settings": None, "settings_t": 0.0}

    def settings_now():
        if getattr(mon, "active_settings", None) is not None and (mon.busy or mode.value == "demo"):
            return mon.active_settings
        if time.time() - state["settings_t"] > 10 or state["settings"] is None:
            try:
                state["settings"] = ws.settings()
            except Exception:
                state["settings"] = None
            state["settings_t"] = time.time()
        return state["settings"]

    def kb_for(settings):
        from ..rag.store import KnowledgeBase

        if settings is None:
            return None
        d = Path(settings.paths.data_dir)
        p = (d if d.is_absolute() else ws.root / d) / "jobhunter.db"
        if not p.exists():
            return None
        if state["kb_path"] != p:
            state["kb"], state["kb_path"] = KnowledgeBase(p), p
        return state["kb"]

    # ================================================================ run control
    with ui.row().classes("w-full gap-4 items-stretch no-wrap max-lg:flex-wrap"):
        with ui.card().classes("w-[420px] max-lg:w-full").props("flat bordered"):
            ui.label("Start a run").classes("text-lg font-semibold")
            mode = ui.toggle({"real": "Explore", "focus": "Focus", "demo": "Offline demo"}, value="real") \
                .classes("mt-1")
            mode_help = ui.label().classes("text-xs text-grey-7")

            resume_sel = ui.select({"": "— new run —"}, value="", label="Resume an unfinished run").classes("w-full")
            ui.label("Stages to run").classes("text-xs text-grey-7 mt-2")
            with ui.column().classes("gap-0 -mt-1"):
                st_disc = ui.checkbox("Find offers", value=True).props("dense").tooltip(
                    "Explore the web for offers (Explore mode) / read your targets (Focus mode). Unticked on a "
                    "resume: stop searching and use the offers already found.")
                st_inv = ui.checkbox("Investigate companies", value=True).props("dense").tooltip(
                    "Search the web about each company. Unticked: use only what the knowledge base already knows.")
                st_app = ui.checkbox("Write CV & letters", value=True).props("dense").tooltip(
                    "Tailoring + recruiter-panel evaluation. Unticked: just find and rank offers.")

            # ---------------------------------------------------------- focus targets
            with ui.column().classes("w-full gap-1") as focus_box:
                ui.label("Focus on what you already have (no open exploration):").classes("text-xs text-grey-8")
                f_urls = ui.textarea("Offer links (one per line)").props("outlined dense autogrow").classes("w-full")
                f_texts = ui.textarea("Pasted offers (separate two offers with a line ---)") \
                    .props("outlined dense autogrow").classes("w-full")
                f_comp = ui.input_chips("Companies", new_value_mode="add-unique").props("dense outlined") \
                    .classes("w-full")
                f_saved = ui.select({}, multiple=True, with_input=True, label="Offers already found (knowledge base)") \
                    .props("use-chips dense outlined").classes("w-full")
                f_find = ui.switch("Also look for open offers at these companies", value=True).props("dense")
            speed = ui.slider(min=0, max=3, step=0.1, value=0.6).props("label-always").classes("mt-4")
            speed_lbl = ui.label("Demo speed: seconds per fake LLM call").classes("text-xs text-grey-7 -mt-1")

            hyper_inputs: dict[str, ui.number] = {}
            with ui.expansion("Run options (hyper-parameters)", icon="tune").classes("w-full").props("dense"):
                ui.label("Defaults come from settings.yaml; changes here apply to this run only.") \
                    .classes("text-xs text-grey-7")
                with ui.grid(columns=2).classes("w-full gap-x-3 gap-y-0"):
                    for key, label, tip in HYPER_FIELDS:
                        hyper_inputs[key] = ui.number(label, min=0, max=100, step=1, format="%d") \
                            .props("dense").tooltip(tip)
                search_sel = ui.select(["duckduckgo", "gemini", "tavily", "brave", "serper", "searxng"],
                                       label="Main web search provider",
                                       value=None).props("dense").classes("w-full")

            def load_defaults():
                s = settings_now()
                if s is None:
                    return
                for key, inp in hyper_inputs.items():
                    inp.value = getattr(s.hyper, key)
                search_sel.value = s.search.provider if s.search.provider != "mock" else "duckduckgo"
                load_runs()

            def load_runs():
                s = settings_now()
                kb = kb_for(s)
                opts = {"": "— new run —"}
                if kb is not None:
                    for r in kb.query("SELECT id, status FROM runs WHERE status!='done' ORDER BY created_at DESC "
                                      "LIMIT 15"):
                        opts[r["id"]] = f"{r['id']}  ({r['status']})"
                resume_sel.options = opts
                resume_sel.update()
                saved = {}
                if kb is not None:
                    import json as _json

                    for r in kb.query("SELECT key, data, assessment FROM offers ORDER BY last_seen DESC LIMIT 300"):
                        d, a = _json.loads(r["data"]), _json.loads(r["assessment"] or "{}")
                        saved[r["key"]] = (f"{d.get('title', '')} @ {d.get('company', '')}"
                                           + (f" · match {a['match_score']}" if a.get("match_score") is not None
                                              else ""))
                f_saved.options = saved
                f_saved.update()

            def on_mode():
                demo, focus = mode.value == "demo", mode.value == "focus"
                mode_help.text = ("Fake LLM + fake web, example profile, nothing leaves your laptop. Use it to see "
                                  "how everything works." if demo else
                                  "Works only on the offers / companies you give below, with your keys and profile."
                                  if focus else
                                  "Explores the web for new offers with your API keys, profile and conditions.")
                speed.set_visibility(demo)
                speed_lbl.set_visibility(demo)
                resume_sel.set_visibility(not demo)
                focus_box.set_visibility(focus)

            mode.on_value_change(lambda _: on_mode())
            on_mode()

            with ui.row().classes("w-full mt-3 gap-2"):
                start_btn = ui.button("Start", icon="play_arrow", on_click=lambda: start()).props("unelevated")
                stop_btn = ui.button("Stop", icon="stop", color="negative", on_click=lambda: stop()) \
                    .props("outline")
                skip_btn = ui.button("Skip phase", icon="redo", color="orange-8", on_click=lambda: skip_phase()) \
                    .props("outline").tooltip("Stop the current phase after this step and go on with what was "
                                              "found (e.g. stop searching, start writing applications)")
                results_btn = ui.button("Open results", icon="description", on_click=lambda: goto_results(
                    mon.run.get("output"))).props("flat")
            ui.label("Stop takes effect after the current step; the run can be resumed later.") \
                .classes("text-xs text-grey-6")

        # ------------------------------------------------------------ status card
        with ui.card().classes("flex-1 min-w-0").props("flat bordered"):
            with ui.row().classes("w-full items-center"):
                ui.label("Pipeline").classes("text-lg font-semibold")
                run_badge = ui.badge("idle", color="grey-6").classes("text-sm")
                run_id_lbl = ui.label().classes("text-xs text-grey-7 font-mono")
                ui.space()
                elapsed_lbl = ui.label().classes("text-sm text-grey-8 font-mono")
            phase_widgets = {}
            with ui.row().classes("w-full items-center gap-1 mt-2 no-wrap overflow-x-auto"):
                for i, (key, label) in enumerate(PHASES):
                    if i:
                        ui.icon("chevron_right").classes("text-grey-5")
                    with ui.row().classes("items-center gap-1 no-wrap px-2 py-1 rounded-lg") as box:
                        ic = ui.icon("radio_button_unchecked").classes("text-xl text-grey-5")
                        ui.label(label).classes("text-sm")
                    phase_widgets[key] = (box, ic)
            step_lbl = ui.label().classes("text-sm text-grey-8 mt-1 font-mono truncate w-full")
            focus_lbl = ui.label().classes("text-sm text-primary")
            error_lbl = ui.label().classes("text-sm text-negative whitespace-pre-wrap")
            with ui.row().classes("w-full gap-2 mt-2"):
                t_search = stat_tile("Web searches", icon="search")
                t_pages = stat_tile("Pages read", icon="article")
                t_offers = stat_tile("Offers found", icon="work")
                t_comp = stat_tile("Companies", icon="apartment")
                t_apps = stat_tile("Applications", icon="send")

    # ================================================================ agents
    ui.label("Agents").classes("text-lg font-semibold mt-4")
    agent_widgets = {}
    with ui.row().classes("w-full gap-3 no-wrap max-xl:flex-wrap"):
        for role in ROLES:
            icon, desc = AGENT_META[role]
            with ui.card().classes("flex-1 min-w-[210px] p-3").props("flat bordered") as card:
                with ui.row().classes("items-center w-full no-wrap gap-2"):
                    ui.icon(icon).classes("text-2xl text-primary")
                    ui.label(role.capitalize()).classes("font-semibold")
                    ui.space()
                    badge = ui.badge("idle", color="grey-6")
                ui.label(desc).classes("text-xs text-grey-6 leading-tight")
                spin = ui.linear_progress(show_value=False).props("indeterminate size=3px").classes("mt-1")
                task = ui.label().classes("text-sm font-mono truncate w-full")
                model = ui.label().classes("text-xs text-grey-7 truncate w-full")
                with ui.grid(columns=3).classes("w-full gap-0 mt-1"):
                    vals = {}
                    for k, lab in (("calls", "calls"), ("in", "tokens in"), ("out", "tokens out"),
                                   ("cache", "cache hits"), ("lat", "avg sec"), ("err", "errors")):
                        with ui.column().classes("gap-0"):
                            vals[k] = ui.label("0").classes("text-base font-semibold leading-tight")
                            ui.label(lab).classes("text-[10px] text-grey-6 uppercase")
            agent_widgets[role] = {"card": card, "badge": badge, "spin": spin, "task": task, "model": model, **vals}

    # ================================================================ charts
    with ui.row().classes("w-full gap-3 mt-4 items-stretch"):
        with ui.card().classes("flex-1 min-w-[380px]").props("flat bordered"):
            tok_total_lbl = ui.label().classes("text-sm text-grey-8")
            tok_chart = ui.echart(charts.time_lines("Tokens used (cumulative)", ["input", "output"],
                                                    [charts.BLUE, charts.ORANGE], "tokens")).classes("w-full h-60")
        with ui.card().classes("flex-1 min-w-[380px]").props("flat bordered"):
            ui.label("Per agent, this run").classes("text-sm text-grey-8")
            agent_chart = ui.echart(charts.bars("Tokens per agent", [r.capitalize() for r in ROLES],
                                                {"input": [0] * 5, "output": [0] * 5},
                                                [charts.BLUE, charts.ORANGE])).classes("w-full h-60")
    with ui.row().classes("w-full gap-3 mt-3 items-stretch"):
        with ui.card().classes("flex-1 min-w-[380px]").props("flat bordered"):
            cpu_lbl = ui.label().classes("text-sm text-grey-8")
            cpu_chart = ui.echart(charts.time_lines("CPU (last 10 min)", ["whole laptop", "this app"],
                                                    [charts.BLUE, charts.ORANGE], "%", 100)).classes("w-full h-56")
        with ui.card().classes("flex-1 min-w-[380px]").props("flat bordered"):
            ram_lbl = ui.label().classes("text-sm text-grey-8")
            ram_chart = ui.echart(charts.time_lines("Memory (last 10 min)", ["laptop used", "this app"],
                                                    [charts.BLUE, charts.ORANGE], "GB")).classes("w-full h-56")

    # ================================================================ quotas
    refresh_quota = build_quota_panel(settings_now, kb_for)

    # ================================================================ calls + steps + log
    with ui.row().classes("w-full gap-3 mt-3 items-stretch"):
        with ui.card().classes("flex-[3] min-w-[420px]").props("flat bordered"):
            ui.label("Latest LLM calls").classes("text-lg font-semibold")
            calls_table = ui.table(columns=[
                {"name": "time", "label": "Time", "field": "time", "align": "left"},
                {"name": "agent", "label": "Agent", "field": "agent", "align": "left"},
                {"name": "task", "label": "Task", "field": "task", "align": "left"},
                {"name": "model", "label": "Model", "field": "model", "align": "left"},
                {"name": "in", "label": "In", "field": "in"},
                {"name": "out", "label": "Out", "field": "out"},
                {"name": "sec", "label": "Sec", "field": "sec"},
            ], rows=[], row_key="id", pagination=8).classes("w-full").props("flat dense")
        with ui.card().classes("flex-[2] min-w-[320px]").props("flat bordered"):
            ui.label("Workflow steps").classes("text-lg font-semibold")
            steps_table = ui.table(columns=[
                {"name": "time", "label": "Time", "field": "time", "align": "left"},
                {"name": "step", "label": "Step", "field": "step", "align": "left"},
                {"name": "status", "label": "Status", "field": "status", "align": "left"},
            ], rows=[], row_key="id", pagination=8).classes("w-full").props("flat dense")
    with ui.card().classes("w-full mt-3").props("flat bordered"):
        with ui.row().classes("items-center w-full"):
            ui.label("Live log").classes("text-lg font-semibold")
            ui.space()
            ui.button("Clear", icon="delete_sweep", on_click=lambda: log.clear()).props("flat dense")
        log = ui.log(max_lines=1500).classes("w-full h-64 text-xs")

    # ================================================================ actions
    def start():
        if mon.busy:
            ui.notify("A run is already in progress", type="warning")
            return
        demo = mode.value == "demo"
        if not demo:
            missing = [p for p in (ws.profile, ws.conditions) if not p.exists()]
            if missing:
                ui.notify("Create your profile and conditions first (Settings tab).", type="negative")
                return
        hyper = {k: int(v.value) for k, v in hyper_inputs.items() if v.value is not None}
        provider = search_sel.value
        resume = resume_sel.value or None
        latency = float(speed.value or 0)
        skip = [st for st, box in (("discovery", st_disc), ("investigation", st_inv), ("applications", st_app))
                if not box.value]
        targets = None
        if mode.value == "focus":
            from ..models import FocusTargets

            texts = [t.strip() for t in (f_texts.value or "").split("\n---") if t.strip()]
            targets = FocusTargets(offer_urls=[u.strip() for u in (f_urls.value or "").splitlines() if u.strip()],
                                   offer_texts=texts, companies=list(f_comp.value or []),
                                   offer_keys=list(f_saved.value or []), find_company_offers=bool(f_find.value))
            if targets.empty and not resume:
                ui.notify("Focus mode: give at least one link, pasted offer, company or saved offer.",
                          type="negative")
                return

        if demo:
            def target():
                from ..pipeline.runner import Pipeline

                s = ws.settings().use_mock()
                s.paths.data_dir, s.paths.output_dir = str(ws.root / "demo_data"), str(ws.root / "demo_output")
                for k, v in hyper.items():
                    setattr(s.hyper, k, v)
                s.llm.providers["mock"].simulated_latency = latency
                s.llm.limits = {"mock:mock-model": {"rpm": 60, "rpd": 1000}}  # demo values for the quota panel
                shutil.rmtree(ws.root / "demo_data", ignore_errors=True)
                mon.active_settings = s
                return Pipeline(s, TEMPLATES / "master_profile.md", TEMPLATES / "conditions.yaml",
                                skip=skip).run()
        else:
            def target():
                from ..pipeline.runner import Pipeline

                s = ws.settings()
                for k, v in hyper.items():
                    setattr(s.hyper, k, v)
                if provider:
                    s.search.provider = provider
                for attr in ("data_dir", "output_dir"):
                    p = Path(getattr(s.paths, attr))
                    setattr(s.paths, attr, str(p if p.is_absolute() else ws.root / p))
                mon.active_settings = s
                profile, conditions = ws.profile, ws.conditions
                if resume:
                    from ..rag.store import KnowledgeBase

                    row = KnowledgeBase(s.data_dir / "jobhunter.db").query(
                        "SELECT profile_path, conditions_path FROM runs WHERE id=?", (resume,))
                    if row:
                        profile, conditions = Path(row[0]["profile_path"]), Path(row[0]["conditions_path"])
                return Pipeline(s, profile, conditions, run_id=resume, skip=skip, targets=targets).run()

        mon.active_settings = None
        mon.start(target, mode.value)
        log.clear()
        state["log_seq"] = 0
        ui.notify("Run started" + (" (offline demo)" if demo else ""), type="positive")

    def stop():
        if mon.busy:
            mon.stop()
            ui.notify("Stopping after the current step…", type="warning")

    def skip_phase():
        stage = mon.skip_current()
        if stage:
            ui.notify(f"Skipping the rest of '{stage}' after the current step; the run continues with what "
                      f"was found.", type="warning")
        else:
            ui.notify("Nothing to skip right now", type="info")

    # ================================================================ refresh loop
    def refresh():
        snap = mon.snapshot()
        run, busy = snap["run"], snap["busy"]
        st = run["status"]
        color = {"running": "primary", "done": "positive", "failed": "negative", "stopped": "orange-8"}.get(st,
                                                                                                           "grey-6")
        run_badge.text, run_badge.props["color"] = st, color
        run_badge.update()
        run_id_lbl.text = (f"run {run['id']}" if run["id"] else "") + (f" · {run['mode']}" if run["mode"] in
                                                                       ("demo", "focus") else "")
        if run["started"]:
            elapsed_lbl.text = "⏱ " + fmt_dur((run["ended"] or time.time()) - run["started"])
        start_btn.set_enabled(not busy)
        stop_btn.set_enabled(busy)
        skip_btn.set_enabled(busy and run["phase"] in ("discovery", "investigation", "application"))
        results_btn.set_visibility(st == "done" and bool(run["output"]))
        step_lbl.text = f"step: {run['step']}" if run["step"] and busy else ""
        focus = run["current_application"] and f"Writing application: {run['current_application']}" or \
            run["current_company"] and f"Investigating company: {run['current_company']}" or ""
        focus_lbl.text = focus if busy else ""
        error_lbl.text = run["error"]
        for key, (box, ic) in phase_widgets.items():
            name, cls = PHASE_ICON[snap["phases"][key]]
            ic.name = name
            ic.classes(replace=f"text-xl {cls}" + (" animate-spin" if name == "autorenew" else ""))
            box.classes(replace="items-center gap-1 no-wrap px-2 py-1 rounded-lg" +
                        (" bg-blue-1" if snap["phases"][key] == "running" else ""))
        c = snap["counters"]
        t_search[0].text = fmt_int(c["web_searches"])
        t_pages[0].text = fmt_int(c["pages_ok"])
        t_pages[1].text = f"{c['pages_failed']} failed/blocked" if c["pages_failed"] else ""
        t_offers[0].text = fmt_int(max(c["offers_total"], c["offers_new"]))
        t_offers[1].text = f"{c['passing']} pass your conditions" if c["passing"] else ""
        t_comp[0].text = fmt_int(c["companies_done"])
        t_apps[0].text = fmt_int(c["applications_done"])

        # agents
        for role, w in agent_widgets.items():
            a = snap["agents"].get(role)
            if not a:
                continue
            col, lab = STATUS_STYLE.get(a["status"], ("grey-6", a["status"]))
            if a["status"] in ("thinking", "calling", "waiting") and a["since"]:
                lab += f" {int(time.time() - a['since'])}s"
            w["badge"].text, w["badge"].props["color"] = lab, col
            w["badge"].update()
            active = a["status"] in ("thinking", "calling", "waiting") and busy
            w["spin"].set_visibility(active)
            w["card"].classes(replace="flex-1 min-w-[210px] p-3" + (" ring-2 ring-blue-300" if active else ""))
            w["task"].text = a["task"] or "—"
            w["model"].text = a["model"] or ""
            w["calls"].text = fmt_int(a["calls"])
            w["in"].text = fmt_int(a["prompt_tokens"])
            w["out"].text = fmt_int(a["completion_tokens"])
            w["cache"].text = fmt_int(a["cache_hits"])
            w["lat"].text = f"{a['seconds'] / a['calls']:.1f}" if a["calls"] else "–"
            w["err"].text = str(a["errors"] + a["invalid_json"])
            if a["status"] == "error" and a["last_error"]:
                w["model"].text = a["last_error"][:120]

        # tokens
        tk = snap["tokens"]
        tok_total_lbl.text = (f"{fmt_int(tk['in'])} in · {fmt_int(tk['out'])} out · {tk['calls']} calls · "
                              f"{tk['cache_hits']} answered from cache (free)")
        ser = snap["token_series"]
        if run["started"] and ser:
            pts = [(run["started"], 0, 0)] + ser
            tok_chart.options["series"][0]["data"] = [[charts.ms(t), i] for t, i, _ in pts]
            tok_chart.options["series"][1]["data"] = [[charts.ms(t), o] for t, _, o in pts]
        elif not ser:
            tok_chart.options["series"][0]["data"] = []
            tok_chart.options["series"][1]["data"] = []
        tok_chart.update()
        roles = [r for r in snap["agents"] if r in ROLES or snap["agents"][r]["calls"]]
        agent_chart.options["xAxis"]["data"] = [r.capitalize() for r in roles]
        agent_chart.options["series"][0]["data"] = [snap["agents"][r]["prompt_tokens"] for r in roles]
        agent_chart.options["series"][1]["data"] = [snap["agents"][r]["completion_tokens"] for r in roles]
        agent_chart.update()

        # system
        sysd = snap["system"]
        if sysd:
            last = sysd[-1]
            cpu_lbl.text = f"Laptop {last['cpu']:.0f}% · this app {last['app_cpu']:.0f}% · {last['threads']} threads" \
                           f" · network ↓ {last['net_down_kbs']:.0f} KB/s ↑ {last['net_up_kbs']:.0f} KB/s"
            ram_lbl.text = (f"Laptop {last['ram_used_gb']:.1f} / {last['ram_total_gb']:.0f} GB "
                            f"({last['ram_pct']:.0f}%) · this app {last['app_rss_mb']} MB")
            cpu_chart.options["series"][0]["data"] = [[charts.ms(x["t"]), x["cpu"]] for x in sysd]
            cpu_chart.options["series"][1]["data"] = [[charts.ms(x["t"]), x["app_cpu"]] for x in sysd]
            ram_chart.options["series"][0]["data"] = [[charts.ms(x["t"]), x["ram_used_gb"]] for x in sysd]
            ram_chart.options["series"][1]["data"] = [[charts.ms(x["t"]), round(x["app_rss_mb"] / 1000, 2)]
                                                      for x in sysd]
            ram_chart.options["yAxis"].update(min=0, max=last["ram_total_gb"])
            cpu_chart.update()
            ram_chart.update()

        # tables
        calls_table.rows = snap["recent_calls"]
        calls_table.update()
        steps_table.rows = snap["steps"]
        steps_table.update()

        # logs
        for seq, t, text in mon.logs_since(state["log_seq"]):
            log.push(f"{time.strftime('%H:%M:%S', time.localtime(t))}  {text}")
            state["log_seq"] = seq

    load_defaults()
    ui.timer(0.5, refresh)
    ui.timer(3.0, refresh_quota)
    ui.timer(15.0, lambda: None if mon.busy else load_runs())
