"""Settings tab: API keys (.env), models & settings.yaml, master profile, conditions, setup check."""
from __future__ import annotations

import time

from nicegui import run, ui

from .workspace import Workspace

ROLE_HELP = {
    "orchestrator": "plans, reviews, scores offers, final verdict (needs a strong model)",
    "searcher": "writes search queries (short prompts: a small fast model is fine)",
    "analyser": "reads web pages and extracts offers/facts (long inputs: cheap model with big context)",
    "adapter": "writes the CV and cover letter (best quality model you have)",
    "evaluator": "recruiter panel that criticises the application (strong model)",
    "assistant": "chat assistant over your results (Assistant tab)",
}
KNOWN_MODELS = [
    "gemini:gemini-3.5-flash", "gemini:gemini-3.5-flash-lite", "gemini:gemini-3.1-flash-lite",
    "gemini:gemini-3.6-flash", "gemini:gemini-3.8-flash", "gemini:gemini-flash-latest",
    "gemini:gemini-2.5-flash", "gemini:gemini-2.5-flash-lite", "gemini:gemini-2.5-pro",
    "groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b", "groq:llama-3.1-8b-instant",
    "groq:llama-3.3-70b-versatile", "openrouter:deepseek/deepseek-chat-v3.1:free",
    "anthropic:claude-sonnet-5-5", "anthropic:claude-haiku-5-5", "openai:gpt-5-mini",
    "ollama:qwen3:4b", "ollama:qwen3:1.7b",
]


def _editor(value: str, language: str):
    return ui.codemirror(value, language=language, line_wrapping=True).classes("w-full h-[60vh] border rounded")


def build_settings(ws: Workspace, on_saved=lambda: None) -> None:
    missing = ws.missing()
    if missing:
        with ui.card().classes("w-full bg-amber-1").props("flat bordered"):
            ui.label("Some of your files do not exist yet: " + ", ".join(str(p.relative_to(ws.root))
                                                                         for p in missing)).classes("text-sm")

            def create():
                created = ws.ensure()
                ui.notify(f"Created {len(created)} file(s) from the templates. Reloading…", type="positive")
                ui.navigate.reload()

            ui.button("Create them from the templates", icon="auto_fix_high", on_click=create).props("unelevated")
        return

    with ui.tabs().classes("w-full").props("align=left dense") as tabs:
        t_keys = ui.tab("API keys", icon="key")
        t_models = ui.tab("Models & settings", icon="tune")
        t_profile = ui.tab("Master profile", icon="person")
        t_cond = ui.tab("Conditions", icon="rule")
        t_check = ui.tab("Check setup", icon="health_and_safety")
    with ui.tab_panels(tabs, value=t_keys).classes("w-full").props("keep-alive"):
        with ui.tab_panel(t_keys):
            _keys_panel(ws, on_saved)
        with ui.tab_panel(t_models):
            _models_panel(ws, on_saved)
        with ui.tab_panel(t_profile):
            _profile_panel(ws)
        with ui.tab_panel(t_cond):
            _conditions_panel(ws)
        with ui.tab_panel(t_check):
            _check_panel(ws)


# ----------------------------------------------------------------------------- .env
def _keys_panel(ws: Workspace, on_saved) -> None:
    ui.label("Your API keys are stored only in the .env file of this folder, never in settings.yaml or the "
             "reports. Several keys for one provider: separate them with commas; they are rotated when one hits "
             "its rate limit.").classes("text-sm text-grey-8")
    inputs = {}
    with ui.grid(columns=2).classes("w-full gap-x-6 gap-y-2 mt-2 max-md:grid-cols-1"):
        for var in ws.read_env():
            with ui.column().classes("gap-0 w-full"):
                inp = ui.input(var.name, value=var.value, password=True, password_toggle_button=True) \
                    .classes("w-full font-mono").props("dense outlined")
                n = len([k for k in var.value.split(",") if k.strip()])
                hint = (f"{n} key(s) · " if n else "") + var.comment
                ui.label(hint).classes("text-xs text-grey-6")
                inputs[var.name] = inp

    def save():
        ws.write_env({k: v.value or "" for k, v in inputs.items()})
        ui.notify("Saved .env (keys are active for the next run)", type="positive")
        on_saved()

    with ui.row().classes("mt-3"):
        ui.button("Save keys", icon="save", on_click=save).props("unelevated")
    ui.label("Where to get free keys: Gemini → aistudio.google.com/apikey · Groq → console.groq.com/keys · "
             "OpenRouter → openrouter.ai/keys").classes("text-xs text-grey-7 mt-2")


# ----------------------------------------------------------------------------- settings.yaml
def _models_panel(ws: Workspace, on_saved) -> None:
    with ui.tabs().props("dense align=left").classes("text-grey-8") as sub:
        f_tab = ui.tab("Form")
        y_tab = ui.tab("settings.yaml (all options)")
    with ui.tab_panels(sub, value=f_tab).classes("w-full").props("keep-alive"):
        with ui.tab_panel(f_tab).classes("px-0"):
            form_area = ui.column().classes("w-full")
        with ui.tab_panel(y_tab).classes("px-0"):
            yaml_area = ui.column().classes("w-full")

    def build_form():
        form_area.clear()
        try:
            s = ws.settings()
        except Exception as e:
            with form_area:
                ui.label(f"settings.yaml is invalid, fix it in the YAML tab: {e}").classes("text-negative")
            return
        fields: dict[tuple, object] = {}
        providers = list(s.llm.providers)
        options = sorted(set(KNOWN_MODELS) | {t for chain in s.llm.roles.values() for t in chain})
        with form_area:
            ui.label("Models per agent (ordered fallback chain: if the first is rate-limited or down, the next "
                     "one is used). Format provider:model. Type a new one and press Enter.") \
                .classes("text-sm text-grey-8")
            for role, chain in s.llm.roles.items():
                with ui.row().classes("w-full items-center no-wrap gap-3"):
                    with ui.column().classes("gap-0 w-52 shrink-0"):
                        ui.label(role.capitalize()).classes("font-semibold")
                        ui.label(ROLE_HELP.get(role, "")).classes("text-xs text-grey-6 leading-tight")
                    fields[("llm", "roles", role)] = ui.select(
                        options, value=list(chain), multiple=True, with_input=True, new_value_mode="add-unique") \
                        .props("use-chips dense outlined").classes("flex-1")

            ui.separator().classes("my-3")
            ui.label("Providers: client-side limits per key").classes("font-semibold")
            ui.label("rpm = requests per minute this app allows itself; rpd = daily cap you know of (only used to "
                     "show what is left on the dashboard, 0 = unknown).").classes("text-xs text-grey-7")
            with ui.grid(columns=3).classes("gap-x-4 gap-y-1 max-md:grid-cols-1"):
                for name in providers:
                    if name == "mock":
                        continue
                    p = s.llm.providers[name]
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.label(name).classes("w-24 font-mono text-sm")
                        fields[("llm", "providers", name, "rpm")] = ui.number("rpm", value=p.rpm, min=0,
                                                                              format="%d").props("dense").classes("w-20")
                        fields[("llm", "providers", name, "rpd")] = ui.number("rpd", value=p.rpd, min=0,
                                                                              format="%d").props("dense").classes("w-24")

            ui.separator().classes("my-3")
            ui.label("Free-tier limits per model").classes("font-semibold")
            ui.label("Copy them from AI Studio → Usage & limits (they differ per account). The app then skips a "
                     "model before it is refused and shows what is left on the dashboard. Left at 0, the limit is "
                     "learned from the first 429 the provider sends.").classes("text-xs text-grey-7")
            models = sorted({t for chain in s.llm.roles.values() for t in chain
                             if not t.startswith(("ollama:", "mock:"))})
            with ui.grid(columns=2).classes("gap-x-6 gap-y-0 max-md:grid-cols-1"):
                for t in models:
                    lim = s.llm.limits.get(t, {})
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.label(t).classes("w-64 font-mono text-xs truncate")
                        for k, w in (("rpm", "w-16"), ("rpd", "w-20"), ("tpm", "w-24")):
                            fields[("llm", "limits", t, k)] = ui.number(k, value=lim.get(k, 0), min=0,
                                                                         format="%d").props("dense").classes(w)

            ui.separator().classes("my-3")
            with ui.grid(columns=3).classes("w-full gap-x-6 gap-y-1 max-md:grid-cols-1"):
                with ui.column().classes("gap-1"):
                    ui.label("Web search").classes("font-semibold")
                    fields[("search", "provider")] = ui.select(
                        ["duckduckgo", "gemini", "tavily", "brave", "serper", "searxng"], value=s.search.provider,
                        label="main provider").props("dense")
                    fields[("search", "fallbacks")] = ui.select(
                        ["duckduckgo", "gemini", "tavily", "brave", "serper", "searxng"], value=list(s.search.fallbacks),
                        multiple=True, label="fallbacks (in order)").props("dense use-chips")
                    ui.label("gemini = Google Search through your Gemini key (free daily quota)") \
                        .classes("text-[11px] text-grey-6")
                    fields[("search", "timeout")] = ui.number("timeout per search (s)", value=s.search.timeout,
                                                              min=3, max=120, format="%d").props("dense")
                    fields[("search", "daily_caps", "gemini")] = ui.number(
                        "gemini searches per day", value=s.search.daily_caps.get("gemini", 0), min=0,
                        format="%d").props("dense")
                    fields[("search", "region")] = ui.input("region", value=s.search.region).props("dense")
                    fields[("search", "results_per_query")] = ui.number("results per query",
                                                                        value=s.search.results_per_query,
                                                                        min=1, format="%d").props("dense")
                    fields[("search", "pages_per_query")] = ui.number("pages downloaded per query",
                                                                      value=s.search.pages_per_query, min=0,
                                                                      format="%d").props("dense")
                    fields[("fetch", "use_playwright")] = ui.switch("render JavaScript pages (Playwright)",
                                                                    value=s.fetch.use_playwright)
                with ui.column().classes("gap-1"):
                    ui.label("Hyper-parameters").classes("font-semibold")
                    for key in ("search_depth", "queries_per_round", "supervision_depth", "investigation_depth",
                                "adversarial_depth", "max_offers_assessed", "max_companies", "max_applications"):
                        fields[("hyper", key)] = ui.number(key.replace("_", " "), value=getattr(s.hyper, key),
                                                           min=0, format="%d").props("dense")
                with ui.column().classes("gap-1"):
                    ui.label("Evaluation & RAG").classes("font-semibold")
                    ui.label("Target panel score").classes("text-xs text-grey-7")
                    fields[("hyper", "target_score")] = ui.slider(min=40, max=100, step=1,
                                                                  value=s.hyper.target_score).props("label-always")
                    fields[("hyper", "personas")] = ui.input_chips("recruiter personas", value=list(s.hyper.personas),
                                                                   new_value_mode="add-unique").props("dense")
                    fields[("hyper", "skip_non_compliant")] = ui.switch(
                        "skip companies that fail my ethical rules", value=s.hyper.skip_non_compliant)
                    fields[("rag", "embedder")] = ui.select(["fastembed", "ollama", "hashing"], value=s.rag.embedder,
                                                            label="embedder").props("dense")
                    fields[("rag", "top_k")] = ui.number("chunks retrieved (top k)", value=s.rag.top_k, min=1,
                                                         format="%d").props("dense")
                    fields[("llm", "temperature")] = ui.number("temperature", value=s.llm.temperature, min=0,
                                                               max=2, step=0.1).props("dense").classes("w-28")
                    fields[("llm", "cache")] = ui.switch("cache identical LLM requests", value=s.llm.cache)

        def current(path):
            obj = s
            for k in path:
                if isinstance(obj, dict):
                    obj = obj.get(k, 0 if path[-1] in ("rpm", "rpd", "tpm") or path[1] == "daily_caps" else None)
                else:
                    obj = getattr(obj, k)
            return obj

        def save_form():
            updates = {}
            for path, el in fields.items():
                v = el.value
                if isinstance(v, float) and v.is_integer() and path[-1] not in ("temperature",):
                    v = int(v)
                if v == current(path):
                    continue  # unchanged: the file keeps its formatting and comments
                updates[path] = v
            text = ws.update_yaml(ws.settings_file, updates)
            err = ws.validate_settings_text(text)
            if err:
                ui.notify(f"Not saved: {err[:300]}", type="negative", multi_line=True)
                return
            ws.save_text(ws.settings_file, text)
            ui.notify("Saved config/settings.yaml (a backup is in .backups/)", type="positive")
            build_yaml()
            on_saved()

        with form_area:
            ui.button("Save settings", icon="save", on_click=save_form).props("unelevated").classes("mt-3")

    def build_yaml():
        yaml_area.clear()
        with yaml_area:
            ui.label(str(ws.settings_file)).classes("text-xs text-grey-6 font-mono")
            ed = _editor(ws.read_text(ws.settings_file), "YAML")
            msg = ui.label().classes("text-sm")

            def validate():
                err = ws.validate_settings_text(ed.value)
                msg.text = "✔ valid" if not err else f"✖ {err}"
                msg.classes(replace="text-sm " + ("text-positive" if not err else "text-negative whitespace-pre-wrap"))
                return err

            def save():
                if validate():
                    ui.notify("Not saved: fix the errors first", type="negative")
                    return
                ws.save_text(ws.settings_file, ed.value)
                ui.notify("Saved config/settings.yaml", type="positive")
                build_form()
                on_saved()

            with ui.row():
                ui.button("Validate", icon="rule", on_click=validate).props("outline")
                ui.button("Save", icon="save", on_click=save).props("unelevated")

    build_form()
    build_yaml()


# ----------------------------------------------------------------------------- master profile
def _profile_panel(ws: Workspace) -> None:
    ui.label("Everything about you, as detailed as possible: one '### ' heading per project or experience, with "
             "numbers and stack. The agents pick what fits each offer and never invent anything that is not here.") \
        .classes("text-sm text-grey-8")
    with ui.row().classes("w-full items-center gap-4"):
        stats = ui.label().classes("text-xs text-grey-7")
        ui.space()

        async def upload(e):
            text = await e.file.text()
            ed.value = text
            ui.notify("Loaded the file into the editor: review it, then Save", type="info")

        ui.upload(label="Load a .md / .txt file", on_upload=upload, auto_upload=True, max_files=1) \
            .props("accept=.md,.txt flat dense").classes("w-64")
    with ui.splitter(value=50).classes("w-full") as split:
        with split.before:
            ed = _editor(ws.read_text(ws.profile), "Markdown")
        with split.after:
            with ui.scroll_area().classes("h-[60vh] w-full border rounded px-4"):
                preview = ui.markdown(ws.read_text(ws.profile))

    def update_preview():
        preview.content = ed.value
        words = len(ed.value.split())
        sections = sum(1 for ln in ed.value.splitlines() if ln.startswith("### "))
        stats.text = f"{words} words · {sections} project/experience sections (### headings)" + \
                     ("  · tip: more detail gives better CVs" if words < 400 else "")

    ed.on_value_change(lambda _: update_preview())
    update_preview()

    def save():
        ws.save_text(ws.profile, ed.value)
        ui.notify("Saved my_profile/master_profile.md (a backup is in .backups/)", type="positive")

    ui.button("Save profile", icon="save", on_click=save).props("unelevated").classes("mt-2")


# ----------------------------------------------------------------------------- conditions
COND_LISTS = [
    ("offer_types", "Offer types", "PFE, pre-embauche, CDI, CDD, stage…"),
    ("locations", "Locations", "cities, 'Remote'…"),
    ("languages", "Languages of offers", "fr, en, ar"),
    ("excluded_companies", "Excluded companies", "never apply there (hard filter)"),
    ("excluded_sectors", "Excluded sectors", "judged by the agents"),
    ("excluded_keywords", "Excluded keywords", "an offer containing one is dropped (hard filter)"),
]
COND_TEXT_LISTS = [
    ("ethical_rules", "Ethical rules (one per line)",
     "Plain language. Each company is checked against THESE rules only: compliant / doubtful / non compliant."),
    ("dealbreakers", "Dealbreakers (one per line)", "e.g. Unpaid internship"),
]


def _conditions_panel(ws: Workspace) -> None:
    with ui.tabs().props("dense align=left").classes("text-grey-8") as sub:
        f_tab = ui.tab("Form")
        y_tab = ui.tab("conditions.yaml")
    with ui.tab_panels(sub, value=f_tab).classes("w-full").props("keep-alive"):
        with ui.tab_panel(f_tab).classes("px-0"):
            form_area = ui.column().classes("w-full")
        with ui.tab_panel(y_tab).classes("px-0"):
            yaml_area = ui.column().classes("w-full")

    def build_form():
        form_area.clear()
        data = ws.load_yaml(ws.conditions)
        fields = {}
        with form_area:
            with ui.grid(columns=2).classes("w-full gap-x-6 gap-y-2 max-md:grid-cols-1"):
                for key, label, hint in COND_LISTS:
                    with ui.column().classes("gap-0 w-full"):
                        fields[key] = ui.input_chips(label, value=[str(x) for x in (data.get(key) or [])],
                                                     new_value_mode="add-unique", clearable=True) \
                            .props("dense outlined").classes("w-full")
                        ui.label(hint + " · type and press Enter").classes("text-xs text-grey-6")
            for key, label, hint in COND_TEXT_LISTS:
                fields[key] = ui.textarea(label, value="\n".join(str(x) for x in (data.get(key) or []))) \
                    .props("outlined autogrow").classes("w-full mt-2")
                ui.label(hint).classes("text-xs text-grey-6")
            with ui.row().classes("w-full gap-6 items-center mt-2"):
                fields["remote_ok"] = ui.switch("Remote is OK", value=bool(data.get("remote_ok", True)))
                fields["min_monthly_salary"] = ui.input("Minimum monthly salary",
                                                        value=str(data.get("min_monthly_salary") or "")) \
                    .props("dense outlined").classes("w-72")
            fields["notes"] = ui.textarea("Notes / preferences", value=str(data.get("notes") or "")) \
                .props("outlined autogrow").classes("w-full")

            def save():
                updates = {}
                for key, el in fields.items():
                    v = el.value
                    if key in dict((k, 1) for k, _, _ in COND_TEXT_LISTS):
                        v = [ln.strip() for ln in (v or "").splitlines() if ln.strip()]
                    if key == "min_monthly_salary":
                        v = v or None
                    updates[(key,)] = v
                text = ws.update_yaml(ws.conditions, updates)
                err = ws.validate_conditions_text(text)
                if err:
                    ui.notify(f"Not saved: {err[:300]}", type="negative", multi_line=True)
                    return
                ws.save_text(ws.conditions, text)
                ui.notify("Saved my_profile/conditions.yaml", type="positive")
                build_yaml()

            ui.button("Save conditions", icon="save", on_click=save).props("unelevated").classes("mt-2")

    def build_yaml():
        yaml_area.clear()
        with yaml_area:
            ed = _editor(ws.read_text(ws.conditions), "YAML")
            msg = ui.label().classes("text-sm")

            def save():
                err = ws.validate_conditions_text(ed.value)
                if err:
                    msg.text = f"✖ {err}"
                    msg.classes(replace="text-sm text-negative whitespace-pre-wrap")
                    return
                ws.save_text(ws.conditions, ed.value)
                msg.text = "✔ saved"
                msg.classes(replace="text-sm text-positive")
                build_form()

            ui.button("Validate & save", icon="save", on_click=save).props("unelevated")

    build_form()
    build_yaml()


# ----------------------------------------------------------------------------- doctor
def _check_panel(ws: Workspace) -> None:
    ui.label("Checks your keys, the embedding model, web search and Ollama (same as `jobhunter doctor`). "
             "“Ping models” sends one tiny request per agent (uses a few tokens).").classes("text-sm text-grey-8")
    out = ui.column().classes("w-full mt-2")
    with ui.row():
        b1 = ui.button("Run checks", icon="play_arrow", on_click=lambda: go(False)).props("unelevated")
        b2 = ui.button("Run checks + ping models", icon="network_ping", on_click=lambda: go(True)).props("outline")
    spinner = ui.spinner(size="lg")
    spinner.set_visibility(False)

    async def go(ping: bool):
        b1.disable()
        b2.disable()
        spinner.set_visibility(True)
        out.clear()
        try:
            results = await run.io_bound(doctor_checks, ws, ping)
        finally:
            b1.enable()
            b2.enable()
            spinner.set_visibility(False)
        with out:
            for ok, title, detail in results:
                with ui.row().classes("items-start no-wrap gap-2"):
                    ui.icon({True: "check_circle", False: "cancel", None: "info"}[ok]).classes(
                        {True: "text-positive", False: "text-negative", None: "text-grey-6"}[ok] + " text-xl")
                    with ui.column().classes("gap-0"):
                        ui.label(title).classes("font-semibold")
                        if detail:
                            ui.label(detail).classes("text-sm text-grey-8 whitespace-pre-wrap")


def doctor_checks(ws: Workspace, ping: bool) -> list[tuple[bool | None, str, str]]:
    import httpx

    res: list[tuple[bool | None, str, str]] = []
    try:
        s = ws.settings()
        res.append((True, "settings.yaml is valid", str(ws.settings_file)))
    except Exception as e:
        return [(False, "settings.yaml is invalid", str(e))]
    for role, chain in s.llm.roles.items():
        usable = [c for c in chain if (p := s.llm.providers.get(c.split(":")[0])) and p.resolved_keys()
                  and not c.startswith("ollama:")]
        res.append((bool(usable), f"Agent {role}",
                    ("usable now: " + ", ".join(usable)) if usable else
                    "no cloud model with a key in its chain (only Ollama, if running): add a key"))
    try:
        r = httpx.get(s.llm.providers["ollama"].base_url.removesuffix("/v1") + "/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        res.append((True, "Ollama reachable", "models: " + (", ".join(models) or "none pulled")))
    except Exception:
        res.append((None, "Ollama not running (optional)", ""))
    try:
        from ..rag.embeddings import make_embedder

        t0 = time.time()
        e = make_embedder(s.rag)
        res.append((True, f"Embedder OK: {s.rag.embedder}", f"dim {e.dim}, loaded in {time.time() - t0:.1f}s"))
    except Exception as ex:
        res.append((False, "Embedder failed", f"{ex}\nTip: set rag.embedder: hashing to test without it."))
    try:
        from ..search.providers import make_search

        found = make_search(s.search).provider.search("stage PFE data science Casablanca", 3)
        res.append((bool(found), f"Web search ({s.search.provider})", f"{len(found)} results"))
    except Exception as ex:
        res.append((False, f"Web search failed ({s.search.provider})", str(ex)))
    if ping:
        from ..llm.client import LLMRouter

        llm = LLMRouter(s)
        for role in s.llm.roles:
            try:
                t0 = time.time()
                ans = llm.chat(role, [{"role": "user", "content": "Reply with the word OK."}], max_tokens=20,
                               use_cache=False)
                res.append((True, f"Ping {role}", f"{ans.strip()[:40]!r} in {time.time() - t0:.1f}s"))
            except Exception as ex:
                res.append((False, f"Ping {role}", str(ex)[:400]))
    return res
