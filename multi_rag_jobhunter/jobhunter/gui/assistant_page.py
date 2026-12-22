"""Assistant tab: chat with the 6th agent about everything already found."""
from __future__ import annotations

import json
import time
from pathlib import Path

from nicegui import run, ui

from .workspace import Workspace


def _kb(ws: Workspace, demo: bool):
    from ..rag.store import KnowledgeBase

    s = ws.settings()
    if demo:
        s = s.use_mock()
        d = ws.root / "demo_data"
    else:
        d = Path(s.paths.data_dir)
        d = d if d.is_absolute() else ws.root / d
    return s, KnowledgeBase(d / "jobhunter.db")


def _bot(ws: Workspace, demo: bool):
    """Slow the first time (loads the embedding model): always call it in a worker thread."""
    from ..agents import AgentContext, Assistant
    from ..llm.client import LLMRouter
    from ..rag.embeddings import make_embedder
    from ..rag.retriever import Retriever
    from ..utils import Tracer

    s, kb = _kb(ws, demo)
    return Assistant(AgentContext(s, LLMRouter(s, kb, "assistant"), kb, Retriever(kb, make_embedder(s.rag), s.rag),
                                  Tracer(None)))


def build_assistant(ws: Workspace) -> None:
    state: dict = {"conversation": None, "bot": None, "demo": False}

    with ui.row().classes("w-full gap-4 items-start no-wrap max-lg:flex-wrap"):
        # ------------------------------------------------------------ left: conversations + focus
        with ui.card().classes("w-[300px] max-lg:w-full").props("flat bordered"):
            src = ui.toggle({"real": "My data", "demo": "Demo data"}, value="real")
            ui.button("New conversation", icon="add_comment", on_click=lambda: new_conversation()) \
                .props("unelevated").classes("w-full mt-2")
            ui.label("Focus (optional)").classes("text-xs text-grey-7 mt-3")
            focus = ui.select([], multiple=True, with_input=True, label="Companies / offers to talk about") \
                .props("use-chips dense outlined").classes("w-full")
            ui.label("Past conversations").classes("text-xs text-grey-7 mt-3")
            convo_list = ui.column().classes("w-full gap-1")

        # ------------------------------------------------------------ right: chat
        with ui.card().classes("flex-1 min-w-0").props("flat bordered"):
            with ui.row().classes("items-center w-full"):
                ui.icon("support_agent").classes("text-2xl text-primary")
                ui.label("Assistant").classes("text-lg font-semibold")
                ui.label("Answers from your offers, company dossiers, applications and every page already read "
                         "(it does not search the web). It shows what it looked up.").classes("text-xs text-grey-7")
            with ui.scroll_area().classes("w-full h-[58vh] border rounded bg-grey-1") as scroller:
                messages = ui.column().classes("w-full p-2 gap-2")
            suggestions = ui.row().classes("w-full gap-1 mt-1")
            with ui.row().classes("w-full items-center no-wrap mt-1"):
                inp = ui.input(placeholder="e.g. Which 3 offers should I apply to first, and why?") \
                    .props("outlined dense").classes("flex-1")
                send_btn = ui.button(icon="send", on_click=lambda: send()).props("unelevated round")
            with ui.row().classes("gap-1"):
                for q in ("Summarise my best offers", "Compare the companies I investigated",
                          "Which red flags did you find?", "How can I improve my weakest application?"):
                    ui.chip(q, on_click=lambda q=q: send(q)).props("dense outline clickable")

    async def bot():
        demo = src.value == "demo"
        if state["bot"] is None or state["demo"] != demo:
            state["bot"], state["demo"] = await run.io_bound(_bot, ws, demo), demo
        return state["bot"]

    def kb():
        return _kb(ws, src.value == "demo")[1]

    def conversations(k) -> list[dict]:
        rows = k.query("SELECT conversation, MIN(created_at) AS t, COUNT(*) AS n, "
                       "(SELECT content FROM chat_messages c2 WHERE c2.conversation=c.conversation AND role='user' "
                       "ORDER BY id LIMIT 1) AS first FROM chat_messages c GROUP BY conversation ORDER BY t DESC "
                       "LIMIT 12")
        return [dict(r) for r in rows]

    def load_side():
        try:
            k = kb()
        except Exception as e:
            ui.notify(f"Cannot open the knowledge base: {e}", type="negative")
            return
        opts = [r["name"] for r in k.query("SELECT name FROM companies ORDER BY name")]
        for r in k.query("SELECT data FROM offers ORDER BY last_seen DESC LIMIT 60"):
            d = json.loads(r["data"])
            opts.append(f"{d.get('title', '')} @ {d.get('company', '')}")
        focus.options = list(dict.fromkeys(opts))
        focus.update()
        convo_list.clear()
        with convo_list:
            for c in conversations(k):
                label = (c["first"] or "…")[:40]
                ui.button(f"{time.strftime('%d/%m %H:%M', time.localtime(c['t']))} · {label}",
                          on_click=lambda c=c: open_conversation(c["conversation"])) \
                    .props("flat dense no-caps align=left").classes("w-full text-left text-xs")

    def bubble(role: str, text: str, sources: list[str] | None = None, lookups: list[dict] | None = None):
        with messages:
            with ui.chat_message(name="You" if role == "user" else "Assistant", sent=role == "user").props("bg-color=blue-1" if role != "user" else "bg-color=grey-3"):
                ui.markdown(text)
                if sources:
                    with ui.row().classes("gap-1 mt-1"):
                        for s_ in sources[:8]:
                            if s_.startswith("http"):
                                ui.link(s_[:60], s_, new_tab=True).classes("text-[11px]")
                            else:
                                ui.badge(s_[:50], color="grey-5").classes("text-[11px]")
                if lookups:
                    with ui.expansion(f"What I looked up ({len(lookups)})", icon="manage_search") \
                            .classes("text-xs w-full").props("dense"):
                        for x in lookups:
                            ui.label(f"{x['tool']}({x['argument']})").classes("font-mono text-xs font-semibold")
                            ui.label(x["result"][:1500]).classes("text-[11px] whitespace-pre-wrap text-grey-8")
        scroller.scroll_to(percent=1.0)

    def show_suggestions(items: list[str]):
        suggestions.clear()
        with suggestions:
            for q in items:
                ui.chip(q, icon="lightbulb", on_click=lambda q=q: send(q)).props("dense clickable color=blue-1")

    def new_conversation():
        state["conversation"] = None
        messages.clear()
        suggestions.clear()
        with messages:
            ui.label("Ask anything about the offers, companies and applications found so far.") \
                .classes("text-sm text-grey-7 p-2")

    def open_conversation(cid: str):
        state["conversation"] = cid
        messages.clear()
        for r in kb().query("SELECT role, content, sources FROM chat_messages WHERE conversation=? ORDER BY id",
                            (cid,)):
            bubble(r["role"], r["content"], json.loads(r["sources"] or "[]"))

    async def send(text: str | None = None):
        msg = (text or inp.value or "").strip()
        if not msg:
            return
        inp.value = ""
        if state["conversation"] is None:
            messages.clear()
        bubble("user", msg)
        send_btn.disable()
        with messages:
            thinking = ui.spinner("dots", size="lg")
        try:
            b = await bot()
            r = await run.io_bound(b.chat, msg, state["conversation"], list(focus.value or []))
        except Exception as e:
            thinking.delete()
            bubble("assistant", f"Sorry, that failed: `{e}`. Check your keys in Settings → Check setup.")
            send_btn.enable()
            return
        thinking.delete()
        state["conversation"] = r["conversation"]
        bubble("assistant", r["answer"], r["sources"], r["lookups"])
        show_suggestions(r["suggestions"])
        send_btn.enable()
        load_side()

    inp.on("keydown.enter", lambda: send())
    src.on_value_change(lambda _: (new_conversation(), load_side()))
    new_conversation()
    load_side()
