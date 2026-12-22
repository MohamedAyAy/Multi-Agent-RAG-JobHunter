"""Knowledge-base tab: what the agents remember, questions to it, sharing with friends."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from nicegui import run, ui

from .workspace import Workspace


def _bundle(ws: Workspace, demo: bool, mock: bool):
    from ..llm.client import LLMRouter
    from ..rag.embeddings import make_embedder
    from ..rag.retriever import Retriever
    from ..rag.store import KnowledgeBase

    s = ws.settings()
    if demo or mock:
        s = s.use_mock()
    d = ws.root / "demo_data" if demo else Path(s.paths.data_dir)
    d = d if d.is_absolute() else ws.root / d
    kb = KnowledgeBase(d / "jobhunter.db")
    return kb, Retriever(kb, make_embedder(s.rag), s.rag), LLMRouter(s, kb, "kb"), s


def build_knowledge(ws: Workspace) -> None:
    src = ui.toggle({"real": "My knowledge base", "demo": "Demo knowledge base"}, value="real")
    body = ui.column().classes("w-full")

    def render():
        body.clear()
        demo = src.value == "demo"
        with body:
            try:
                kb, *_ = _bundle(ws, demo, True)
            except Exception as e:
                ui.label(f"Cannot open the knowledge base: {e}").classes("text-negative")
                return
            stats = kb.stats()
            with ui.row().classes("w-full gap-2"):
                for k, v in stats.items():
                    with ui.card().classes("p-3 flex-1 min-w-[110px]").props("flat bordered"):
                        ui.label(k.replace("_", " ")).classes("text-xs text-grey-7 uppercase")
                        ui.label(f"{v:,}".replace(",", " ")).classes("text-xl font-semibold")

            # ---------------------------------------------------------------- ask
            with ui.card().classes("w-full mt-3").props("flat bordered"):
                ui.label("Ask the knowledge base").classes("text-lg font-semibold")
                ui.label("RAG question answering over every page, fact and dossier collected so far "
                         "(uses the orchestrator's model; the demo uses the fake LLM).").classes("text-xs text-grey-7")
                with ui.row().classes("w-full items-center no-wrap"):
                    q = ui.input(placeholder="e.g. Which companies hire their PFE interns? What is the salary at …?") \
                        .classes("flex-1").props("outlined dense")
                    ask_btn = ui.button("Ask", icon="send").props("unelevated")
                answer = ui.column().classes("w-full")

                async def ask():
                    if not (q.value or "").strip():
                        return
                    ask_btn.disable()
                    answer.clear()
                    with answer:
                        ui.spinner()
                    try:
                        def work():
                            from ..kb_tools import ask_kb

                            kb2, retr, llm, _ = _bundle(ws, demo, demo)
                            return ask_kb(kb2, retr, llm, q.value)
                        ans = await run.io_bound(work)
                        answer.clear()
                        with answer:
                            ui.markdown(ans.answer)
                            for s_ in ans.sources:
                                ui.link(s_, s_, new_tab=True).classes("text-xs")
                    except Exception as e:
                        answer.clear()
                        with answer:
                            ui.label(f"Failed: {e}").classes("text-negative")
                    finally:
                        ask_btn.enable()

                ask_btn.on_click(ask)
                q.on("keydown.enter", ask)

            # ---------------------------------------------------------------- companies
            rows = []
            for r in kb.query("SELECT * FROM companies ORDER BY name"):
                d = json.loads(r["dossier"] or "{}")
                n = kb.query("SELECT COUNT(*) AS n FROM facts WHERE company_key=?", (r["key"],))[0]["n"]
                rows.append({"name": r["name"], "status": r["status"], "sector": (d.get("sector") or "")[:40],
                             "pressure": d.get("work_pressure", {}).get("level", ""),
                             "pfe": d.get("pfe_to_hire", {}).get("level", ""),
                             "scam": d.get("scam_risk", {}).get("level", ""),
                             "ethics": d.get("ethics", {}).get("status", ""), "facts": n,
                             "updated": time.strftime("%Y-%m-%d", time.localtime(r["updated_at"] or 0))})
            with ui.card().classes("w-full mt-3").props("flat bordered"):
                ui.label(f"Companies remembered ({len(rows)})").classes("text-lg font-semibold")
                ui.aggrid({"columnDefs": [{"headerName": h, "field": f, "filter": True}
                                          for h, f in (("Company", "name"), ("Status", "status"),
                                                       ("Sector", "sector"), ("Pressure", "pressure"),
                                                       ("PFE→hire", "pfe"), ("Scam risk", "scam"),
                                                       ("Ethics", "ethics"), ("Facts", "facts"),
                                                       ("Updated", "updated"))],
                           "rowData": rows, "defaultColDef": {"sortable": True, "resizable": True, "flex": 1}}) \
                    .classes("w-full h-80")

            # ---------------------------------------------------------------- share
            with ui.card().classes("w-full mt-3").props("flat bordered"):
                ui.label("Share with trusted friends").classes("text-lg font-semibold")
                ui.label("The export holds only public web knowledge (companies, facts, offers, pages). Your "
                         "profile, CVs, letters and runs are never included.").classes("text-xs text-grey-7")
                with ui.row().classes("items-center gap-3"):
                    def export():
                        from ..kb_tools import export_kb

                        path = Path(tempfile.mkdtemp()) / f"jobhunter_knowledge_{time.strftime('%Y%m%d')}.zip"
                        counts = export_kb(kb, path)
                        ui.download.file(path, path.name)
                        ui.notify(f"Exported {counts}", type="positive")

                    ui.button("Export knowledge pack", icon="ios_share", on_click=export).props("outline")

                    async def do_import(e):
                        from ..kb_tools import import_kb

                        tmp = Path(tempfile.mkdtemp()) / "pack.zip"
                        await e.file.save(tmp)

                        def work():
                            kb2, retr, _, _ = _bundle(ws, demo, False)
                            return import_kb(kb2, retr, tmp)
                        counts = await run.io_bound(work)
                        ui.notify(f"Imported {counts}", type="positive")
                        render()

                    ui.upload(label="Import a friend's pack (.zip)", on_upload=do_import, auto_upload=True) \
                        .props("accept=.zip flat bordered").classes("w-72")

                    async def reindex():
                        def work():
                            _, retr, _, _ = _bundle(ws, demo, False)
                            return retr.reindex_all()
                        n = await run.io_bound(work)
                        ui.notify(f"Re-embedded {n} chunks", type="positive")

                    ui.button("Re-index embeddings", icon="refresh", on_click=reindex).props("flat") \
                        .tooltip("Needed after changing rag.embedder or rag.embed_model")

    src.on_value_change(lambda _: render())
    render()
