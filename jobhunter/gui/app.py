"""The graphical interface:  ``jobhunter gui``  (opens http://localhost:8080 in your browser).

Built with NiceGUI: pure Python, rendered in the browser (Vue/Quasar), and updated live over a
websocket, so the dashboard changes while the agents work without reloading the page.
The pipeline itself is the same code as the CLI; it runs in a background thread and the GUI
only listens to its events (see ``monitor.py``).
"""
from __future__ import annotations

import os
from pathlib import Path

from nicegui import app, ui

from .. import __version__
from .assistant_page import build_assistant
from .dashboard import build_dashboard
from .knowledge import build_knowledge
from .monitor import get_monitor
from .results import build_results
from .settings_page import build_settings
from .workspace import Workspace

CSS = """
.q-tab__label{font-weight:500}
.nicegui-log{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#fafafa}
body.body--dark .nicegui-log{background:#1d1d1d}
"""


def create_app(workdir: str | Path = ".") -> Workspace:
    ws = Workspace(workdir)
    os.chdir(ws.root)  # the pipeline uses paths relative to the workspace, like the CLI
    ws.apply_env()
    get_monitor()
    mounts = {}
    for label, d in ws.output_dirs().items():
        d.mkdir(parents=True, exist_ok=True)
        app.add_static_files(f"/files/{label}", str(d))
        mounts[label] = f"/files/{label}"

    @ui.page("/")
    def index():
        ui.add_css(CSS)
        ui.colors(primary="#257de0")
        dark = ui.dark_mode()
        with ui.header().classes("items-center bg-white text-grey-9 border-b px-4 py-1").props("elevated=false"):
            ui.icon("travel_explore").classes("text-3xl text-primary")
            with ui.column().classes("gap-0"):
                ui.label("MultiRAG Job Hunter").classes("text-lg font-bold leading-tight")
                ui.label(f"workspace: {ws.root}").classes("text-xs text-grey-6 font-mono leading-tight")
            ui.space()
            with ui.tabs().props("dense inline-label no-caps") as tabs:
                t_dash = ui.tab("Dashboard", icon="monitor_heart")
                t_set = ui.tab("Settings", icon="settings")
                t_res = ui.tab("Results", icon="description")
                t_chat = ui.tab("Assistant", icon="support_agent")
                t_kb = ui.tab("Knowledge base", icon="psychology")
            ui.space()
            status = ui.badge("idle", color="grey-6").tooltip("run status")
            ui.button(icon="dark_mode", on_click=dark.toggle).props("flat round dense").tooltip("dark mode")
            ui.label(f"v{__version__}").classes("text-xs text-grey-6")

        mon = get_monitor()

        def header_status():
            st = mon.run["status"]
            status.text = st + (f" · {mon.run['phase']}" if mon.busy and mon.run["phase"] else "")
            status.props["color"] = {"running": "primary", "done": "positive", "failed": "negative",
                                     "stopped": "orange-8"}.get(st, "grey-6")
            status.update()

        ui.timer(1.0, header_status)

        results_view = {}

        def goto_results(output: str | None = None):
            tabs.value = t_res
            if "v" in results_view:
                results_view["v"].refresh(output)

        with ui.tab_panels(tabs, value=t_dash).classes("w-full").props("keep-alive animated=false"):
            with ui.tab_panel(t_dash):
                build_dashboard(ws, goto_results)
            with ui.tab_panel(t_set):
                build_settings(ws)
            with ui.tab_panel(t_res):
                results_view["v"] = build_results(ws, mounts)
            with ui.tab_panel(t_chat):
                build_assistant(ws)
            with ui.tab_panel(t_kb):
                build_knowledge(ws)

        def on_tab(e):
            if e.value == t_res.props.get("name") or e.value == "Results":
                results_view["v"].refresh()

        tabs.on_value_change(on_tab)

    return ws


def main(workdir: str = ".", host: str = "127.0.0.1", port: int = 8080, show: bool = True,
         native: bool = False) -> None:
    create_app(workdir)
    ui.run(host=host, port=port, title="MultiRAG Job Hunter", favicon="🔎", show=show, reload=False,
           native=native, reconnect_timeout=30, show_welcome_message=True)
