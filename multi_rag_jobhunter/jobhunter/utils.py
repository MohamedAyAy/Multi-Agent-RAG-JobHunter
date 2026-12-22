"""Small shared helpers: console output and the agent trace file."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from typing import Callable

from rich.console import Console
from rich.text import Text

# ----------------------------------------------------------------------------- live hooks
# The GUI (or any other observer) registers callbacks here to watch a run live.
# They are plain function lists so the core code has no dependency on the GUI.
TRACE_HOOKS: list[Callable[[str, dict], None]] = []   # called with (event, data) for every trace event
LOG_HOOKS: list[Callable[[str], None]] = []           # called with the plain text of every console.log line


def emit(event: str, **data) -> None:
    """Send an event to the live observers only (not written to the trace file)."""
    for hook in list(TRACE_HOOKS):
        try:
            hook(event, data)
        except Exception:  # an observer must never break a run
            pass


class _Console(Console):
    def log(self, *objects, **kwargs) -> None:  # type: ignore[override]
        super().log(*objects, **kwargs)
        if not LOG_HOOKS:
            return
        try:
            plain = " ".join(Text.from_markup(o).plain if isinstance(o, str) else str(o) for o in objects)
        except Exception:
            plain = " ".join(str(o) for o in objects)
        for hook in list(LOG_HOOKS):
            try:
                hook(plain)
            except Exception:
                pass


console = _Console(highlight=False)

# ----------------------------------------------------------------------------- cancellation
CANCEL = threading.Event()
SKIP_PHASES: set[str] = set()  # phases the user asked to cut short while the run is going (GUI button)
STAGES = ("discovery", "investigation", "applications")


class RunCancelled(KeyboardInterrupt):
    """Raised inside a run when the user pressed Stop in the GUI (treated like Ctrl+C)."""


def check_cancel() -> None:
    if CANCEL.is_set():
        raise RunCancelled("run stopped by the user")


def sleep(seconds: float) -> None:
    """time.sleep that wakes up immediately when the run is cancelled."""
    if CANCEL.wait(max(0.0, seconds)):
        raise RunCancelled("run stopped by the user")


class Tracer:
    """Append-only JSONL log of everything the agents do (one line per event).

    Reading ``data/traces/<run_id>.jsonl`` is the best way to *see* the multi-agent
    conversation: who asked what, which model answered, how long it took.
    """

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **data) -> None:
        emit(event, **data)
        if not self.path:
            return
        rec = {"t": round(time.time(), 2), "event": event, **data}
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def tag(name: str, content: str) -> str:
    """Wrap prompt data in XML-like tags: models separate instructions from data better."""
    return f"<{name}>\n{content.strip()}\n</{name}>"


def truncate(text: str, max_chars: int) -> str:
    text = text or ""
    return text if len(text) <= max_chars else text[: max_chars - 20] + "\n…[truncated]"
