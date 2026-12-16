"""Small shared helpers: console output and the agent trace file."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from rich.console import Console

console = Console(highlight=False)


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
