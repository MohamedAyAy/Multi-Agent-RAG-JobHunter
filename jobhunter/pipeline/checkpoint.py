"""Checkpointing (Problem 5: Wi-Fi drops, laptop shuts down, API error...).

The whole workflow is cut into small *named steps* ("discovery:s0:d1",
"company:acme:review1", "apply:acme::data-engineer:r0"...). After each step its
output is stored in SQLite. When a run is resumed, finished steps are skipped and
their stored output is returned instead: no work and no API call is wasted.

Rule for students: a step must be *deterministic given its inputs* and must
return JSON-serialisable data, otherwise resuming could produce inconsistent state.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from ..rag.store import KnowledgeBase
from ..utils import Tracer, check_cancel, console, emit


class Checkpoints:
    def __init__(self, kb: KnowledgeBase, run_id: str, tracer: Tracer | None = None):
        self.kb, self.run_id, self.tracer = kb, run_id, tracer or Tracer(None)

    def get(self, step: str) -> Any | None:
        rows = self.kb.query("SELECT payload FROM checkpoints WHERE run_id=? AND step=? AND status='done'",
                             (self.run_id, step))
        return json.loads(rows[0]["payload"]) if rows else None

    def save(self, step: str, payload: Any, status: str = "done") -> None:
        self.kb.execute("INSERT OR REPLACE INTO checkpoints(run_id, step, status, payload, updated_at) "
                        "VALUES (?,?,?,?,?)",
                        (self.run_id, step, status, json.dumps(payload, ensure_ascii=False, default=str),
                         time.time()))

    def run(self, step: str, fn: Callable[[], Any]) -> Any:
        check_cancel()  # the GUI Stop button takes effect between two steps
        cached = self.get(step)
        if cached is not None:
            self.tracer.log("checkpoint_skip", step=step)
            return cached
        emit("step_start", step=step)
        console.log(f"[cyan]▶ {step}[/]")
        self.save(step, None, status="running")
        result = fn()
        self.save(step, result)
        self.tracer.log("checkpoint_done", step=step)
        return result

    def steps(self) -> list[tuple[str, str]]:
        return [(r["step"], r["status"]) for r in
                self.kb.query("SELECT step, status FROM checkpoints WHERE run_id=? ORDER BY updated_at",
                              (self.run_id,))]
