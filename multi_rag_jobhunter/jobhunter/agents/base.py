"""Common base class: an agent = a role name + a system prompt + access to shared tools."""
from __future__ import annotations

import json
from dataclasses import dataclass

from pydantic import BaseModel

from ..config import Settings
from ..llm.client import LLMRouter
from ..rag.retriever import Retriever
from ..rag.store import KnowledgeBase
from ..utils import Tracer


@dataclass
class AgentContext:
    """Everything an agent may use. Agents never talk to each other directly: the pipeline
    passes their typed outputs around (a 'blackboard' / supervisor pattern)."""

    settings: Settings
    llm: LLMRouter
    kb: KnowledgeBase
    retriever: Retriever
    tracer: Tracer


class Agent:
    role: str = "agent"

    def __init__(self, ctx: AgentContext):
        self.ctx = ctx

    @property
    def hyper(self):
        return self.ctx.settings.hyper

    def ask(self, system: str, user: str, schema: type[BaseModel], task: str, **kw):
        self.ctx.tracer.log("agent_request", agent=self.role, task=task, prompt_chars=len(user))
        out = self.ctx.llm.structured(self.role, system, user, schema, task=task, **kw)
        self.ctx.tracer.log("agent_response", agent=self.role, task=task,
                            output=json.loads(out.model_dump_json())
                            if len(out.model_dump_json()) < 4000 else "<large>")
        return out


def dump(model: BaseModel | dict | list, exclude_empty: bool = True) -> str:
    """Compact JSON for prompts (empty fields removed = fewer tokens)."""
    if isinstance(model, BaseModel):
        data = model.model_dump(exclude_defaults=exclude_empty)
    else:
        data = model
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
