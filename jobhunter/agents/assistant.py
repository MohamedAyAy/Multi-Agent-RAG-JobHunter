"""The ASSISTANT: a chat agent over everything the team already collected (agent number 6).

It does not search the web. It follows a small *plan → act → answer* loop (a simplified ReAct):
1. **plan**  - the model chooses which knowledge-base tools to call for the last message;
2. **act**   - plain Python runs those tools (SQL queries + hybrid RAG retrieval);
3. **answer**- the model writes the reply from the tool results only, with sources.
Using JSON plans instead of native "function calling" keeps it compatible with every provider
(and with the offline mock LLM).
"""
from __future__ import annotations

import json
import time
import uuid
from difflib import get_close_matches

from .. import prompts
from ..models import AssistantAnswer, AssistantPlan, ToolCall, slugify
from ..rag.retriever import format_hits
from ..utils import tag, truncate
from .base import Agent, dump

HISTORY_TURNS = 8


class Assistant(Agent):
    role = "assistant"

    # ------------------------------------------------------------------ tools
    def _company_key(self, name: str) -> str | None:
        rows = self.ctx.kb.query("SELECT key, name FROM companies")
        keys = {r["key"]: r["name"] for r in rows}
        k = slugify(name)
        if k in keys:
            return k
        for key, nm in keys.items():
            if k and (k in key or key in k or name.lower() in (nm or "").lower()):
                return key
        close = get_close_matches(k, list(keys), n=1, cutoff=0.6)
        return close[0] if close else None

    def tool_search_knowledge(self, query: str) -> tuple[str, list[str]]:
        hits = self.ctx.retriever.search(query or "job offer", k=6, kinds=["web", "snippet"])
        return format_hits(hits, 1800) or "nothing found", [h.url for h in hits]

    def tool_company_dossier(self, name: str) -> tuple[str, list[str]]:
        key = self._company_key(name)
        if key is None:
            known = ", ".join(r["name"] for r in self.ctx.kb.query("SELECT name FROM companies LIMIT 30"))
            return f"No dossier for '{name}'. Known companies: {known or 'none'}", []
        row = self.ctx.kb.get_company(key)
        facts = [f"- [{f['category']}] {f['statement']} ({f['source_url']})" for f in self.ctx.kb.facts(key)[:15]]
        d = json.loads(row["dossier"] or "{}")
        d.pop("sources", None)
        text = f"status: {row['status']}\ndossier: {dump(d)}\nfacts:\n" + "\n".join(facts)
        return truncate(text, 6000), [f"dossier:{row['name']}"] + [f["source_url"] for f in self.ctx.kb.facts(key)[:5]]

    def tool_list_offers(self, flt: str) -> tuple[str, list[str]]:
        words = [w for w in (flt or "").lower().split() if len(w) > 1]
        rows = []
        for r in self.ctx.kb.query("SELECT key, data, assessment FROM offers ORDER BY last_seen DESC LIMIT 400"):
            d, a = json.loads(r["data"]), json.loads(r["assessment"] or "{}")
            blob = " ".join(str(d.get(k, "")) for k in ("title", "company", "location", "offer_type",
                                                       "summary")).lower()
            if words and not all(w in blob for w in words):
                continue
            rows.append((a.get("match_score", -1) if a.get("passes_conditions", True) else -2, d, a))
        rows.sort(key=lambda x: -x[0])
        lines = [f"- {d.get('title')} @ {d.get('company')} ({d.get('location')}, {d.get('offer_type')}) "
                 f"match={a.get('match_score', '?')} passes={a.get('passes_conditions', '?')} "
                 f"{('violations=' + '; '.join(a['violated_conditions'])) if a.get('violated_conditions') else ''} "
                 f"apply={d.get('contact_email') or d.get('apply_url') or d.get('source_url')}"
                 for _, d, a in rows[:15]]
        return (f"{len(rows)} offers match. Best ones:\n" + "\n".join(lines)) if rows else "no offer matches", \
            [d.get("source_url", "") for _, d, _ in rows[:5]]

    def tool_applications(self, flt: str) -> tuple[str, list[str]]:
        words = [w for w in (flt or "").lower().split() if len(w) > 1]
        out = []
        for r in self.ctx.kb.query("SELECT a.offer_key, a.round, a.evaluation, a.draft, o.data FROM applications a "
                                   "LEFT JOIN offers o ON o.key=a.offer_key ORDER BY a.created_at DESC LIMIT 200"):
            d = json.loads(r["data"] or "{}")
            blob = f"{d.get('title', '')} {d.get('company', '')} {r['offer_key']}".lower()
            if words and not all(w in blob for w in words):
                continue
            ev = json.loads(r["evaluation"] or "{}")
            scores = [f"{e['persona']}={e['score']}" for e in ev.get("evaluations", [])]
            weak = [w for e in ev.get("evaluations", []) for w in e.get("weaknesses", [])][:4]
            out.append(f"- {d.get('title')} @ {d.get('company')} round {r['round'] + 1}: {', '.join(scores)}; "
                       f"weaknesses: {'; '.join(weak)}; unsupported claims: {ev.get('unsupported_claims', [])}; "
                       f"keyword gaps: {ev.get('keyword_gaps', [])}")
            if len(out) >= 8:
                break
        return ("\n".join(out) or "no application written yet for that"), []

    def tool_my_profile(self, query: str) -> tuple[str, list[str]]:
        hits = self.ctx.retriever.search(query or "skills projects", k=5, kinds=["profile"])
        return format_hits(hits, 1500, with_source=False) or "profile not indexed yet (run once)", ["master profile"]

    def tool_runs_overview(self, _: str) -> tuple[str, list[str]]:
        lines = []
        for r in self.ctx.kb.query("SELECT id, status, created_at FROM runs ORDER BY created_at DESC LIMIT 10"):
            n = self.ctx.kb.query("SELECT COUNT(DISTINCT offer_key) AS n FROM applications WHERE run_id=?",
                                  (r["id"],))[0]["n"]
            lines.append(f"- {r['id']} ({r['status']}, {time.strftime('%Y-%m-%d', time.localtime(r['created_at']))}):"
                         f" {n} applications")
        stats = self.ctx.kb.stats()
        return ("\n".join(lines) or "no run yet") + f"\nknowledge base: {dump(stats)}", []

    def run_tool(self, call: ToolCall) -> tuple[str, list[str]]:
        fn = getattr(self, f"tool_{call.tool}", None)
        if fn is None:
            return f"unknown tool {call.tool}", []
        try:
            return fn(call.argument)
        except Exception as e:  # a broken lookup must not kill the conversation
            return f"lookup failed: {e}", []

    # ------------------------------------------------------------------ conversation
    def history(self, conversation: str) -> list[dict]:
        rows = self.ctx.kb.query("SELECT role, content FROM chat_messages WHERE conversation=? ORDER BY id DESC "
                                 "LIMIT ?", (conversation, HISTORY_TURNS * 2))
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def _save(self, conversation: str, role: str, content: str, sources: list[str] | None = None) -> None:
        self.ctx.kb.execute("INSERT INTO chat_messages(conversation, role, content, sources, created_at) "
                            "VALUES (?,?,?,?,?)", (conversation, role, content, json.dumps(sources or []),
                                                   time.time()))

    def chat(self, message: str, conversation: str | None = None, focus: list[str] | None = None) -> dict:
        """One user turn. Returns {"answer", "sources", "suggestions", "lookups", "conversation"}."""
        conversation = conversation or uuid.uuid4().hex[:12]
        hist = self.history(conversation)
        convo = "\n".join(f"{h['role'].upper()}: {truncate(h['content'], 1200)}" for h in hist) or "none"
        focus_txt = ", ".join(focus or []) or "none"
        plan_user = "\n\n".join([tag("conversation", convo), tag("focus", focus_txt), tag("message", message)])
        plan = self.ask(prompts.ASSISTANT_PLAN, plan_user, AssistantPlan, "assistant_plan", temperature=0)
        lookups, sources = [], []
        for call in plan.tool_calls[:4]:
            result, src = self.run_tool(call)
            lookups.append({"tool": call.tool, "argument": call.argument, "result": result})
            sources += [s for s in src if s]
        look_txt = "\n\n".join(f"## {x['tool']}({x['argument']})\n{x['result']}" for x in lookups) or "none"
        ans_user = "\n\n".join([tag("conversation", convo), tag("focus", focus_txt),
                                tag("lookups", truncate(look_txt, 14000)), tag("message", message)])
        ans = self.ask(prompts.ASSISTANT_ANSWER, ans_user, AssistantAnswer, "assistant_answer")
        all_sources = list(dict.fromkeys([*ans.sources, *sources]))[:12]
        self._save(conversation, "user", message)
        self._save(conversation, "assistant", ans.answer, all_sources)
        return {"answer": ans.answer, "sources": all_sources, "suggestions": ans.suggestions[:3],
                "lookups": lookups, "conversation": conversation}

    def conversations(self) -> list[dict]:
        rows = self.ctx.kb.query("SELECT conversation, MIN(created_at) AS t, COUNT(*) AS n, "
                                 "(SELECT content FROM chat_messages c2 WHERE c2.conversation=c.conversation "
                                 "AND role='user' ORDER BY id LIMIT 1) AS first FROM chat_messages c "
                                 "GROUP BY conversation ORDER BY t DESC LIMIT 30")
        return [dict(r) for r in rows]
