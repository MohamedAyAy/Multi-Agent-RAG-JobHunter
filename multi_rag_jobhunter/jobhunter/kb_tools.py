"""Knowledge-base utilities: question answering, sharing between trusted friends (Problem 4).

Export only contains *public web knowledge* (companies, facts, offers, web pages, graph).
It never contains your profile, your CVs, your letters, your runs or the LLM cache.
"""
from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

from . import prompts
from .llm.client import LLMRouter
from .models import KBAnswer
from .rag.retriever import Retriever, format_hits
from .rag.store import KnowledgeBase
from .utils import tag

EXPORT_TABLES = {
    "companies": "SELECT key, name, dossier, status, updated_at FROM companies",
    "facts": "SELECT company_key, category, statement, sentiment, confidence, source_url, created_at FROM facts",
    "offers": "SELECT key, company_key, data, first_seen, last_seen FROM offers",
    "relations": "SELECT src, rel, dst, source_url FROM relations",
    "documents": "SELECT url, title, kind, company_key, content FROM documents WHERE kind IN ('web','snippet')",
}


def export_kb(kb: KnowledgeBase, path: str | Path) -> dict[str, int]:
    counts = {}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, sql in EXPORT_TABLES.items():
            rows = [dict(r) for r in kb.query(sql)]
            counts[name] = len(rows)
            z.writestr(f"{name}.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        z.writestr("meta.json", json.dumps({"exported_at": time.time(), "format": 1}))
    return counts


def import_kb(kb: KnowledgeBase, retriever: Retriever, path: str | Path) -> dict[str, int]:
    """Merge a friend's export. Existing data wins for dossiers updated more recently."""
    counts = {k: 0 for k in EXPORT_TABLES}
    with zipfile.ZipFile(path) as z:
        def rows(name):
            raw = z.read(f"{name}.jsonl").decode("utf-8")
            return [json.loads(line) for line in raw.splitlines() if line.strip()]

        for r in rows("companies"):
            cur = kb.get_company(r["key"])
            if cur is None or (cur["updated_at"] or 0) < (r["updated_at"] or 0):
                kb.save_company(r["key"], r["name"], json.loads(r["dossier"] or "{}"), r["status"])
                counts["companies"] += 1
        for r in rows("facts"):
            counts["facts"] += kb.add_fact(r["company_key"], r["category"], r["statement"], r["sentiment"],
                                           r["confidence"], r["source_url"])
        for r in rows("offers"):
            counts["offers"] += kb.upsert_offer(r["key"], r["company_key"], json.loads(r["data"]))
        for r in rows("relations"):
            kb.relate(r["src"], r["rel"], r["dst"], r["source_url"])
            counts["relations"] += 1
        for r in rows("documents"):
            if kb.get_document(r["url"]) is None:
                retriever.index_document(r["url"], r["title"], r["content"], r["kind"], r["company_key"])
                counts["documents"] += 1
    return counts


def ask_kb(kb: KnowledgeBase, retriever: Retriever, llm: LLMRouter, question: str, k: int = 8) -> KBAnswer:
    """Classic RAG question answering over everything collected so far (+ graph neighbours)."""
    hits = retriever.search(question, k=k, kinds=["web", "snippet"])
    graph_lines = []
    for row in kb.query("SELECT key, name FROM companies"):
        if row["name"] and row["name"].lower() in question.lower():
            graph_lines += [f"{n['src']} -[{n['rel']}]-> {n['dst']}" for n in kb.neighbours(row["name"])]
            dossier = row["key"]
            graph_lines.append(f"dossier({dossier}): " + (kb.get_company(dossier)["dossier"] or "")[:2500])
    user = "\n\n".join([tag("question", question), tag("excerpts", format_hits(hits, 3500)),
                        tag("graph", "\n".join(graph_lines) or "none")])
    return llm.structured("orchestrator", prompts.ASSISTANT_QA, user, KBAnswer, task="answer_question")
