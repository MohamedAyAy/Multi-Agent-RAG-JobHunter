"""Indexing and hybrid retrieval.

Pipeline for a query:
    1. sparse search : SQLite FTS5 (BM25)  -> good at exact words (company names, "Spring Boot")
    2. dense search  : cosine similarity    -> good at meaning ("stage" ~ "internship")
    3. Reciprocal Rank Fusion (RRF) merges both rankings without having to calibrate scores
    4. MMR (Maximal Marginal Relevance) removes near-duplicate chunks so the limited
       context budget is spent on *different* information.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..config import RAGCfg
from .embeddings import Embedder
from .store import KnowledgeBase


def approx_tokens(text: str) -> int:
    """~4 characters per token for English/French. Good enough for budgeting."""
    return max(1, len(text) // 4)


def chunk_text(text: str, words: int = 220, overlap: int = 40) -> list[str]:
    """Split on paragraphs first, then pack paragraphs into ~``words``-word windows."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    for p in paras:
        pw = p.split()
        if len(pw) > words:  # very long paragraph: sliding window
            if cur:
                chunks.append(" ".join(cur))
                cur = []
            step = max(1, words - overlap)
            for i in range(0, len(pw), step):
                chunks.append(" ".join(pw[i:i + words]))
                if i + words >= len(pw):
                    break
            continue
        if len(cur) + len(pw) > words and cur:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
        cur += pw
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_markdown_sections(text: str, words: int = 220) -> list[str]:
    """For the user's profile: keep each markdown section (a project, an experience...) together,
    prefixed by its heading path, so a retrieved chunk is self-explanatory."""
    sections: list[tuple[str, list[str]]] = []
    heads: list[str] = []
    buf: list[str] = []

    def flush():
        if any(line.strip() for line in buf):
            sections.append((" > ".join(heads), buf.copy()))
        buf.clear()

    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            level = len(m.group(1))
            heads[:] = heads[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()
    out = []
    for head, lines in sections:
        body = "\n".join(lines).strip()
        for c in chunk_text(body, words=words, overlap=30):
            out.append(f"[{head}]\n{c}" if head else c)
    return out


@dataclass
class Hit:
    chunk_id: int
    text: str
    url: str
    title: str
    kind: str
    company_key: str | None
    score: float


class Retriever:
    def __init__(self, kb: KnowledgeBase, embedder: Embedder, cfg: RAGCfg):
        self.kb, self.embedder, self.cfg = kb, embedder, cfg

    # ------------------------------------------------------------------ indexing
    def index_document(self, url: str, title: str, text: str, kind: str = "web",
                       company_key: str | None = None, markdown: bool = False) -> int:
        doc_id, changed = self.kb.upsert_document(url, title, kind, text, company_key)
        if not changed:
            return doc_id
        pieces = (chunk_markdown_sections(text, self.cfg.chunk_words) if markdown
                  else chunk_text(text, self.cfg.chunk_words, self.cfg.chunk_overlap))
        pieces = [p for p in pieces if len(p.split()) >= 5]
        if pieces:
            self.kb.add_chunks(doc_id, kind, company_key, pieces, self.embedder.embed(pieces))
        return doc_id

    def reindex_all(self) -> int:
        """Re-embed every chunk (needed after changing the embedding model)."""
        rows = self.kb.query("SELECT id, text FROM chunks")
        for i in range(0, len(rows), 64):
            batch = rows[i:i + 64]
            embs = self.embedder.embed([r["text"] for r in batch])
            for r, e in zip(batch, embs):
                self.kb.execute("UPDATE chunks SET embedding=? WHERE id=?",
                                (np.asarray(e, dtype=np.float32).tobytes(), r["id"]))
        return len(rows)

    # ------------------------------------------------------------------ search
    def _filter_sql(self, kinds: list[str] | None, company_key: str | None) -> tuple[str, list]:
        where, params = [], []
        if kinds:
            where.append("c.kind IN (%s)" % ",".join("?" * len(kinds)))
            params += kinds
        if company_key:
            where.append("c.company_key = ?")
            params.append(company_key)
        return (" AND ".join(where) or "1=1"), params

    def _sparse(self, query: str, kinds, company_key, n: int) -> list[int]:
        terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms[:30])
        cond, params = self._filter_sql(kinds, company_key)
        rows = self.kb.query(
            f"SELECT c.id FROM chunks_fts f JOIN chunks c ON c.id=f.rowid "
            f"WHERE chunks_fts MATCH ? AND {cond} ORDER BY bm25(chunks_fts) LIMIT ?",
            [match, *params, n])
        return [r["id"] for r in rows]

    def _dense(self, qvec: np.ndarray, kinds, company_key, n: int) -> tuple[list[int], dict[int, np.ndarray]]:
        cond, params = self._filter_sql(kinds, company_key)
        rows = self.kb.query(f"SELECT c.id, c.embedding FROM chunks c WHERE {cond}", params)
        ids, vecs = [], []
        for r in rows:
            v = np.frombuffer(r["embedding"], dtype=np.float32)
            if v.shape[0] == qvec.shape[0]:  # skip chunks embedded by another model
                ids.append(r["id"])
                vecs.append(v)
        if not ids:
            return [], {}
        m = np.vstack(vecs)
        sims = m @ qvec
        order = np.argsort(-sims)[:n]
        return [ids[i] for i in order], {ids[i]: m[i] for i in order}

    def search(self, query: str, k: int | None = None, kinds: list[str] | None = None,
               company_key: str | None = None, mmr_lambda: float = 0.7) -> list[Hit]:
        k = k or self.cfg.top_k
        pool = max(30, k * 5)
        qvec = self.embedder.embed_query(query)
        sparse = self._sparse(query, kinds, company_key, pool)
        dense, vecs = self._dense(qvec, kinds, company_key, pool)

        # Reciprocal Rank Fusion: score = sum 1/(60 + rank)
        rrf: dict[int, float] = {}
        for ranking in (sparse, dense):
            for rank, cid in enumerate(ranking):
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (60 + rank)
        candidates = sorted(rrf, key=rrf.get, reverse=True)[:pool]
        if not candidates:
            return []

        # MMR: pick relevant AND diverse chunks
        missing = [c for c in candidates if c not in vecs]
        if missing:
            for r in self.kb.query("SELECT id, embedding FROM chunks WHERE id IN (%s)" %
                                   ",".join("?" * len(missing)), missing):
                v = np.frombuffer(r["embedding"], dtype=np.float32)
                if v.shape[0] == qvec.shape[0]:
                    vecs[r["id"]] = v
        max_rrf = max(rrf.values())
        selected: list[int] = []
        while candidates and len(selected) < k:
            best, best_val = None, -1e9
            for c in candidates:
                rel = rrf[c] / max_rrf
                red = max((float(vecs[c] @ vecs[s]) for s in selected if c in vecs and s in vecs),
                          default=0.0)
                val = mmr_lambda * rel - (1 - mmr_lambda) * red
                if val > best_val:
                    best, best_val = c, val
            selected.append(best)
            candidates.remove(best)

        rows = {r["id"]: r for r in self.kb.query(
            "SELECT c.id, c.text, c.kind, c.company_key, d.url, d.title FROM chunks c "
            "JOIN documents d ON d.id=c.doc_id WHERE c.id IN (%s)" % ",".join("?" * len(selected)), selected)}
        return [Hit(cid, rows[cid]["text"], rows[cid]["url"], rows[cid]["title"] or "", rows[cid]["kind"],
                    rows[cid]["company_key"], rrf[cid]) for cid in selected if cid in rows]


def format_hits(hits: list[Hit], budget_tokens: int, with_source: bool = True) -> str:
    """Render retrieved chunks into a prompt block, stopping at the token budget."""
    out, used = [], 0
    for i, h in enumerate(hits, 1):
        block = f"[{i}] ({h.url})\n{h.text}" if with_source else f"[{i}] {h.text}"
        t = approx_tokens(block)
        if used + t > budget_tokens:
            break
        out.append(block)
        used += t
    return "\n\n".join(out)
