"""The knowledge base: ONE SQLite file that holds everything the system remembers.

Why SQLite?  It ships with Python, needs no server, survives crashes (transactions),
supports full-text search (FTS5 = BM25 keyword search) and is trivial to copy/share.
For a few hundred thousand chunks a brute-force numpy cosine search is fast enough,
so we do not need a separate vector database.

Tables (the "unseen" memory of the project specification):
  documents / chunks / chunks_fts  -> raw text + embeddings (vector RAG)
  companies / facts                -> compressed, structured knowledge (dossiers)
  offers                           -> every job offer ever seen
  relations                        -> a tiny knowledge graph (GraphRAG-lite)
  query_log                        -> history of past searches and how useful they were
  runs / checkpoints               -> progress, to resume after a crash
  llm_cache / search_cache         -> never pay twice for the same API call
  applications                     -> generated CVs, letters, evaluations
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    url TEXT UNIQUE,
    title TEXT,
    kind TEXT,                 -- web | snippet | profile
    company_key TEXT,
    content TEXT,
    content_hash TEXT,
    fetched_at REAL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    ord INTEGER,
    kind TEXT,
    company_key TEXT,
    text TEXT,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_kind ON chunks(kind, company_key);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', old.id, old.text);
END;

CREATE TABLE IF NOT EXISTS companies (
    key TEXT PRIMARY KEY,
    name TEXT,
    dossier TEXT,              -- JSON CompanyDossier
    strategy_notes TEXT,       -- JSON list: lessons learned when targeting this company
    status TEXT,               -- ok | excluded
    updated_at REAL
);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY,
    company_key TEXT,
    category TEXT,
    statement TEXT,
    sentiment REAL,
    confidence REAL,
    source_url TEXT,
    hash TEXT UNIQUE,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS offers (
    key TEXT PRIMARY KEY,
    company_key TEXT,
    data TEXT,                 -- JSON JobOffer
    assessment TEXT,           -- JSON OfferAssessment (latest)
    first_seen REAL,
    last_seen REAL
);
CREATE TABLE IF NOT EXISTS relations (
    src TEXT, rel TEXT, dst TEXT, source_url TEXT,
    PRIMARY KEY (src, rel, dst)
);
CREATE TABLE IF NOT EXISTS query_log (
    id INTEGER PRIMARY KEY,
    run_id TEXT, phase TEXT, query TEXT, n_results INTEGER, n_useful INTEGER, created_at REAL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, created_at REAL, status TEXT, config TEXT, profile_path TEXT, conditions_path TEXT
);
CREATE TABLE IF NOT EXISTS checkpoints (
    run_id TEXT, step TEXT, status TEXT, payload TEXT, updated_at REAL,
    PRIMARY KEY (run_id, step)
);
CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, response TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS search_cache (key TEXT PRIMARY KEY, response TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS applications (
    run_id TEXT, offer_key TEXT, round INTEGER, draft TEXT, evaluation TEXT, verdict TEXT, created_at REAL,
    PRIMARY KEY (run_id, offer_key, round)
);
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY, run_id TEXT, role TEXT, target TEXT, prompt_tokens INTEGER,
    completion_tokens INTEGER, seconds REAL, cached INTEGER, created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_usage_target ON usage(target, created_at);
CREATE TABLE IF NOT EXISTS search_usage (
    id INTEGER PRIMARY KEY, provider TEXT, ok INTEGER, n_results INTEGER, seconds REAL, error TEXT, created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_search_usage ON search_usage(provider, created_at);
CREATE TABLE IF NOT EXISTS quota_learned (
    target TEXT, period TEXT, kind TEXT, quota_limit INTEGER, exhausted_until REAL, source TEXT, updated_at REAL,
    PRIMARY KEY (target, period, kind)
);
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY, conversation TEXT, role TEXT, content TEXT, sources TEXT, created_at REAL
);
"""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()


class KnowledgeBase:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ------------------------------------------------------------------ helpers
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, tuple(params))
            self.conn.commit()
            return cur

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, tuple(params)).fetchall()

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------ caches
    def cache_get(self, table: str, key: str, max_age_s: float | None = None) -> Any | None:
        rows = self.query(f"SELECT response, created_at FROM {table} WHERE key=?", (key,))
        if not rows:
            return None
        if max_age_s is not None and time.time() - rows[0]["created_at"] > max_age_s:
            return None
        return json.loads(rows[0]["response"])

    def cache_put(self, table: str, key: str, value: Any) -> None:
        self.execute(f"INSERT OR REPLACE INTO {table}(key, response, created_at) VALUES (?,?,?)",
                     (key, json.dumps(value, ensure_ascii=False), time.time()))

    # ------------------------------------------------------------------ documents & chunks
    def get_document(self, url: str) -> sqlite3.Row | None:
        rows = self.query("SELECT * FROM documents WHERE url=?", (url,))
        return rows[0] if rows else None

    def upsert_document(self, url: str, title: str, kind: str, content: str,
                        company_key: str | None = None) -> tuple[int, bool]:
        """Insert or update a document. Returns (doc_id, changed)."""
        h = sha(content)
        existing = self.get_document(url)
        if existing and existing["content_hash"] == h:
            if company_key and not existing["company_key"]:
                self.execute("UPDATE documents SET company_key=? WHERE id=?", (company_key, existing["id"]))
            return existing["id"], False
        if existing:
            self.execute("DELETE FROM chunks WHERE doc_id=?", (existing["id"],))
            self.execute("UPDATE documents SET title=?, kind=?, content=?, content_hash=?, fetched_at=?, "
                         "company_key=COALESCE(?, company_key) WHERE id=?",
                         (title, kind, content, h, time.time(), company_key, existing["id"]))
            return existing["id"], True
        cur = self.execute("INSERT INTO documents(url,title,kind,company_key,content,content_hash,fetched_at) "
                           "VALUES (?,?,?,?,?,?,?)", (url, title, kind, company_key, content, h, time.time()))
        return int(cur.lastrowid), True

    def add_chunks(self, doc_id: int, kind: str, company_key: str | None,
                   texts: list[str], embeddings: np.ndarray) -> None:
        with self._lock:
            for i, (t, e) in enumerate(zip(texts, embeddings)):
                self.conn.execute(
                    "INSERT INTO chunks(doc_id, ord, kind, company_key, text, embedding) VALUES (?,?,?,?,?,?)",
                    (doc_id, i, kind, company_key, t, np.asarray(e, dtype=np.float32).tobytes()))
            self.conn.commit()

    def delete_kind(self, kind: str) -> None:
        self.execute("DELETE FROM chunks WHERE kind=?", (kind,))
        self.execute("DELETE FROM documents WHERE kind=?", (kind,))

    # ------------------------------------------------------------------ companies & facts
    def get_company(self, key: str) -> sqlite3.Row | None:
        rows = self.query("SELECT * FROM companies WHERE key=?", (key,))
        return rows[0] if rows else None

    def save_company(self, key: str, name: str, dossier: dict | None = None,
                     status: str | None = None) -> None:
        cur = self.get_company(key)
        if cur is None:
            self.execute("INSERT INTO companies(key,name,dossier,strategy_notes,status,updated_at) "
                         "VALUES (?,?,?,?,?,?)",
                         (key, name, json.dumps(dossier or {}, ensure_ascii=False), "[]", status or "ok",
                          time.time()))
        else:
            self.execute("UPDATE companies SET name=?, dossier=COALESCE(?, dossier), "
                         "status=COALESCE(?, status), updated_at=? WHERE key=?",
                         (name, json.dumps(dossier, ensure_ascii=False) if dossier is not None else None,
                          status, time.time(), key))

    def add_strategy_note(self, key: str, note: str) -> None:
        row = self.get_company(key)
        if not row:
            return
        notes = json.loads(row["strategy_notes"] or "[]")
        notes.append({"t": time.strftime("%Y-%m-%d"), "note": note})
        self.execute("UPDATE companies SET strategy_notes=? WHERE key=?",
                     (json.dumps(notes[-15:], ensure_ascii=False), key))

    def strategy_notes(self, key: str) -> list[dict]:
        row = self.get_company(key)
        return json.loads(row["strategy_notes"] or "[]") if row else []

    def add_fact(self, company_key: str, category: str, statement: str, sentiment: float,
                 confidence: float, source_url: str) -> bool:
        h = sha(company_key + "|" + statement.strip().lower())
        try:
            self.execute("INSERT INTO facts(company_key,category,statement,sentiment,confidence,source_url,"
                         "hash,created_at) VALUES (?,?,?,?,?,?,?,?)",
                         (company_key, category, statement, sentiment, confidence, source_url, h, time.time()))
            return True
        except sqlite3.IntegrityError:
            return False

    def facts(self, company_key: str) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM facts WHERE company_key=? ORDER BY category, confidence DESC",
                          (company_key,))

    # ------------------------------------------------------------------ offers
    def upsert_offer(self, key: str, company_key: str, data: dict) -> bool:
        """Returns True if the offer is new."""
        now = time.time()
        rows = self.query("SELECT key FROM offers WHERE key=?", (key,))
        if rows:
            self.execute("UPDATE offers SET data=?, last_seen=? WHERE key=?",
                         (json.dumps(data, ensure_ascii=False), now, key))
            return False
        self.execute("INSERT INTO offers(key,company_key,data,first_seen,last_seen) VALUES (?,?,?,?,?)",
                     (key, company_key, json.dumps(data, ensure_ascii=False), now, now))
        return True

    def set_offer_assessment(self, key: str, assessment: dict) -> None:
        self.execute("UPDATE offers SET assessment=? WHERE key=?", (json.dumps(assessment), key))

    def offers(self, since: float | None = None) -> list[sqlite3.Row]:
        if since is None:
            return self.query("SELECT * FROM offers ORDER BY last_seen DESC")
        return self.query("SELECT * FROM offers WHERE last_seen>=? ORDER BY last_seen DESC", (since,))

    # ------------------------------------------------------------------ graph
    def relate(self, src: str, rel: str, dst: str, source_url: str = "") -> None:
        if src and dst:
            self.execute("INSERT OR IGNORE INTO relations(src,rel,dst,source_url) VALUES (?,?,?,?)",
                         (src.lower(), rel, dst.lower(), source_url))

    def neighbours(self, node: str, limit: int = 40) -> list[sqlite3.Row]:
        node = node.lower()
        return self.query("SELECT src, rel, dst FROM relations WHERE src=? OR dst=? LIMIT ?",
                          (node, node, limit))

    # ------------------------------------------------------------------ history
    def log_query(self, run_id: str, phase: str, query: str, n_results: int, n_useful: int) -> None:
        self.execute("INSERT INTO query_log(run_id,phase,query,n_results,n_useful,created_at) "
                     "VALUES (?,?,?,?,?,?)", (run_id, phase, query, n_results, n_useful, time.time()))

    def past_queries(self, phase_prefix: str, limit: int = 30) -> list[sqlite3.Row]:
        return self.query("SELECT query, n_results, n_useful FROM query_log WHERE phase LIKE ? "
                          "ORDER BY id DESC LIMIT ?", (phase_prefix + "%", limit))

    def log_search(self, provider: str, ok: bool, n: int, secs: float, error: str = "") -> None:
        self.execute("INSERT INTO search_usage(provider, ok, n_results, seconds, error, created_at) "
                     "VALUES (?,?,?,?,?,?)", (provider, int(ok), n, secs, error, time.time()))

    def search_calls(self, provider: str, period: str = "day", since: float | None = None) -> int:
        if since is None:
            from ..quota import period_start

            since = period_start(period, "UTC")
        return self.query("SELECT COUNT(*) AS n FROM search_usage WHERE provider=? AND created_at>=?",
                          (provider, since))[0]["n"]

    def log_usage(self, run_id: str, role: str, target: str, pt: int, ct: int, secs: float,
                  cached: bool) -> None:
        self.execute("INSERT INTO usage(run_id,role,target,prompt_tokens,completion_tokens,seconds,cached,"
                     "created_at) VALUES (?,?,?,?,?,?,?,?)",
                     (run_id, role, target, pt, ct, secs, int(cached), time.time()))

    def stats(self) -> dict[str, int]:
        out = {}
        for t in ("documents", "chunks", "companies", "facts", "offers", "relations", "query_log", "runs",
                  "llm_cache"):
            out[t] = self.query(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"]
        return out
