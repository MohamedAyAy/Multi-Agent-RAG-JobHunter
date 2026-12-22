"""Search fallback chain, relaxed queries, Gemini grounding parsing and quota book-keeping."""
import time

import pytest

from jobhunter.config import SearchCfg
from jobhunter.quota import QuotaBook, next_reset, parse_quota_error, period_start
from jobhunter.rag.store import KnowledgeBase
from jobhunter.search.providers import (NoResults, QuotaExceeded, SearchProvider, SearchResult, SearchRouter,
                                        parse_grounding, relax_query)


class Flaky(SearchProvider):
    def __init__(self, name, behaviour):
        self.name, self.behaviour, self.queries = name, behaviour, []

    def search(self, query, n):
        self.queries.append(query)
        item = self.behaviour.pop(0) if self.behaviour else []
        if isinstance(item, Exception):
            raise item
        return [SearchResult(url=f"https://{self.name}.example/{i}", title=query) for i in range(item)]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("jobhunter.utils.sleep", lambda s: None)


def test_fallback_on_timeout_and_cache(tmp_path):
    kb = KnowledgeBase(tmp_path / "kb.db")
    a = Flaky("a", [TimeoutError("operation timed out"), TimeoutError("operation timed out")])
    b = Flaky("b", [3])
    r = SearchRouter([a, b], SearchCfg(retries=1), kb)
    assert len(r.search("stage PFE", 5)) == 3
    assert len(a.queries) == 2 and len(b.queries) == 1
    assert len(r.search("stage PFE", 5)) == 3 and len(b.queries) == 1  # cached
    assert kb.search_calls("a", since=0) == 2 and kb.search_calls("b", since=0) == 1


def test_empty_answer_is_retried_relaxed_and_quota_rests_provider(tmp_path):
    a = Flaky("a", [NoResults("No results found."), 2])
    r = SearchRouter([a], SearchCfg(), None)
    assert len(r.search('site:rekrute.com "stage PFE" "IA" Maroc', 5)) == 2
    assert a.queries[1] == "rekrute stage PFE IA Maroc"
    q = Flaky("q", [QuotaExceeded("429", retry_after=100)])
    b = Flaky("b", [1, 1])
    r2 = SearchRouter([q, b], SearchCfg(relax_empty_queries=False), None)
    assert r2.search("x", 3) and r2.search("y", 3)
    assert len(q.queries) == 1  # resting after the 429: not asked again


def test_circuit_breaker(tmp_path):
    a = Flaky("a", [ConnectionError("x")] * 10)
    b = Flaky("b", [1] * 10)
    r = SearchRouter([a, b], SearchCfg(retries=0, max_consecutive_failures=2, relax_empty_queries=False), None)
    for i in range(4):
        r.search(f"q{i}", 3)
    assert len(a.queries) == 2 and len(b.queries) == 4


def test_daily_cap(tmp_path):
    kb = KnowledgeBase(tmp_path / "kb.db")
    for _ in range(2):
        kb.log_search("gemini", True, 3, 1.0)
    g, d = Flaky("gemini", [5]), Flaky("duckduckgo", [1])
    r = SearchRouter([g, d], SearchCfg(daily_caps={"gemini": 2}), kb)
    assert r.search("q", 3)[0].url.startswith("https://duckduckgo") and not g.queries


def test_parse_grounding():
    data = {"candidates": [{"content": {"parts": [{"text": "..."}]}, "groundingMetadata": {
        "webSearchQueries": ["stage PFE data Casablanca"],
        "groundingChunks": [{"web": {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AB",
                                     "title": "rekrute.com"}}, {"web": {"uri": "https://x.ma/o", "title": "x.ma"}}],
        "groundingSupports": [{"segment": {"text": "Stage PFE Data at Atlas."}, "groundingChunkIndices": [0]},
                              {"segment": {"text": "Offer in Rabat."}, "groundingChunkIndices": [0, 1]}]}}]}
    res = parse_grounding(data, 5)
    assert [r.title for r in res] == ["rekrute.com", "x.ma"]
    assert res[0].snippet == "Stage PFE Data at Atlas. Offer in Rabat." and res[1].snippet == "Offer in Rabat."


def test_relax_query():
    assert relax_query('intitle:"stage PFE" "IA" "PyTorch" "Maroc"') == "stage PFE IA PyTorch Maroc"


def test_parse_quota_error_variants():
    assert parse_quota_error("Rate limit reached ... Please try again in 7m12.5s.")["retry_s"] == 432.5
    g = parse_quota_error('"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "quotaValue": "15"')
    assert g == {"quota_id": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "period": "minute",
                 "kind": "requests", "limit": 15}


def test_quota_book(settings, tmp_path):
    kb = KnowledgeBase(tmp_path / "kb.db")
    t = "gemini:gemini-3.5-flash"
    settings.llm.limits = {t: {"rpd": 3}}
    book = QuotaBook(settings, kb)
    assert not book.blocked(t)[0]
    for _ in range(3):
        kb.log_usage("r", "orchestrator", t, 100, 50, 1.0, False)
    kb.log_usage("r", "orchestrator", t, 0, 0, 0, True)  # cache hits do not count
    blocked, wait, why = book.blocked(t)
    assert blocked and why == "daily quota used up" and 0 < wait <= 86400 + 3600
    v = book.model_view(t)
    assert v["rpd_used"] == 3 and v["rpd_limit"] == 3 and v["tokens_today"] == 450
    # a learned per-day limit for another model exhausts it until the Pacific-time reset
    other = "gemini:gemini-2.5-flash"
    book.learn(other, {"period": "day", "kind": "requests", "limit": 20, "quota_id": "PerDay"})
    assert book.blocked(other)[0] and book.limit(other).rpd == 20
    assert book.exhausted_until(other) == pytest.approx(next_reset("day", "America/Los_Angeles"), abs=2)


def test_period_helpers():
    now = time.time()
    assert period_start("day", "UTC", now) <= now < next_reset("day", "UTC", now)
    assert period_start("month", "UTC", now) <= period_start("day", "UTC", now)
