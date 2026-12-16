"""Web search back-ends (Problem 1 of the specification).

We deliberately use *legal* access paths instead of scraping Google with an
"undetected" browser and solving CAPTCHAs:
  * scraping search engines violates their Terms of Service and breaks constantly;
  * CAPTCHA solving is an arms race you lose (and in some countries a legal risk).
Search APIs give clean JSON, are stable, and have free monthly quotas.

| provider    | key needed | notes                                                         |
|-------------|------------|---------------------------------------------------------------|
| duckduckgo  | no         | via the ``ddgs`` library; free but unofficial, may throttle    |
| tavily      | yes        | designed for LLM agents, free monthly credits                 |
| brave       | yes        | independent index, monthly free credit                        |
| serper      | yes        | Google results through an API, free sign-up credits           |
| searxng     | no         | self-hosted meta search engine (docker), unlimited            |
| mock        | no         | offline fixtures for the demo/tests                           |
"""
from __future__ import annotations

import os
import time

import httpx
from pydantic import BaseModel

from ..config import SearchCfg
from ..rag.store import KnowledgeBase, sha


class SearchResult(BaseModel):
    title: str = ""
    url: str
    snippet: str = ""
    provider: str = ""


class SearchProvider:
    name = "base"

    def search(self, query: str, n: int) -> list[SearchResult]:  # pragma: no cover
        raise NotImplementedError


def _key(env: str) -> str:
    raw = os.environ.get(env, "")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if not keys:
        raise RuntimeError(f"Search provider needs an API key in ${env} (see .env.example)")
    return keys[int(time.time()) % len(keys)]  # cheap rotation between several keys


class DuckDuckGoSearch(SearchProvider):
    name = "duckduckgo"

    def __init__(self, region: str = "wt-wt"):
        self.region = region

    def search(self, query: str, n: int) -> list[SearchResult]:
        from ddgs import DDGS

        rows = DDGS().text(query, region=self.region, max_results=n) or []
        return [SearchResult(title=r.get("title", ""), url=r.get("href") or r.get("url", ""),
                             snippet=r.get("body", ""), provider=self.name) for r in rows if r.get("href") or r.get("url")]


class TavilySearch(SearchProvider):
    name = "tavily"

    def search(self, query: str, n: int) -> list[SearchResult]:
        r = httpx.post("https://api.tavily.com/search", timeout=30,
                       headers={"Authorization": f"Bearer {_key('TAVILY_API_KEYS')}"},
                       json={"query": query, "max_results": n, "search_depth": "basic"})
        r.raise_for_status()
        return [SearchResult(title=x.get("title", ""), url=x["url"], snippet=x.get("content", ""),
                             provider=self.name) for x in r.json().get("results", [])]


class BraveSearch(SearchProvider):
    name = "brave"

    def search(self, query: str, n: int) -> list[SearchResult]:
        r = httpx.get("https://api.search.brave.com/res/v1/web/search", timeout=30,
                      params={"q": query, "count": min(n, 20)},
                      headers={"X-Subscription-Token": _key("BRAVE_API_KEYS"), "Accept": "application/json"})
        r.raise_for_status()
        return [SearchResult(title=x.get("title", ""), url=x["url"], snippet=x.get("description", ""),
                             provider=self.name) for x in r.json().get("web", {}).get("results", [])]


class SerperSearch(SearchProvider):
    name = "serper"

    def search(self, query: str, n: int) -> list[SearchResult]:
        r = httpx.post("https://google.serper.dev/search", timeout=30,
                       headers={"X-API-KEY": _key("SERPER_API_KEYS")}, json={"q": query, "num": n})
        r.raise_for_status()
        return [SearchResult(title=x.get("title", ""), url=x["link"], snippet=x.get("snippet", ""),
                             provider=self.name) for x in r.json().get("organic", [])]


class SearxngSearch(SearchProvider):
    name = "searxng"

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def search(self, query: str, n: int) -> list[SearchResult]:
        r = httpx.get(f"{self.base_url}/search", params={"q": query, "format": "json"}, timeout=30)
        r.raise_for_status()
        return [SearchResult(title=x.get("title", ""), url=x["url"], snippet=x.get("content", ""),
                             provider=self.name) for x in r.json().get("results", [])[:n]]


class CachedSearch:
    """Wraps a provider with a SQLite cache and polite error handling."""

    def __init__(self, provider: SearchProvider, kb: KnowledgeBase | None, cache_days: int = 7):
        self.provider, self.kb, self.max_age = provider, kb, cache_days * 86400

    @property
    def name(self) -> str:
        return self.provider.name

    def search(self, query: str, n: int) -> list[SearchResult]:
        key = sha(f"{self.provider.name}|{n}|{query.strip().lower()}")
        if self.kb is not None:
            hit = self.kb.cache_get("search_cache", key, self.max_age)
            if hit is not None:
                return [SearchResult(**h) for h in hit]
        last: Exception | None = None
        for attempt in range(3):
            try:
                res = self.provider.search(query, n)
                break
            except Exception as e:  # network hiccup, throttling...
                last = e
                time.sleep(2 * (attempt + 1))
        else:
            from ..utils import console

            console.log(f"[red]search failed for {query!r}: {last}[/]")
            return []
        if self.kb is not None:
            self.kb.cache_put("search_cache", key, [r.model_dump() for r in res])
        return res


def make_search(cfg: SearchCfg, kb: KnowledgeBase | None = None) -> CachedSearch:
    p = cfg.provider.lower()
    if p == "duckduckgo":
        prov: SearchProvider = DuckDuckGoSearch(cfg.region)
    elif p == "tavily":
        prov = TavilySearch()
    elif p == "brave":
        prov = BraveSearch()
    elif p == "serper":
        prov = SerperSearch()
    elif p == "searxng":
        prov = SearxngSearch(cfg.searxng_url)
    elif p == "mock":
        from .mock import MockSearch

        prov = MockSearch()
    else:
        raise ValueError(f"unknown search provider {cfg.provider}")
    return CachedSearch(prov, kb, cfg.cache_days)
