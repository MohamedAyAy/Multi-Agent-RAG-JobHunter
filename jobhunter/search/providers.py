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
| gemini      | Gemini key | Google Search through Gemini "grounding" (free daily quota)   |
| mock        | no         | offline fixtures for the demo/tests                           |
"""
from __future__ import annotations

import os
import re
import time

import httpx
from pydantic import BaseModel

from ..config import SearchCfg
from ..rag.store import KnowledgeBase, sha
from ..quota import SEARCH_RESET_TZ, parse_quota_error, period_start
from ..utils import check_cancel, console, emit


class SearchResult(BaseModel):
    title: str = ""
    url: str
    snippet: str = ""
    provider: str = ""


class NoResults(Exception):
    """The engine answered but found nothing (not a failure of the provider)."""


class QuotaExceeded(Exception):
    """HTTP 429 / daily cap reached: the provider should rest."""

    def __init__(self, msg: str, retry_after: float = 3600.0):
        super().__init__(msg)
        self.retry_after = retry_after


class SearchProvider:
    name = "base"
    timeout = 15.0

    def search(self, query: str, n: int) -> list[SearchResult]:  # pragma: no cover
        raise NotImplementedError


def _key(env: str) -> str:
    raw = os.environ.get(env, "")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if not keys:
        raise RuntimeError(f"Search provider needs an API key in ${env} (see .env.example)")
    return keys[int(time.time()) % len(keys)]  # cheap rotation between several keys


def _check(r: httpx.Response, provider: str) -> None:
    """Raise the right exception for an HTTP answer and report quota headers."""
    limits = {k.lower(): v for k, v in r.headers.items() if "ratelimit" in k.lower() or "quota" in k.lower()}
    if limits:
        emit("search_ratelimit", provider=provider, limits=limits)
    if r.status_code == 429:
        ra = r.headers.get("retry-after")
        raise QuotaExceeded(f"{provider}: HTTP 429 {r.text[:200]}", float(ra) if ra and ra.isdigit() else 3600)
    r.raise_for_status()


class DuckDuckGoSearch(SearchProvider):
    name = "duckduckgo"

    def __init__(self, region: str = "wt-wt", backend: str = "auto", timeout: float = 15):
        self.region, self.backend, self.timeout = region, backend or "auto", timeout

    def search(self, query: str, n: int) -> list[SearchResult]:
        from ddgs import DDGS

        try:
            rows = DDGS(timeout=int(self.timeout)).text(query, region=self.region, max_results=n,
                                                        backend=self.backend) or []
        except Exception as e:  # ddgs raises DDGSException("No results found.") on an empty answer
            if "no results" in str(e).lower():
                raise NoResults(str(e)) from e
            raise
        return [SearchResult(title=r.get("title", ""), url=r.get("href") or r.get("url", ""),
                             snippet=r.get("body", ""), provider=self.name) for r in rows if r.get("href") or r.get("url")]


class TavilySearch(SearchProvider):
    name = "tavily"

    def search(self, query: str, n: int) -> list[SearchResult]:
        r = httpx.post("https://api.tavily.com/search", timeout=self.timeout,
                       headers={"Authorization": f"Bearer {_key('TAVILY_API_KEYS')}"},
                       json={"query": query, "max_results": n, "search_depth": "basic"})
        _check(r, self.name)
        return [SearchResult(title=x.get("title", ""), url=x["url"], snippet=x.get("content", ""),
                             provider=self.name) for x in r.json().get("results", [])]


class BraveSearch(SearchProvider):
    name = "brave"

    def search(self, query: str, n: int) -> list[SearchResult]:
        r = httpx.get("https://api.search.brave.com/res/v1/web/search", timeout=self.timeout,
                      params={"q": query, "count": min(n, 20)},
                      headers={"X-Subscription-Token": _key("BRAVE_API_KEYS"), "Accept": "application/json"})
        _check(r, self.name)
        return [SearchResult(title=x.get("title", ""), url=x["url"], snippet=x.get("description", ""),
                             provider=self.name) for x in r.json().get("web", {}).get("results", [])]


class SerperSearch(SearchProvider):
    name = "serper"

    def search(self, query: str, n: int) -> list[SearchResult]:
        r = httpx.post("https://google.serper.dev/search", timeout=self.timeout,
                       headers={"X-API-KEY": _key("SERPER_API_KEYS")}, json={"q": query, "num": n})
        _check(r, self.name)
        return [SearchResult(title=x.get("title", ""), url=x["link"], snippet=x.get("snippet", ""),
                             provider=self.name) for x in r.json().get("organic", [])]


class SearxngSearch(SearchProvider):
    name = "searxng"

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def search(self, query: str, n: int) -> list[SearchResult]:
        r = httpx.get(f"{self.base_url}/search", params={"q": query, "format": "json"}, timeout=self.timeout)
        _check(r, self.name)
        return [SearchResult(title=x.get("title", ""), url=x["url"], snippet=x.get("content", ""),
                             provider=self.name) for x in r.json().get("results", [])[:n]]


GEMINI_SEARCH_PROMPT = (
    "Search the web for: {query}\n"
    "List up to {n} of the most relevant pages (job offers, company pages, reviews). For each page give its title "
    "and one or two sentences on what it contains. Only use what the search returns."
)


def parse_grounding(data: dict, n: int) -> list[SearchResult]:
    """Turn a Gemini ``generateContent`` answer with Google-Search grounding into search results."""
    cands = data.get("candidates") or []
    if not cands:
        return []
    gm = cands[0].get("groundingMetadata") or {}
    chunks = gm.get("groundingChunks") or []
    snippets: dict[int, list[str]] = {}
    for sup in gm.get("groundingSupports") or []:
        text = (sup.get("segment") or {}).get("text", "")
        for i in sup.get("groundingChunkIndices") or []:
            snippets.setdefault(i, []).append(text)
    out = []
    for i, ch in enumerate(chunks):
        web = ch.get("web") or {}
        if web.get("uri"):
            out.append(SearchResult(title=web.get("title", ""), url=web["uri"],
                                    snippet=" ".join(snippets.get(i, []))[:600], provider="gemini"))
    return out[:n]


class GeminiGroundedSearch(SearchProvider):
    """Google Search through the Gemini API ("grounding"). Needs only GEMINI_API_KEYS.

    The model runs the Google searches itself and returns the pages it used in ``groundingMetadata``.
    Free tier (Dec 2026): about 500 grounded requests/day for Gemini 2.5 Flash / Flash-Lite, reset at
    midnight Pacific time; check AI Studio for your own numbers."""

    name = "gemini"
    base_url = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, model: str = "gemini-2.5-flash-lite", timeout: float = 30):
        self.model, self.timeout = model, max(timeout, 30)

    def search(self, query: str, n: int) -> list[SearchResult]:
        body = {"contents": [{"role": "user", "parts": [{"text": GEMINI_SEARCH_PROMPT.format(query=query, n=n)}]}],
                "tools": [{"google_search": {}}], "generationConfig": {"temperature": 0}}
        r = httpx.post(f"{self.base_url}/models/{self.model}:generateContent", timeout=self.timeout, json=body,
                       headers={"x-goog-api-key": _key("GEMINI_API_KEYS")})
        if r.status_code == 429:
            q = parse_quota_error(r.text)
            emit("search_quota", provider=self.name, **q)
            raise QuotaExceeded(f"gemini search quota: {q or r.text[:200]}", q.get("retry_s", 3600))
        r.raise_for_status()
        res = parse_grounding(r.json(), n)
        if not res:
            raise NoResults("Gemini answered without web sources")
        return [x.model_copy(update={"url": self._resolve(x.url)}) for x in res]

    def _resolve(self, url: str) -> str:
        """Grounding links are redirects (vertexaisearch.cloud.google.com/grounding-api-redirect/...):
        follow one hop to get the real page address (better for caching, dedup and reading)."""
        if "grounding-api-redirect" not in url:
            return url
        try:
            r = httpx.head(url, follow_redirects=False, timeout=8)
            return r.headers.get("location") or url
        except Exception:
            return url


_DROP_OPS = re.compile(r"\b(?:site|filetype):(?:\"[^\"]*\"|\S+)", re.I)
_KEEP_OPS = re.compile(r"\b(?:intitle|inurl|intext):", re.I)


def relax_query(q: str) -> str:
    """'site:rekrute.com "stage PFE" "IA" Maroc' -> 'rekrute stage PFE IA Maroc' (search engines, and above
    all the unofficial DuckDuckGo access, often return nothing for over-constrained queries)."""
    sites = re.findall(r"site:([\w.-]+)", q, flags=re.I)
    q2 = _KEEP_OPS.sub(" ", _DROP_OPS.sub(" ", q)).replace('"', " ")
    if sites:
        q2 = sites[0].split(".")[0] + " " + q2
    return re.sub(r"\s+", " ", q2).strip()


class SearchRouter:
    """Cache + fallback chain + circuit breaker + quota accounting around the providers.

    For each query: answer from the cache if possible; otherwise try the providers in order. A provider
    that fails ``max_consecutive_failures`` times in a row, or returns HTTP 429, rests for a while and the
    next one is used. An empty answer is retried once with a relaxed query."""

    def __init__(self, providers: list[SearchProvider], cfg: SearchCfg, kb: KnowledgeBase | None):
        self.providers, self.cfg, self.kb = providers, cfg, kb
        self.max_age = cfg.cache_days * 86400
        self.failures: dict[str, int] = {}
        self.resting_until: dict[str, float] = {}

    # backwards compatibility: ``search.provider`` was a single provider
    @property
    def provider(self) -> SearchProvider:
        return self.providers[0]

    @property
    def name(self) -> str:
        return self.providers[0].name

    def _over_cap(self, name: str) -> bool:
        if self.kb is None:
            return False
        day, month = self.cfg.daily_caps.get(name), self.cfg.monthly_caps.get(name)
        tz = SEARCH_RESET_TZ.get(name, "UTC")
        if day and self.kb.search_calls(name, since=period_start("day", tz)) >= day:
            return True
        return bool(month and self.kb.search_calls(name, since=period_start("month", tz)) >= month)

    def _call(self, prov: SearchProvider, query: str, n: int) -> list[SearchResult]:
        last: Exception | None = None
        for attempt in range(1 + max(0, self.cfg.retries)):
            check_cancel()
            t0 = time.time()
            try:
                res = prov.search(query, n)
                self._log(prov.name, True, len(res), time.time() - t0, "")
                return res
            except NoResults:
                self._log(prov.name, True, 0, time.time() - t0, "no results")
                return []
            except QuotaExceeded as e:
                self._log(prov.name, False, 0, time.time() - t0, "quota")
                self.resting_until[prov.name] = time.time() + e.retry_after
                emit("search_resting", provider=prov.name, until=self.resting_until[prov.name], reason="quota")
                raise
            except Exception as e:  # timeout, connection reset, HTTP 5xx, 403...
                last = e
                self._log(prov.name, False, 0, time.time() - t0, type(e).__name__)
                if attempt < self.cfg.retries:
                    from ..utils import sleep

                    sleep(1.5 * (attempt + 1))
        raise last or RuntimeError("search failed")

    def _log(self, provider: str, ok: bool, n: int, secs: float, error: str) -> None:
        if self.kb is not None:
            self.kb.log_search(provider, ok, n, secs, error)
        emit("search_call", provider=provider, ok=ok, results=n, seconds=round(secs, 2), error=error)

    def search(self, query: str, n: int) -> list[SearchResult]:
        key = sha(f"{n}|{query.strip().lower()}")
        if self.kb is not None:
            hit = self.kb.cache_get("search_cache", key, self.max_age)
            if hit is not None:
                emit("search_cache_hit", query=query)
                return [SearchResult(**h) for h in hit]
        errors = []
        for prov in self.providers:
            now = time.time()
            if self.resting_until.get(prov.name, 0) > now:
                errors.append(f"{prov.name}: resting")
                continue
            if self._over_cap(prov.name):
                errors.append(f"{prov.name}: daily/monthly cap reached")
                continue
            try:
                res = self._call(prov, query, n)
                if not res and self.cfg.relax_empty_queries and relax_query(query) != query:
                    res = self._call(prov, relax_query(query), n)
            except QuotaExceeded as e:
                errors.append(str(e)[:120])
                console.log(f"[yellow]{prov.name} search quota reached, switching provider[/]")
                continue
            except Exception as e:
                self.failures[prov.name] = self.failures.get(prov.name, 0) + 1
                errors.append(f"{prov.name}: {str(e)[:160]}")
                if self.failures[prov.name] >= self.cfg.max_consecutive_failures:
                    self.resting_until[prov.name] = now + self.cfg.cooldown_seconds
                    self.failures[prov.name] = 0
                    emit("search_resting", provider=prov.name, until=self.resting_until[prov.name],
                         reason=f"{self.cfg.max_consecutive_failures} failures in a row")
                    console.log(f"[yellow]{prov.name} failed {self.cfg.max_consecutive_failures} times in a row: "
                                f"resting {self.cfg.cooldown_seconds:.0f}s, using the next provider[/]")
                continue
            self.failures[prov.name] = 0
            if res:
                if self.kb is not None:
                    self.kb.cache_put("search_cache", key, [r.model_dump() for r in res])
                return res
            errors.append(f"{prov.name}: no results")
        console.log(f"[red]search gave nothing for {query!r}: {'; '.join(errors)[:400]}[/]")
        return []


# kept for code that imported the old name
CachedSearch = SearchRouter


def make_provider(name: str, cfg: SearchCfg) -> SearchProvider:
    p = name.lower()
    if p == "duckduckgo":
        prov: SearchProvider = DuckDuckGoSearch(cfg.region, cfg.ddgs_backend, cfg.timeout)
    elif p == "tavily":
        prov = TavilySearch()
    elif p == "brave":
        prov = BraveSearch()
    elif p == "serper":
        prov = SerperSearch()
    elif p == "searxng":
        prov = SearxngSearch(cfg.searxng_url)
    elif p == "gemini":
        prov = GeminiGroundedSearch(cfg.gemini_model, cfg.timeout)
    elif p == "mock":
        from .mock import MockSearch

        prov = MockSearch()
    else:
        raise ValueError(f"unknown search provider {name}")
    if p != "gemini":
        prov.timeout = cfg.timeout
    return prov


def make_search(cfg: SearchCfg, kb: KnowledgeBase | None = None) -> SearchRouter:
    return SearchRouter([make_provider(n, cfg) for n in cfg.chain], cfg, kb)
