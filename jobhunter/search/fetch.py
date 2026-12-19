"""Download a web page and turn it into clean text (Problem 6).

Steps: robots.txt check -> polite per-domain delay -> HTTP GET (httpx) ->
main-content extraction (trafilatura removes menus, ads, footers) ->
optional JavaScript rendering with Playwright when the static HTML is empty.

We do NOT try to defeat anti-bot systems. If a site blocks us (403, Cloudflare
challenge, CAPTCHA) we keep the search-result snippet instead and report it: the
analyser can still work with snippets and the user is told which pages were blocked.
"""
from __future__ import annotations

import re
import threading
import time
import urllib.robotparser
from urllib.parse import urlparse

import httpx

from ..config import FetchCfg

BLOCK_MARKERS = ("cf-challenge", "captcha", "are you a robot", "access denied", "enable javascript and cookies")


class FetchResult:
    def __init__(self, url: str, text: str = "", title: str = "", status: str = "ok"):
        self.url, self.text, self.title, self.status = url, text, title, status

    def __repr__(self) -> str:
        return f"FetchResult({self.url!r}, status={self.status}, chars={len(self.text)})"


class Fetcher:
    def __init__(self, cfg: FetchCfg, page_store: dict[str, str] | None = None):
        self.cfg = cfg
        self.http = httpx.Client(timeout=cfg.timeout, follow_redirects=True,
                                 headers={"User-Agent": cfg.user_agent,
                                          "Accept-Language": "fr,en;q=0.8"})
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._last_hit: dict[str, float] = {}
        self._lock = threading.Lock()
        self.page_store = page_store  # mock:// pages for offline mode

    # ------------------------------------------------------------------ politeness
    def allowed(self, url: str) -> bool:
        if not self.cfg.respect_robots_txt:
            return True
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.http.get(base + "/robots.txt", timeout=8)
                if r.status_code >= 400:
                    rp = None  # no robots.txt = allowed
                else:
                    rp.parse(r.text.splitlines())
            except httpx.HTTPError:
                rp = None
            self._robots[base] = rp
        rp = self._robots[base]
        return True if rp is None else rp.can_fetch(self.cfg.user_agent, url)

    def _wait_domain(self, url: str) -> None:
        dom = urlparse(url).netloc
        with self._lock:
            wait = self._last_hit.get(dom, 0) + self.cfg.delay_per_domain - time.time()
            self._last_hit[dom] = time.time() + max(0, wait)
        if wait > 0:
            time.sleep(wait)

    # ------------------------------------------------------------------ extraction
    @staticmethod
    def html_to_text(html: str, url: str = "") -> tuple[str, str]:
        title_m = re.search(r"<title[^>]*>(.*?)</title>", html, flags=re.S | re.I)
        title = re.sub(r"\s+", " ", title_m.group(1)).strip() if title_m else ""
        text = ""
        try:
            import trafilatura

            text = trafilatura.extract(html, url=url or None, include_comments=True, include_tables=True,
                                       favor_recall=True) or ""
        except Exception:
            text = ""
        if len(text) < 200:  # fallback: crude tag stripping
            body = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
            body = re.sub(r"<[^>]+>", " ", body)
            body = re.sub(r"[ \t\r\f\v]+", " ", body)
            body = re.sub(r"\n\s*\n+", "\n\n", body).strip()
            if len(body) > len(text):
                text = body
        return text, title

    def _render_js(self, url: str) -> str:
        from playwright.sync_api import sync_playwright  # optional dependency

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=self.cfg.user_agent)
            page.goto(url, timeout=int(self.cfg.timeout * 1000), wait_until="networkidle")
            html = page.content()
            browser.close()
        return html

    def fetch(self, url: str) -> FetchResult:
        if url.startswith("mock://"):
            text = (self.page_store or {}).get(url, "")
            return FetchResult(url, text, url, "ok" if text else "error")
        if not url.startswith(("http://", "https://")):
            return FetchResult(url, status="error")
        if any(url.lower().endswith(ext) for ext in (".pdf", ".doc", ".docx", ".zip", ".png", ".jpg")):
            return FetchResult(url, status="skipped")
        if not self.allowed(url):
            return FetchResult(url, status="robots")
        self._wait_domain(url)
        try:
            r = self.http.get(url)
        except httpx.HTTPError as e:
            return FetchResult(url, status=f"error:{type(e).__name__}")
        if r.status_code in (401, 403, 429, 503):
            return FetchResult(url, status=f"blocked:{r.status_code}")
        if r.status_code >= 400 or "html" not in r.headers.get("content-type", "html"):
            return FetchResult(url, status=f"error:{r.status_code}")
        html = r.text
        if any(m in html[:5000].lower() for m in BLOCK_MARKERS) and len(html) < 20000:
            return FetchResult(url, status="blocked:challenge")
        text, title = self.html_to_text(html, url)
        if len(text) < 300 and self.cfg.use_playwright:
            try:
                text, title = self.html_to_text(self._render_js(url), url)
            except Exception as e:  # playwright not installed / failed
                return FetchResult(url, text, title, status=f"js_failed:{type(e).__name__}")
        return FetchResult(url, text[: self.cfg.max_chars_per_page], title, "ok" if text else "empty")
