"""Quota book-keeping: how much of each model's / search engine's free quota is used, what is left,
and when it resets.

Three sources of truth, from the most to the least reliable:
1. **What the provider tells us**: rate-limit headers (Groq, OpenAI, OpenRouter, Anthropic) and the
   body of an HTTP 429 (Google writes the quota name, its limit and the retry delay).
   Limits learned from a 429 are stored in the ``quota_learned`` table and survive restarts.
2. **What you configured**: ``llm.limits`` in settings.yaml (copy the numbers from AI Studio →
   *Usage & limits*, they differ per account and change often).
3. **What we counted**: every request is logged in the ``usage`` table, so "used today" is exact even
   when the limit is unknown.

Daily quotas do not reset at the same moment everywhere: Gemini resets at **midnight Pacific time**
(09:00 in Morocco in winter), most others at midnight UTC or on a rolling window.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

DEFAULT_RESET_TZ = {"gemini": "America/Los_Angeles"}
SEARCH_RESET_TZ = {"gemini": "America/Los_Angeles"}


def period_start(period: str, tz: str = "UTC", now: float | None = None) -> float:
    """Epoch seconds of the start of the current day / month in time zone ``tz``."""
    z = ZoneInfo(tz or "UTC")
    d = datetime.fromtimestamp(now if now is not None else time.time(), z)
    if period == "minute":
        return (now if now is not None else time.time()) - 60
    d = d.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "month":
        d = d.replace(day=1)
    return d.timestamp()


def next_reset(period: str, tz: str = "UTC", now: float | None = None) -> float:
    z = ZoneInfo(tz or "UTC")
    start = datetime.fromtimestamp(period_start(period, tz, now), z)
    if period == "month":
        nxt = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
    else:
        nxt = start + timedelta(days=1)
    return nxt.timestamp()


def parse_quota_error(text: str) -> dict:
    """Read Google's 429 body: which quota was hit, its limit, and when to retry.

    Example fragments: "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20",
    "retryDelay": "33s". Groq/OpenAI write "Please try again in 7m12.5s"."""
    out: dict = {}
    m = re.search(r'quotaId"?\s*[:=]\s*"?([A-Za-z0-9_-]+)', text)
    if m:
        out["quota_id"] = m.group(1)
        out["period"] = "day" if "PerDay" in m.group(1) else "minute" if "PerMinute" in m.group(1) else ""
        out["kind"] = "tokens" if "Token" in m.group(1) else "requests"
    m = re.search(r'quotaValue"?\s*[:=]\s*"?(\d+)', text)
    if m:
        out["limit"] = int(m.group(1))
    m = re.search(r'retryDelay"?\s*[:=]\s*"?([\d.]+)s', text) or re.search(r"try again in ([\d.]+)s", text)
    if m:
        out["retry_s"] = float(m.group(1))
    else:
        m = re.search(r"try again in (\d+)m([\d.]+)s", text)
        if m:
            out["retry_s"] = int(m.group(1)) * 60 + float(m.group(2))
    return out


@dataclass
class Limit:
    rpm: int = 0
    rpd: int = 0
    tpm: int = 0
    source: str = ""  # "settings", "learned from 429", ""


class QuotaBook:
    """Per-model limits + usage counts + pauses. One instance per LLMRouter (and one for the dashboard)."""

    def __init__(self, settings, kb=None):
        self.s, self.kb = settings, kb
        self.paused_until: dict[str, float] = {}   # target -> epoch (per-minute limit hit)

    # ------------------------------------------------------------------ configuration
    def reset_tz(self, target: str) -> str:
        prov = target.split(":")[0]
        cfg = self.s.llm.providers.get(prov)
        tz = getattr(cfg, "daily_reset_tz", "") if cfg else ""
        return tz or DEFAULT_RESET_TZ.get(prov, "UTC")

    def limit(self, target: str) -> Limit:
        conf = (self.s.llm.limits or {}).get(target) or {}
        lim = Limit(int(conf.get("rpm") or 0), int(conf.get("rpd") or 0), int(conf.get("tpm") or 0),
                    "settings" if conf else "")
        if self.kb is not None:
            for r in self.kb.query("SELECT period, kind, quota_limit FROM quota_learned WHERE target=?", (target,)):
                if not r["quota_limit"]:
                    continue
                if r["period"] == "day" and r["kind"] == "requests" and not lim.rpd:
                    lim.rpd, lim.source = r["quota_limit"], "learned from 429"
                elif r["period"] == "minute" and r["kind"] == "requests" and not lim.rpm:
                    lim.rpm, lim.source = r["quota_limit"], lim.source or "learned from 429"
                elif r["period"] == "minute" and r["kind"] == "tokens" and not lim.tpm:
                    lim.tpm, lim.source = r["quota_limit"], lim.source or "learned from 429"
        return lim

    # ------------------------------------------------------------------ usage
    def used(self, target: str, now: float | None = None) -> dict:
        now = now or time.time()
        if self.kb is None:
            return {"rpm": 0, "rpd": 0, "tpm": 0, "tpd": 0, "oldest_minute": None}
        day0 = period_start("day", self.reset_tz(target), now)
        d = self.kb.query("SELECT COUNT(*) AS n, COALESCE(SUM(prompt_tokens+completion_tokens),0) AS t "
                          "FROM usage WHERE target=? AND cached=0 AND created_at>=?", (target, day0))[0]
        m = self.kb.query("SELECT COUNT(*) AS n, COALESCE(SUM(prompt_tokens+completion_tokens),0) AS t, "
                          "MIN(created_at) AS oldest FROM usage WHERE target=? AND cached=0 AND created_at>=?",
                          (target, now - 60))[0]
        return {"rpm": m["n"], "rpd": d["n"], "tpm": m["t"], "tpd": d["t"], "oldest_minute": m["oldest"]}

    def exhausted_until(self, target: str) -> float:
        if self.kb is None:
            return 0.0
        rows = self.kb.query("SELECT MAX(exhausted_until) AS u FROM quota_learned WHERE target=?", (target,))
        return float(rows[0]["u"] or 0) if rows else 0.0

    # ------------------------------------------------------------------ decisions
    def blocked(self, target: str, now: float | None = None) -> tuple[bool, float, str]:
        """(blocked?, seconds to wait, reason). Lets the router skip a model *before* getting a 429."""
        now = now or time.time()
        if target.split(":")[0] in ("mock", "ollama"):
            return False, 0.0, ""
        ex = self.exhausted_until(target)
        if ex > now:
            return True, ex - now, "daily quota used up"
        if self.paused_until.get(target, 0) > now:
            return True, self.paused_until[target] - now, "per-minute limit"
        lim = self.limit(target)
        if not (lim.rpm or lim.rpd or lim.tpm):
            return False, 0.0, ""
        u = self.used(target, now)
        if lim.rpd and u["rpd"] >= lim.rpd:
            return True, next_reset("day", self.reset_tz(target), now) - now, "daily quota used up"
        if lim.rpm and u["rpm"] >= lim.rpm:
            wait = 60 - (now - (u["oldest_minute"] or now)) + 0.5
            return True, max(1.0, wait), "per-minute limit"
        if lim.tpm and u["tpm"] >= lim.tpm:
            wait = 60 - (now - (u["oldest_minute"] or now)) + 0.5
            return True, max(1.0, wait), "tokens-per-minute limit"
        return False, 0.0, ""

    def learn(self, target: str, info: dict, now: float | None = None) -> None:
        """Store what a 429 told us (limit, period) and pause / exhaust the model accordingly."""
        now = now or time.time()
        period, kind = info.get("period") or "", info.get("kind") or "requests"
        if period == "day":
            until = next_reset("day", self.reset_tz(target), now)
        else:
            until = 0.0
            self.paused_until[target] = now + float(info.get("retry_s") or 30)
        if self.kb is not None and (period or info.get("limit")):
            self.kb.execute("INSERT OR REPLACE INTO quota_learned(target, period, kind, quota_limit, exhausted_until,"
                            " source, updated_at) VALUES (?,?,?,?,?,?,?)",
                            (target, period or "unknown", kind, int(info.get("limit") or 0), until,
                             info.get("quota_id", ""), now))

    # ------------------------------------------------------------------ view for the dashboard
    def model_view(self, target: str, now: float | None = None) -> dict:
        now = now or time.time()
        lim, u = self.limit(target), self.used(target, now)
        blocked, wait, reason = self.blocked(target, now)
        tz = self.reset_tz(target)
        return {"target": target, "provider": target.split(":")[0], "model": target.partition(":")[2],
                "rpd_used": u["rpd"], "rpd_limit": lim.rpd, "rpm_used": u["rpm"], "rpm_limit": lim.rpm,
                "tpm_used": u["tpm"], "tpm_limit": lim.tpm, "tokens_today": u["tpd"], "source": lim.source,
                "blocked": blocked, "wait_s": wait, "reason": reason, "reset_tz": tz,
                "daily_reset_at": next_reset("day", tz, now)}


def search_view(cfg, kb, provider: str, now: float | None = None) -> dict:
    now = now or time.time()
    tz = SEARCH_RESET_TZ.get(provider, "UTC")
    out = {"provider": provider, "day_used": 0, "day_cap": cfg.daily_caps.get(provider, 0), "month_used": 0,
           "month_cap": cfg.monthly_caps.get(provider, 0), "ok_rate": None, "last_error": "", "reset_tz": tz,
           "daily_reset_at": next_reset("day", tz, now), "monthly_reset_at": next_reset("month", tz, now)}
    if kb is None:
        return out
    out["day_used"] = kb.search_calls(provider, since=period_start("day", tz, now))
    out["month_used"] = kb.search_calls(provider, since=period_start("month", tz, now))
    rows = kb.query("SELECT ok, error FROM search_usage WHERE provider=? ORDER BY id DESC LIMIT 30", (provider,))
    if rows:
        out["ok_rate"] = sum(r["ok"] for r in rows) / len(rows)
        bad = [r["error"] for r in rows if not r["ok"]]
        out["last_error"] = bad[0] if bad else ""
    return out
