"""One door to every LLM: the ``LLMRouter``.

Responsibilities (each one solves a problem listed in the project specification):
* **Provider abstraction** - Gemini, Groq, OpenRouter, Anthropic, OpenAI and Ollama all
  expose an *OpenAI-compatible* endpoint, so a single SDK (``openai``) talks to all of them.
* **Role routing** - each agent has an ordered fallback chain of models (settings.yaml).
* **Key rotation + rate limiting** (Problem 2/4) - several API keys per provider; a key that
  returns HTTP 429 is put in "cool-down" and the next one is used.
* **Caching** (Problem 5) - identical requests are answered from SQLite: after a crash,
  re-running the pipeline replays finished calls instantly and for free.
* **Structured output** - ask for JSON, extract it robustly, validate with Pydantic, and
  if invalid send the validation error back to the model to fix it ("self-repair").
"""
from __future__ import annotations

import json
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from ..config import ProviderCfg, Settings
from ..quota import QuotaBook, parse_quota_error
from ..rag.store import KnowledgeBase, sha
from .. import utils
from ..utils import Tracer, console, emit
from .json_utils import JSONExtractionError, extract_json, schema_hint

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class AllTargetsExhausted(LLMError):
    pass


@dataclass
class KeyState:
    key: str
    cooldown_until: float = 0.0
    dead: bool = False
    calls: deque = field(default_factory=deque)  # timestamps of recent calls (for RPM)


class ProviderPool:
    """The API keys of one provider + a client-side requests-per-minute limiter."""

    def __init__(self, name: str, cfg: ProviderCfg):
        self.name, self.cfg = name, cfg
        self.keys = [KeyState(k) for k in cfg.resolved_keys()]
        self._clients: dict[str, Any] = {}
        self._next = 0

    def client(self, key: str):
        if key not in self._clients:
            from openai import OpenAI

            self._clients[key] = OpenAI(api_key=key, base_url=self.cfg.base_url or None,
                                        timeout=self.cfg.timeout, max_retries=0)
        return self._clients[key]

    def acquire(self) -> tuple[KeyState | None, float]:
        """Return a usable key now, or (None, seconds_until_one_is_free)."""
        now = time.time()
        soonest = float("inf")
        n = len(self.keys)
        for i in range(n):
            ks = self.keys[(self._next + i) % n]
            if ks.dead:
                continue
            if ks.cooldown_until > now:
                soonest = min(soonest, ks.cooldown_until - now)
                continue
            if self.cfg.rpm:
                while ks.calls and now - ks.calls[0] > 60:
                    ks.calls.popleft()
                if len(ks.calls) >= self.cfg.rpm:
                    soonest = min(soonest, 60 - (now - ks.calls[0]) + 0.1)
                    continue
            ks.calls.append(now)
            self._next = (self._next + i + 1) % n
            return ks, 0.0
        return None, soonest


_RL_PREFIXES = ("x-ratelimit-", "anthropic-ratelimit-")


def ratelimit_headers(headers: Any) -> dict[str, str]:
    """Keep the quota headers a provider returns (Groq, OpenAI, OpenRouter, Anthropic...).
    Examples: x-ratelimit-remaining-requests, x-ratelimit-limit-tokens, x-ratelimit-reset-requests."""
    out: dict[str, str] = {}
    try:
        for k, v in headers.items():
            lk = k.lower()
            for pre in _RL_PREFIXES:
                if lk.startswith(pre):
                    out[lk[len(pre):]] = v
    except Exception:
        pass
    return out


def _retry_after(exc: Exception) -> float:
    try:
        ra = exc.response.headers.get("retry-after")  # type: ignore[attr-defined]
        if ra:
            return float(ra)
    except Exception:
        pass
    msg = str(exc).lower()
    if "per day" in msg or "perday" in msg or "daily" in msg:
        return 3600.0  # daily quota: do not hammer it, fall back to another provider
    return 30.0


class LLMRouter:
    def __init__(self, settings: Settings, kb: KnowledgeBase | None = None, run_id: str = "",
                 tracer: Tracer | None = None, mock_factory: Callable[[], Any] | None = None):
        self.s = settings
        self.kb = kb
        self.run_id = run_id
        self.tracer = tracer or Tracer(None)
        self.pools = {name: ProviderPool(name, cfg) for name, cfg in settings.llm.providers.items()}
        self._mock = None
        self._mock_factory = mock_factory
        self.quota = QuotaBook(settings, kb)
        self.sleep = utils.sleep  # injectable for tests; wakes up when the GUI Stop button is pressed

    # ------------------------------------------------------------------ low level
    @staticmethod
    def _cache_key(messages: list[dict], temperature: float, json_mode: bool) -> str:
        # The model name is NOT part of the key on purpose: if we resume with another
        # provider, already-answered questions are still reused.
        return sha(json.dumps([messages, temperature, json_mode], ensure_ascii=False))

    def _mock_llm(self):
        if self._mock is None:
            if self._mock_factory:
                self._mock = self._mock_factory()
            else:
                from .mock import MockLLM

                self._mock = MockLLM()
        return self._mock

    def _call_target(self, pool: ProviderPool, ks: KeyState, model: str, messages: list[dict],
                     temperature: float, max_tokens: int, json_mode: bool, task: str) -> tuple[str, int, int]:
        if pool.name == "mock":
            if pool.cfg.simulated_latency:
                self.sleep(pool.cfg.simulated_latency * random.uniform(0.5, 1.5))
            text = self._mock_llm().respond(task, messages)
            return text, sum(len(m["content"]) for m in messages) // 4, len(text) // 4
        kwargs: dict[str, Any] = dict(model=model, messages=messages, temperature=temperature,
                                      max_tokens=max_tokens)
        if json_mode and pool.cfg.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        completions = pool.client(ks.key).chat.completions
        raw_api = getattr(completions, "with_raw_response", None)
        if raw_api is not None:  # gives access to the HTTP headers (remaining quota)
            raw = raw_api.create(**kwargs)
            resp = raw.parse()
            limits = ratelimit_headers(raw.headers)
            if limits:
                emit("ratelimit", provider=pool.name, key=ks.key[-4:], model=model, limits=limits)
        else:
            resp = completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        pt = getattr(usage, "prompt_tokens", 0) or 0
        ct = getattr(usage, "completion_tokens", 0) or 0
        return text, pt, ct

    def chat(self, role: str, messages: list[dict], *, task: str = "", json_mode: bool = False,
             temperature: float | None = None, max_tokens: int | None = None, use_cache: bool = True) -> str:
        import openai

        utils.check_cancel()
        temperature = self.s.llm.temperature if temperature is None else temperature
        max_tokens = max_tokens or self.s.llm.max_output_tokens
        chain = self.s.llm.roles.get(role) or self.s.llm.roles.get("orchestrator") or []
        cache_key = self._cache_key(messages, temperature, json_mode)
        if use_cache and self.s.llm.cache and self.kb is not None:
            hit = self.kb.cache_get("llm_cache", cache_key)
            if hit is not None:
                self.kb.log_usage(self.run_id, role, "cache", 0, 0, 0.0, True)
                self.tracer.log("llm_cache_hit", role=role, task=task)
                return hit

        errors: list[str] = []
        deadline = time.time() + self.s.llm.max_wait_seconds
        while True:
            soonest = float("inf")
            for target in chain:
                prov, _, model = target.partition(":")
                pool = self.pools.get(prov)
                if pool is None or not pool.keys:
                    errors.append(f"{target}: provider not configured or no API key")
                    continue
                blk, wait, why = self.quota.blocked(target)
                if blk:  # known limit reached: skip this model before getting a 429
                    errors.append(f"{target}: {why}")
                    if why != "daily quota used up":
                        soonest = min(soonest, wait)
                    emit("model_skipped", role=role, target=target, reason=why, wait=round(wait))
                    continue
                failures = 0
                use_json = json_mode
                while True:
                    ks, wait = pool.acquire()
                    if ks is None:
                        soonest = min(soonest, wait)
                        break
                    t0 = time.time()
                    emit("llm_start", role=role, task=task, target=target, provider=prov)
                    try:
                        text, pt, ct = self._call_target(pool, ks, model, messages, temperature,
                                                         max_tokens, use_json, task)
                    except openai.RateLimitError as e:
                        info = parse_quota_error(f"{e} {json.dumps(getattr(e, 'body', None), default=str)}")
                        if info:
                            self.quota.learn(target, info)
                            emit("quota_learned", target=target, role=role, **info)
                        errors.append(f"{target}: rate limited {info.get('quota_id', '')}")
                        if info.get("period") == "day" or "PerModel" in info.get("quota_id", ""):
                            # Google counts quotas per project AND per model: the key is fine for the
                            # other models, so only this model waits (until the daily reset if needed).
                            console.log(f"[yellow]429 on {target}: {info.get('quota_id', 'quota')} "
                                        f"(limit {info.get('limit', '?')}), trying the next model[/]")
                            break
                        ks.cooldown_until = time.time() + (info.get("retry_s") or _retry_after(e))
                        emit("key_cooldown", provider=prov, key=ks.key[-4:], role=role,
                             until=ks.cooldown_until, limits=ratelimit_headers(e.response.headers))
                        console.log(f"[yellow]429 on {target} (key …{ks.key[-4:]}), rotating[/]")
                        continue
                    except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
                        ks.dead = True
                        emit("key_dead", provider=prov, key=ks.key[-4:], role=role, error=str(e)[:200])
                        errors.append(f"{target}: auth error {e}")
                        continue
                    except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
                        failures += 1
                        errors.append(f"{target}: {type(e).__name__}")
                        emit("llm_error", role=role, target=target, error=type(e).__name__)
                        if failures >= self.s.llm.max_retries_per_target:
                            break
                        self.sleep(min(30, 2 ** failures + random.random()))
                        continue
                    except openai.BadRequestError as e:
                        if use_json and "response_format" in str(e).lower():
                            use_json = False  # endpoint does not support JSON mode: retry without
                            continue
                        errors.append(f"{target}: bad request {str(e)[:200]}")
                        break
                    except openai.APIStatusError as e:  # 404 model not found, etc.
                        errors.append(f"{target}: HTTP {getattr(e, 'status_code', '?')} {str(e)[:200]}")
                        break
                    dt = time.time() - t0
                    if self.kb is not None:
                        self.kb.log_usage(self.run_id, role, target, pt, ct, dt, False)
                    self.tracer.log("llm_call", role=role, task=task, target=target, prompt_tokens=pt,
                                    completion_tokens=ct, seconds=round(dt, 2), preview=text[:300])
                    if use_cache and self.s.llm.cache and self.kb is not None and text.strip():
                        self.kb.cache_put("llm_cache", cache_key, text)
                    return text
            if soonest < float("inf") and time.time() + soonest <= deadline:
                console.log(f"[yellow]All models for '{role}' busy, waiting {soonest:.0f}s[/]")
                emit("rate_wait", role=role, seconds=round(soonest, 1))
                self.sleep(max(0.5, soonest))
                continue
            emit("llm_exhausted", role=role, errors=errors[-6:])
            raise AllTargetsExhausted(f"No model available for role '{role}'. Errors: {errors[-6:]}")

    # ------------------------------------------------------------------ structured
    def structured(self, role: str, system: str, user: str, schema: type[T], *, task: str = "",
                   temperature: float | None = None, max_fix_attempts: int = 2) -> T:
        system_full = (f"{system}\n\nAnswer ONLY with one JSON object, no prose, matching this shape:\n"
                       f"{schema_hint(schema)}")
        messages = [{"role": "system", "content": system_full}, {"role": "user", "content": user}]
        last_err = ""
        for attempt in range(max_fix_attempts + 1):
            text = self.chat(role, messages, task=task, json_mode=True, temperature=temperature,
                             use_cache=(attempt == 0))
            try:
                data = extract_json(text)
                if isinstance(data, list):  # some models return the list directly
                    first_list = next((n for n, f in schema.model_fields.items()
                                       if "list" in str(f.annotation)), None)
                    data = {first_list: data} if first_list else {}
                return schema.model_validate(data)
            except (JSONExtractionError, ValidationError) as e:
                last_err = str(e)[:1500]
                self.tracer.log("llm_invalid_json", role=role, task=task, error=last_err[:300])
                if attempt == 0 and self.kb is not None:  # do not keep a bad answer in cache
                    t = self.s.llm.temperature if temperature is None else temperature
                    self.kb.execute("DELETE FROM llm_cache WHERE key=?", (self._cache_key(messages, t, True),))
                messages = messages[:2] + [
                    {"role": "assistant", "content": text[:4000]},
                    {"role": "user", "content": f"Your answer was not valid: {last_err}\n"
                                                f"Return ONLY the corrected JSON object."},
                ]
        raise LLMError(f"[{role}/{task}] could not obtain valid {schema.__name__}: {last_err}")
