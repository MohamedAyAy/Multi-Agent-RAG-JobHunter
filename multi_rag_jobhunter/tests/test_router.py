import httpx
import openai
import pytest

from jobhunter.config import ProviderCfg
from jobhunter.llm.client import AllTargetsExhausted, LLMRouter
from jobhunter.models import QueryBatch
from jobhunter.rag.store import KnowledgeBase


class FakeCompletions:
    def __init__(self, behaviour):
        self.behaviour = behaviour  # list of exceptions/strings consumed in order (per key)
        self.calls = 0

    def create(self, **kw):
        self.calls += 1
        item = self.behaviour.pop(0) if self.behaviour else '{"queries": []}'
        if isinstance(item, Exception):
            raise item
        msg = type("M", (), {"content": item})()
        return type("R", (), {"choices": [type("C", (), {"message": msg})()], "usage": None})()


def fake_client(completions):
    return type("Client", (), {"chat": type("Chat", (), {"completions": completions})()})()


def rate_limit():
    resp = httpx.Response(429, request=httpx.Request("POST", "http://x"), headers={"retry-after": "1"})
    return openai.RateLimitError("rate limited", response=resp, body=None)


def router(settings, tmp_path):
    settings.llm.providers = {"p": ProviderCfg(api_keys=["k1", "k2"], rpm=0),
                              "q": ProviderCfg(api_keys=["k3"], rpm=0)}
    settings.llm.roles = {"orchestrator": ["p:model-a", "q:model-b"]}
    r = LLMRouter(settings, KnowledgeBase(tmp_path / "kb.db"))
    r.sleep = lambda s: None
    return r


def test_key_rotation_on_429(settings, tmp_path):
    r = router(settings, tmp_path)
    k1 = FakeCompletions([rate_limit()])
    k2 = FakeCompletions(['{"queries": [{"query": "ok"}]}'])
    r.pools["p"]._clients = {"k1": fake_client(k1), "k2": fake_client(k2)}
    out = r.structured("orchestrator", "sys", "user", QueryBatch, task="t")
    assert out.queries[0].query == "ok" and k1.calls == 1 and k2.calls == 1
    # second identical call is served from cache: no new API call
    r.structured("orchestrator", "sys", "user", QueryBatch, task="t")
    assert k2.calls == 1


def test_fallback_to_next_provider_and_self_repair(settings, tmp_path):
    r = router(settings, tmp_path)
    resp = httpx.Response(404, request=httpx.Request("POST", "http://x"))
    nf = openai.NotFoundError("model not found", response=resp, body=None)
    r.pools["p"]._clients = {"k1": fake_client(FakeCompletions([nf])), "k2": fake_client(FakeCompletions([nf]))}
    q = FakeCompletions(["sorry, no json", '{"queries": [{"query": "fixed"}]}'])
    r.pools["q"]._clients = {"k3": fake_client(q)}
    out = r.structured("orchestrator", "sys", "user2", QueryBatch, task="t")
    assert out.queries[0].query == "fixed" and q.calls == 2


def test_exhausted(settings, tmp_path):
    r = router(settings, tmp_path)
    settings.llm.max_wait_seconds = 0
    r.pools["p"]._clients = {"k1": fake_client(FakeCompletions([rate_limit()])),
                             "k2": fake_client(FakeCompletions([rate_limit()]))}
    r.pools["q"]._clients = {"k3": fake_client(FakeCompletions([rate_limit()]))}
    with pytest.raises(AllTargetsExhausted):
        r.chat("orchestrator", [{"role": "user", "content": "x"}])
