"""The GUI's non-visual parts: live monitor, quota headers, workspace files (no browser needed)."""
import httpx

from jobhunter import utils
from jobhunter.gui.monitor import Monitor
from jobhunter.gui.workspace import Workspace
from jobhunter.llm.client import ratelimit_headers
from jobhunter.pipeline.runner import Pipeline


def test_monitor_follows_a_full_run(settings, profile, conditions):
    mon = Monitor()
    try:
        out = Pipeline(settings, profile, conditions).run()
        snap = mon.snapshot()
        assert snap["phases"] == {p: "done" for p in snap["phases"]}
        assert snap["tokens"]["calls"] > 10 and snap["tokens"]["in"] > 0
        assert snap["agents"]["adapter"]["calls"] >= 1 and snap["agents"]["evaluator"]["completion_tokens"] > 0
        assert snap["counters"]["web_searches"] > 0 and snap["counters"]["applications_done"] >= 1
        assert any("offers discovered" in t for _, _, t in mon.logs_since(0))
        assert (out / "results.json").exists()
        from jobhunter.rag.store import KnowledgeBase

        kb = KnowledgeBase(settings.data_dir / "jobhunter.db")
        rows = mon.model_rows(settings, kb)
        assert rows and rows[0]["target"] == "mock:mock-model" and rows[0]["rpd_used"] > 10
        assert rows[0]["roles"][0] == "orchestrator" and not rows[0]["blocked"]
        srows = mon.search_rows(settings, kb)
        assert srows[0]["provider"] == "mock" and srows[0]["day_used"] > 0 and srows[0]["ok_rate"] == 1.0
        assert snap["counters"]["web_searches"] == sum(v["ok"] + v["failed"] for v in mon.search_stats.values())
    finally:
        utils.TRACE_HOOKS.remove(mon.on_event)
        utils.LOG_HOOKS.remove(mon.on_log)


def test_stop_button_cancels_between_steps(settings, profile, conditions):
    import pytest

    utils.CANCEL.set()
    try:
        with pytest.raises(utils.RunCancelled):
            Pipeline(settings, profile, conditions).run()
    finally:
        utils.CANCEL.clear()


def test_ratelimit_headers():
    h = httpx.Headers({"x-ratelimit-remaining-requests": "13", "x-ratelimit-limit-requests": "14",
                       "anthropic-ratelimit-tokens-remaining": "900", "content-type": "json"})
    assert ratelimit_headers(h) == {"remaining-requests": "13", "limit-requests": "14", "tokens-remaining": "900"}


def test_workspace_roundtrip_keeps_comments(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    assert len(ws.ensure()) == 4
    ws.write_env({"GROQ_API_KEYS": "k1,k2"})
    env = ws.env.read_text()
    assert "GROQ_API_KEYS=k1,k2" in env and "console.groq.com" in env  # help comment kept
    import os

    assert os.environ["GROQ_API_KEYS"] == "k1,k2"
    ws.write_env({"GROQ_API_KEYS": ""})
    assert "GROQ_API_KEYS" not in os.environ

    text = ws.update_yaml(ws.settings_file, {("hyper", "search_depth"): 5})
    assert "search_depth: 5          # searcher <-> analyser" in text
    assert ws.validate_settings_text(text) is None
    assert ws.validate_settings_text("hyper: {search_depth: [1]}")
    text = ws.update_yaml(ws.conditions, {("locations",): ["Rabat"]})
    assert "# Your ethical rules" in text and ws.validate_conditions_text(text) is None
