import json

import pytest

from jobhunter.kb_tools import ask_kb, export_kb, import_kb
from jobhunter.llm.mock import MockLLM
from jobhunter.pipeline.runner import Pipeline
from jobhunter.rag.store import KnowledgeBase


def test_full_run_produces_reports(settings, profile, conditions):
    out = Pipeline(settings, profile, conditions).run()
    summary = (out / "SUMMARY.md").read_text()
    assert "Atlas Data Solutions" in summary
    apps = list((out / "applications").iterdir())
    assert apps and all((a / "cv.md").exists() and (a / "evaluation.md").exists() for a in apps)
    # ethics + scam filters: no application for the conventional bank or the scam
    names = " ".join(a.name for a in apps)
    assert "nimbus" not in names and "quickcash" not in names
    kb = KnowledgeBase(settings.data_dir / "jobhunter.db")
    assert kb.get_company("nimbus-bank")["status"] == "excluded"
    assert kb.get_company("quickcash-recrutement")["status"] == "excluded"
    assert kb.strategy_notes("atlas-data-solutions")  # lessons saved for the next run


def test_crash_and_resume_reuses_finished_work(settings, profile, conditions):
    p1 = Pipeline(settings, profile, conditions)
    p1.llm._mock = MockLLM(fail_on={"evaluate_application": 1})
    with pytest.raises(RuntimeError, match="simulated crash"):
        p1.run()
    run_id = p1.run_id
    kb = KnowledgeBase(settings.data_dir / "jobhunter.db")
    assert kb.query("SELECT status FROM runs WHERE id=?", (run_id,))[0]["status"] == "failed"

    p2 = Pipeline(settings, profile, conditions, run_id=run_id)
    fresh = MockLLM()
    p2.llm._mock = fresh
    out = p2.run()
    assert (out / "SUMMARY.md").exists()
    # discovery and investigation were checkpointed: the new "process" never redid them
    assert "extract_offers" not in fresh.calls and "extract_facts" not in fresh.calls
    assert fresh.calls.get("evaluate_application", 0) >= 1


def test_second_run_uses_memory(settings, profile, conditions):
    Pipeline(settings, profile, conditions).run()
    p2 = Pipeline(settings, profile, conditions)
    p2.run()
    steps = [s for s, _ in p2.ckpt.steps()]
    # known companies start with a review of the stored dossier instead of a blind search
    assert any(s.startswith("company:atlas-data-solutions:review0") for s in steps)
    past = KnowledgeBase(settings.data_dir / "jobhunter.db").past_queries("discovery", 100)
    queries = [r["query"].lower() for r in past]
    assert queries and len(set(queries)) == len(queries)  # never repeats a past query


def test_export_import_and_ask(settings, profile, conditions, tmp_path):
    p = Pipeline(settings, profile, conditions)
    p.run()
    pack = tmp_path / "pack.zip"
    counts = export_kb(p.kb, pack)
    assert counts["companies"] == 4 and counts["facts"] > 10

    settings2 = settings.model_copy(deep=True)
    settings2.paths.data_dir = str(tmp_path / "friend")
    friend = Pipeline(settings2, profile, conditions)
    imported = import_kb(friend.kb, friend.retriever, pack)
    assert imported["companies"] == 4
    assert not friend.kb.query("SELECT 1 FROM documents WHERE kind='profile' AND url!='profile://master'")
    ans = ask_kb(friend.kb, friend.retriever, friend.llm, "What is the PFE salary at Atlas Data Solutions?")
    assert ans.answer
    assert json.loads(friend.kb.get_company("atlas-data-solutions")["dossier"])["name"]
