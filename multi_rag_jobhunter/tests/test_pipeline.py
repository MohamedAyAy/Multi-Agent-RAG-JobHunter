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
    # ethics + scam filters: no application for the betting company or the scam
    names = " ".join(a.name for a in apps)
    assert "nimbus" not in names and "quickcash" not in names
    kb = KnowledgeBase(settings.data_dir / "jobhunter.db")
    assert kb.get_company("nimbus-bet")["status"] == "excluded"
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


def test_skip_stages_only_offers(settings, profile, conditions):
    p = Pipeline(settings, profile, conditions, skip=["investigation", "applications"])
    out = p.run()
    steps = [s for s, _ in p.ckpt.steps()]
    assert any(s.startswith("discovery:") for s in steps)
    assert not any(s.startswith("company:") and ":s0:d" in s for s in steps)  # no web investigation
    assert not any(s.startswith("apply:") for s in steps)
    assert (out / "offers.csv").exists() and not list((out / "applications").iterdir())


def test_resume_skipping_the_rest_of_discovery(settings, profile, conditions):
    from jobhunter.llm.mock import MockLLM

    p1 = Pipeline(settings, profile, conditions)
    p1.llm._mock = MockLLM(fail_on={"discovery_queries": 1})  # crash in the middle of discovery
    with pytest.raises(RuntimeError):
        p1.run()
    p2 = Pipeline(settings, profile, conditions, run_id=p1.run_id, skip=["discovery"])
    fresh = MockLLM()
    p2.llm._mock = fresh
    out = p2.run()
    assert "discovery_queries" not in fresh.calls and "review_discovery" not in fresh.calls
    assert (out / "SUMMARY.md").exists()


def test_focus_mode_on_my_own_offers_and_companies(settings, profile, conditions):
    from jobhunter.models import FocusTargets

    pasted = ("OFFER\nTitle: Stage PFE NLP Chatbot\nCompany: Atlas Data Solutions\nLocation: Casablanca\nType: PFE\n"
              "Requirements: Python; NLP; Machine Learning\nStack: Python, HuggingFace\n"
              "Email: stages@atlasdata.example\nSummary: Build a customer-service chatbot.\nEND")
    t = FocusTargets(offer_texts=[pasted], companies=["Sahara Robotics"])
    p = Pipeline(settings, profile, conditions, targets=t)
    out = p.run()
    steps = [s for s, _ in p.ckpt.steps()]
    assert not any(s.startswith("discovery:") for s in steps)  # no open exploration
    res = json.loads((out / "results.json").read_text())
    titles = {a["offer"]["title"] for a in res["applications"]}
    assert "Stage PFE NLP Chatbot" in titles
    assert any(a["offer"]["company"] == "Sahara Robotics" for a in res["applications"])  # offer found on its page
    assert set(res["companies"]) == {"atlas-data-solutions", "sahara-robotics"}
    # resuming keeps the same targets without passing them again
    assert Pipeline(settings, profile, conditions, run_id=p.run_id).targets == t


def test_assistant_chat_uses_past_results(settings, profile, conditions):
    from jobhunter.agents import AgentContext, Assistant

    p = Pipeline(settings, profile, conditions)
    p.run()
    a = Assistant(AgentContext(settings, p.llm, p.kb, p.retriever, p.tracer))
    r1 = a.chat("Tell me about Sahara Robotics: is the pressure high?")
    assert r1["lookups"][0]["tool"] == "company_dossier" and "pressure" in r1["lookups"][0]["result"]
    assert "Sahara" in r1["answer"] or "pressure" in r1["answer"]
    r2 = a.chat("Which offers are the best for me?", conversation=r1["conversation"])
    assert any(x["tool"] == "list_offers" for x in r2["lookups"])
    assert "match=" in r2["answer"]
    hist = a.history(r1["conversation"])
    assert [h["role"] for h in hist] == ["user", "assistant", "user", "assistant"]
    assert a.conversations()[0]["n"] == 4
