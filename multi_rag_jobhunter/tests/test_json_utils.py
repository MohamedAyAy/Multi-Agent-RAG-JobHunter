import pytest

from jobhunter.llm.json_utils import JSONExtractionError, extract_json, schema_hint
from jobhunter.models import EvaluationPanel, FinalVerdict, QueryBatch


def test_plain_and_fenced():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Here you go:\n```json\n{"a": [1, 2]}\n```\nBye') == {"a": [1, 2]}


def test_think_tags_prose_and_trailing_commas():
    txt = '<think>maybe {"wrong": true}</think> Sure! {"queries": [{"query": "x",},],} hope it helps'
    assert extract_json(txt) == {"queries": [{"query": "x"}]}


def test_braces_inside_strings():
    assert extract_json('noise {"s": "a } tricky { string"} end') == {"s": "a } tricky { string"}


def test_failure():
    with pytest.raises(JSONExtractionError):
        extract_json("no json at all")


def test_schema_hint_is_compact_and_nested():
    h = schema_hint(QueryBatch)
    assert '"queries": [{' in h and '"query": string' in h
    assert '"decision": "reject" | "maybe" | "interview"' in schema_hint(EvaluationPanel)


def test_probability_normalisation():
    v = FinalVerdict.model_validate({"p_interview": 45, "p_acceptance": "0.2", "p_hire_after_pfe": "n/a"})
    assert v.p_interview == 0.45 and v.p_acceptance == 0.2 and v.p_hire_after_pfe == 0.0
