"""Every architecture runs under both QA output contracts. No model needed."""
import pytest

from src.architectures import ARCHITECTURES
from src.contracts import MCQ, NUMERIC
from src.parsing import parse_final_mcq

QUESTION = "Which gas do plants absorb?\nA) Oxygen\nB) Carbon dioxide\nC) Nitrogen\nD) Helium"

@pytest.mark.parametrize("text,expected", [
    ("FINAL: B\nCONF: 80", "B"),
    ("FINAL: (c)", "C"),
    ("FINAL: <D>", "D"),
    ("thinking...\nFINAL:A) Oxygen", "A"),
    ("FINAL: E", None),
    ("FINAL: Deuterium", None), #a word, not an option letter
    ("no answer", None),
])
def test_parse_final_mcq(text, expected):
    assert parse_final_mcq(text) == expected

def test_mcq_worker_matches_the_paper():
    assert MCQ.worker == (
        "Answer the multiple-choice question. Be concise.\n"
        "Question: {question}\n"
        "Format EXACTLY (answer and confidence FIRST, then reasoning):\n"
        "FINAL: <A, B, C, or D>\n"
        "CONF: <0-100>\n"
        "RATIONALE: <brief reasoning, max 4 lines>")

def test_no_numeric_wording_left_in_mcq_templates():
    templates = [MCQ.worker, MCQ.critic, MCQ.synthesizer, MCQ.refiner, MCQ.duelist,
                 MCQ.duelist_bye, MCQ.planner, MCQ.plan_solver, MCQ.manager]
    templates += [directive for _, directive in MCQ.personas]
    for t in templates:
        assert "<integer>" not in t and "math problem" not in t

@pytest.mark.parametrize("arch", list(ARCHITECTURES))
def test_every_architecture_uses_only_the_given_contract(arch, calls, monkeypatch):
    #canned reply "FINAL: 7" is not a letter, so every MCQ parse must come back None
    res = ARCHITECTURES[arch](QUESTION, 7, "item", contract=MCQ)
    assert res["final_answer"] is None and set(res["worker_answers"]) == {None}
    for prompt, _ in calls:
        assert "<integer>" not in prompt and "math problem" not in prompt
        assert "B) Carbon dioxide" in prompt #every node sees the options
    assert ARCHITECTURES[arch]("q", 7, "item", contract=NUMERIC)["final_answer"] == "7"
