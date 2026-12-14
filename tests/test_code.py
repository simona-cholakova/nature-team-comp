"""The code contract: parsing, layout-preserving truncation, execution-based scoring."""
import pytest

from src.architectures import ARCHITECTURES
from src.code_eval import passes, run_program
from src.contracts import CODE
from src.metrics import score
from src.parsing import parse_final_code, truncate_code_report

ITEM = {
    "item_id": "toy-0",
    "gold": None,
    "prompt": 'import math\n\ndef add(a, b):\n    """Return a + b."""\n',
    "entry_point": "add",
    "base_test": "def check(candidate):\n    assert candidate(1, 2) == 3\n",
    "plus_test": "def check(candidate):\n    assert candidate(-1, 1) == 0\n    assert candidate(2, 2) == 4\n",
}
GOOD = "def add(a, b):\n    return a + b\n"
BASE_ONLY = "def add(a, b):\n    return 3\n" #passes the base test, fails HumanEval+

def reply(code: str) -> str:
    return f"CONF: 80\nSOLUTION:\n```python\n{code}```"

def test_parse_final_code():
    assert parse_final_code(reply(GOOD)) == GOOD
    assert parse_final_code("CONF: 80\nSOLUTION:\n```python\n" + GOOD) == GOOD #closing fence cut off
    assert parse_final_code("```\nnot code\n```\n```py\n" + GOOD + "```") == GOOD
    assert parse_final_code("CONF: 80\nI think the answer is 3") is None
    assert parse_final_code("") is None

def test_truncation_keeps_code_layout():
    text = "def f(x):\n    if x:\n        return 1\n    return 2\n"
    assert truncate_code_report(text, 100) == text
    assert truncate_code_report(text, 4) == "def f(x):\n    if x:"

def test_candidate_must_pass_both_suites():
    assert passes(ITEM, GOOD)
    assert not passes(ITEM, BASE_ONLY)
    assert not passes(ITEM, "def add(a, b):\n    return a +\n") #syntax error
    assert not passes(ITEM, None)

def test_prompt_imports_are_available_to_the_candidate():
    assert passes(ITEM, "def add(a, b):\n    return int(math.fsum([a, b]))\n")

def test_runaway_programs_are_stopped():
    assert not run_program("while True:\n    pass\n", timeout=2)
    assert not run_program("x = bytearray(8 * 2**30)\n")

def test_score_by_execution():
    res = score({"final_answer": GOOD, "worker_answers": [BASE_ONLY, None]}, ITEM, CODE)
    assert (res["Y"], res["O"], res["worker_correct"]) == (1, 0, [0, 0]) #a recovery
    res = score({"final_answer": BASE_ONLY, "worker_answers": [BASE_ONLY, GOOD]}, ITEM, CODE)
    assert (res["Y"], res["O"]) == (0, 1) #a transfer loss

def test_code_persona_prompt_matches_the_paper():
    directive = CODE.personas[0][1]
    assert (directive + "\n" + CODE.worker_format).format(question="Q") == (
        "Approach: implement the function FORWARD -- translate the spec directly into code, "
        "handling each requirement in the order it appears in the signature and docstring.\n"
        "Q\nFormat EXACTLY:\nCONF: <0-100>\nSOLUTION:\n```python\n<full function definition here>\n```")

@pytest.mark.parametrize("arch", list(ARCHITECTURES))
def test_every_architecture_runs_under_the_code_contract(arch, monkeypatch):
    import sys
    seen = []
    def fake_llm(prompt, seed=None, max_tokens=None, **kwargs):
        seen.append((prompt, max_tokens))
        return "APPROACH: x\nSTEPS: y" if prompt.startswith("You are PLANNER") else reply(GOOD)
    for name, module in list(sys.modules.items()):
        if name.startswith("src.") and hasattr(module, "call_llm"):
            monkeypatch.setattr(module, "call_llm", fake_llm)
    res = ARCHITECTURES[arch]("Complete add.", 7, "toy-0", contract=CODE)
    assert res["final_answer"] == GOOD and set(res["worker_answers"]) == {GOOD}
    for prompt, max_tokens in seen:
        assert max_tokens == 2048
        assert "FINAL:" not in prompt and "<integer>" not in prompt
    if arch != "single":
        assert "    return a + b" in seen[-1][0] #the manager sees code with its indentation intact
