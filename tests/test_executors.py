"""SingleCallExecutor makes exactly the model call the old architectures make for a node,
and returns the output with its parsed answer. No model needed."""
import pytest

import src.executors
from src.architectures import ARCHITECTURES
from src.contracts import NUMERIC
from src.executors import NodeResult, SingleCallExecutor
from tests.golden_snapshot import CONTRACTS, QUESTIONS, fake_model, fake_reply

@pytest.mark.parametrize("contract_name", list(CONTRACTS))
def test_same_call_as_the_old_code(contract_name):
    contract, question = CONTRACTS[contract_name], QUESTIONS[contract_name]
    with fake_model() as old: #a worker call and a manager call
        ARCHITECTURES["star"](question, 2, "item", contract=contract)

    for prompt, params in old:
        with fake_model() as new:
            result = SingleCallExecutor().run(prompt, params["seed"], contract)
        assert new == [(prompt, params)] #one call: same prompt, seed, max_tokens, temperature, top_p
        expected = fake_reply(prompt, params["seed"])
        assert result == NodeResult(output=expected, answer=contract.parse(expected))

def test_one_call_per_node(calls):
    result = SingleCallExecutor().run("the prompt", 123, NUMERIC)
    assert calls == [("the prompt", 123)]
    assert result.answer == "7" #parsed from the canned reply "FINAL: 7 ..."

def test_unreadable_answer_is_none_but_the_output_is_kept(monkeypatch):
    monkeypatch.setattr(src.executors, "call_llm", lambda prompt, **kwargs: "I am not sure.")
    result = SingleCallExecutor().run("p", 1, NUMERIC)
    assert result == NodeResult(output="I am not sure.", answer=None)
