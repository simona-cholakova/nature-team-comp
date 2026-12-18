"""SingleCallExecutor runs a node as one model call under the contract's token cap and returns
the output with its parsed answer. No model needed."""
import pytest

import src.executors
from src.contracts import NUMERIC
from src.executors import NodeResult, SingleCallExecutor
from tests.golden_snapshot import CONTRACTS, fake_model, fake_reply

@pytest.mark.parametrize("contract_name", list(CONTRACTS))
def test_one_call_with_the_seed_and_the_contracts_token_cap(contract_name):
    contract = CONTRACTS[contract_name]
    with fake_model() as log:
        result = SingleCallExecutor().run("the prompt", 123, contract)
    [(prompt, params)] = log #exactly one call
    assert prompt == "the prompt"
    assert params["seed"] == 123 and params["max_tokens"] == contract.max_tokens #1024, code 2048
    expected = fake_reply("the prompt", 123)
    assert result == NodeResult(output=expected, answer=contract.parse(expected))

def test_one_call_per_node(calls):
    result = SingleCallExecutor().run("the prompt", 123, NUMERIC)
    assert calls == [("the prompt", 123)]
    assert result.answer == "7" #parsed from the canned reply "FINAL: 7 ..."

def test_unreadable_answer_is_none_but_the_output_is_kept(monkeypatch):
    monkeypatch.setattr(src.executors, "call_llm", lambda prompt, **kwargs: "I am not sure.")
    result = SingleCallExecutor().run("p", 1, NUMERIC)
    assert result == NodeResult(output="I am not sure.", answer=None)
