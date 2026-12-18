"""run_team(build(n)) does exactly what the old run() does: the same model calls and the same
result row, for every architecture, N from 2 to 30 and every contract. No model needed."""
import pytest

from src.architectures import ARCHITECTURES, BUILDERS
from src.executors import NodeResult
from src.runner import run_team
from src.team import Node, Team
from tests.golden_snapshot import CONTRACTS, QUESTIONS, fake_model

#not the defaults, so a runner that dropped any of them from the seeds would fail
RUN_ID, BASE_SEED, ITEM_ID = 1, 7, "item-x"

def budgets_for(arch: str) -> list[int]:
    return [n for n in range(2, 31) if not (arch == "diamond" and n < 3)]

def by_seed(log: list) -> list:
    return sorted(log, key=lambda call: call[1]["seed"])

@pytest.mark.parametrize("contract_name", list(CONTRACTS))
@pytest.mark.parametrize("arch", list(BUILDERS))
def test_run_team_reproduces_run(arch, contract_name):
    contract, question = CONTRACTS[contract_name], QUESTIONS[contract_name]
    for n in budgets_for(arch):
        with fake_model() as old_calls:
            old_row = ARCHITECTURES[arch](question, n, ITEM_ID, RUN_ID, base_seed=BASE_SEED, contract=contract)
        with fake_model() as new_calls:
            new_row = run_team(BUILDERS[arch](n), question, ITEM_ID, RUN_ID, base_seed=BASE_SEED, contract=contract)
        where = f"{arch} N={n} {contract_name}"
        #every call identical: prompt, seed, max_tokens, temperature, top_p
        assert by_seed(new_calls) == by_seed(old_calls), where
        assert new_row == old_row, where #the same keys and values

def test_a_team_no_architecture_has(calls):
    #two workers merged by a synthesizer, then checked by a critic: a shape a DOT file could describe
    team = Team("custom", 4, [
        Node("a", "worker", stage="generate"), Node("b", "worker", stage="generate"),
        Node("merge", "synthesizer", reads=["a", "b"]),
        Node("check", "critic", reads=["merge"], final=True),
    ], log_roles=["synthesizer"])
    row = run_team(team, "q", "item")
    assert len(calls) == 4
    assert row["architecture"] == "custom" and row["n"] == 4
    assert len(row["worker_outputs"]) == 2 and len(row["synthesizer_outputs"]) == 1
    assert row["final_answer"] == "7"

def test_any_executor_can_run_the_nodes(calls):
    class Echo:
        """Answers every node with its own seed, without any model."""
        def __init__(self):
            self.seen = []
        def run(self, prompt, seed, contract):
            self.seen.append(seed)
            return NodeResult(output=f"FINAL: {seed % 50}", answer=str(seed % 50))

    echo = Echo()
    row = run_team(BUILDERS["star"](5), "q", "item", executor=echo)
    assert calls == [] #the model was never called
    assert len(echo.seen) == 5
    assert row["final_answer"] == str(echo.seen[-1] % 50) #the manager runs last
