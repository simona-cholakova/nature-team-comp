"""The runner on any team: every node runs once with its own seed, sees exactly its parents'
outputs in order, and the final node comes last. No model needed. (That the architectures still
behave exactly as before the refactor is checked by tests/test_golden.py.)"""
import re

import pytest

from src.architectures import BUILDERS
from src.common import make_seed
from src.executors import NodeResult
from src.runner import run_team
from src.team import Node, Team
from tests.golden_snapshot import fake_model

#not the defaults, so a runner that dropped any of them from the seeds would fail
RUN_ID, BASE_SEED, ITEM_ID = 1, 7, "item-x"

def budgets_for(arch: str) -> list[int]:
    return [n for n in range(2, 31) if not (arch == "diamond" and n < 3)]

@pytest.mark.parametrize("arch", list(BUILDERS))
def test_every_node_sees_exactly_its_parents(arch):
    for n in budgets_for(arch):
        team = BUILDERS[arch](n)
        with fake_model() as log: #every fake reply carries "node-<seed>" of the call that wrote it
            row = run_team(team, "q", ITEM_ID, RUN_ID, base_seed=BASE_SEED)
        seed = {nd.id: make_seed(BASE_SEED, RUN_ID, team.budget, team.name, ITEM_ID, *nd.seed_key)
                for nd in team.nodes}
        prompt_by_seed = {params["seed"]: prompt for prompt, params in log}
        where = f"{arch} N={n}"

        assert len(log) == len(team.nodes), where #one call per node
        assert sorted(prompt_by_seed) == sorted(seed.values()), where #each with its own seed
        assert log[-1][1]["seed"] == seed[team.final.id], where #the final node runs last
        assert len(row["worker_answers"]) == len(team.proposals), where
        for nd in team.nodes:
            shown = [int(s) for s in re.findall(r"node-(\d+)", prompt_by_seed[seed[nd.id]])]
            assert shown == [seed[p] for p in nd.reads], f"{where} {nd.id}" #its parents, in order

def test_builders_do_not_call_the_model(calls):
    for build in BUILDERS.values():
        build(30)
    assert calls == []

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
