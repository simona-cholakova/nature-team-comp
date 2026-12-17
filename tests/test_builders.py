"""Each architecture's build(n) describes exactly what its current run() does: checked against
the calls run() makes at every N from 2 to 30 (not only the paper's budgets). No model needed."""
import re

import pytest

from src.architectures import ARCHITECTURES, BUILDERS
from src.common import make_seed
from src.contracts import NUMERIC
from tests.golden_snapshot import fake_model

TEMPLATE = {
    "worker": NUMERIC.worker, "planner": NUMERIC.planner, "critic": NUMERIC.critic,
    "plan_solver": NUMERIC.plan_solver, "duelist": NUMERIC.duelist, "synthesizer": NUMERIC.synthesizer,
    "refiner": NUMERIC.refiner, "manager": NUMERIC.manager,
}

def opening(template: str) -> str:
    """The fixed text a role's prompt starts with, before its first placeholder."""
    return template.split("{")[0]

def budgets_for(arch: str) -> list[int]:
    return [n for n in range(2, 31) if not (arch == "diamond" and n < 3)]

def seed_of(team, node) -> int:
    """The seed the runner will give this node, for run 0 of item "item"."""
    return make_seed(42, 0, team.budget, team.name, "item", *node.seed_key)

def test_every_architecture_has_a_builder():
    assert set(BUILDERS) == set(ARCHITECTURES)

def test_role_openings_tell_the_roles_apart():
    #otherwise the role check below would prove nothing
    openings = [opening(t) for t in TEMPLATE.values()]
    assert all(openings) and len(set(openings)) == len(openings)

@pytest.mark.parametrize("arch", list(BUILDERS))
def test_builder_matches_run(arch):
    for n in budgets_for(arch):
        with fake_model() as log: #every fake reply carries "node-<seed>" of the call that wrote it
            row = ARCHITECTURES[arch]("q", n, "item")
        team = BUILDERS[arch](n)
        by_id = {nd.id: nd for nd in team.nodes}
        seeds = [params["seed"] for _, params in log]
        prompt_by_seed = {params["seed"]: prompt for prompt, params in log}
        where = f"{arch} N={n}"

        assert (team.name, team.budget) == (row["architecture"], row["n"]), where
        assert sorted(seed_of(team, nd) for nd in team.nodes) == sorted(seeds), where #one node per call, same seeds
        assert seed_of(team, team.final) == seeds[-1], where #the final node is the last call
        assert len(team.proposals) == len(row["worker_answers"]), where #the same L

        for nd in team.nodes:
            prompt = prompt_by_seed[seed_of(team, nd)]
            #the node's role is the prompt that call actually got
            if "persona" in nd.params:
                _, directive = NUMERIC.personas[nd.params["persona"] % len(NUMERIC.personas)]
                assert prompt.startswith(directive), f"{where} {nd.id}"
            else:
                assert prompt.startswith(opening(TEMPLATE[nd.role])), f"{where} {nd.id}"
            #and it was shown exactly the reports of its parents, in the order of `reads`
            shown = [int(s) for s in re.findall(r"node-(\d+)", prompt)]
            assert shown == [seed_of(team, by_id[p]) for p in nd.reads], f"{where} {nd.id}"

def test_builders_do_not_call_the_model(calls):
    for build in BUILDERS.values():
        build(30)
    assert calls == []
