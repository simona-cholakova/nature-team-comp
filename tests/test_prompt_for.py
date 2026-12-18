"""contract.prompt_for builds, for every node of every team, exactly the prompt the old run()
sends: character for character, for every architecture, N from 2 to 30 and every contract.
No model needed."""
import pytest

from src.architectures import ARCHITECTURES, BUILDERS
from src.common import make_seed
from src.contracts import NUMERIC
from src.team import Node
from tests.golden_snapshot import CONTRACTS, QUESTIONS, fake_model, fake_reply

def budgets_for(arch: str) -> list[int]:
    return [n for n in range(2, 31) if not (arch == "diamond" and n < 3)]

@pytest.mark.parametrize("contract_name", list(CONTRACTS))
@pytest.mark.parametrize("arch", list(BUILDERS))
def test_prompt_for_reproduces_run(arch, contract_name):
    contract, question = CONTRACTS[contract_name], QUESTIONS[contract_name]
    for n in budgets_for(arch):
        with fake_model() as log:
            ARCHITECTURES[arch](question, n, "item", contract=contract)
        sent = {params["seed"]: prompt for prompt, params in log} #what the old code sent, by seed

        #walk the team level by level, as the runner will, feeding each node its parents' fake outputs
        team = BUILDERS[arch](n)
        outputs = {}
        for level in team.levels():
            for nd in level:
                seed = make_seed(42, 0, team.budget, team.name, "item", *nd.seed_key)
                prompt = contract.prompt_for(nd, question, [outputs[p] for p in nd.reads])
                assert prompt == sent[seed], f"{arch} N={n} {contract_name} {nd.id}"
                outputs[nd.id] = fake_reply(prompt, seed)

def test_persona_wraps_around_the_list():
    first = Node("a", "worker", stage="generate", params={"persona": 0})
    seventh = Node("b", "worker", stage="generate", params={"persona": len(NUMERIC.personas)})
    assert NUMERIC.prompt_for(first, "q", []) == NUMERIC.prompt_for(seventh, "q", [])

def test_missing_param_names_the_node():
    planner = Node("plan0", "planner", params={"i_one_indexed": 1}) #M and M_minus_one forgotten
    with pytest.raises(ValueError, match="node 'plan0' \\(planner\\) needs the prompt value 'M"):
        NUMERIC.prompt_for(planner, "q", [])

def test_parents_must_match_reads():
    manager = Node("m", "manager", reads=["w0", "w1"], final=True)
    with pytest.raises(ValueError, match="reads 2 node\\(s\\) but got 1 output"):
        NUMERIC.prompt_for(manager, "q", ["only one"])
