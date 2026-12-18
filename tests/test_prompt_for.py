"""contract.prompt_for: the edge cases. That it builds every architecture's prompts exactly as
before the refactor is checked by tests/test_golden.py. No model needed."""
import pytest

from src.contracts import NUMERIC
from src.team import Node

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
