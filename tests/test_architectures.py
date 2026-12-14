"""Node compositions checked against the paper (Sec. 3.1, Appendix A, Table S1). No model needed."""
import math
import re

import pytest

from src.architectures import ARCHITECTURES
from src.prompts import PERSONAS_NUMERIC

BUDGETS = [2, 3, 5, 7, 10, 15, 20, 30]
TEAMS = [a for a in ARCHITECTURES if a != "single"]

def n_reports(prompt: str) -> int:
    """How many labeled parent reports a prompt contains."""
    return len(re.findall(r"^Report \d+:", prompt, flags=re.M))

def budgets_for(arch: str) -> list[int]:
    return [n for n in BUDGETS if not (arch == "diamond" and n < 3)]

@pytest.mark.parametrize("arch", [a for a in TEAMS if a != "tournament"])
def test_uses_exactly_the_requested_calls(arch, calls):
    for n in budgets_for(arch):
        calls.clear()
        ARCHITECTURES[arch]("q", n, "item")
        assert len(calls) == n, f"{arch} N={n}"

@pytest.mark.parametrize("arch", TEAMS)
def test_seeds_are_unique_within_a_trial(arch, calls):
    ARCHITECTURES[arch]("q", 30, "item")
    seeds = [seed for _, seed in calls]
    assert len(set(seeds)) == len(seeds)

@pytest.mark.parametrize("arch,expected", [
    ("star", lambda n: n - 1),
    ("persona_star", lambda n: n - 1),
    ("proposer_critic", lambda n: math.ceil((n - 1) / 2)),
    ("chain", lambda n: 1),
    ("cascading_chain", lambda n: 1),
    ("diamond", lambda n: n - max(1, n // 5) - 1),
])
def test_first_tier_size(arch, expected, calls):
    for n in budgets_for(arch):
        res = ARCHITECTURES[arch]("q", n, "item")
        assert len(res["worker_answers"]) == expected(n), f"{arch} N={n}"

#Table S1: (actual calls, L, reports the manager reads) at requested N = 30
TABLE_S1 = {
    "star": (30, 29, 29),
    "persona_star": (30, 29, 29),
    "proposer_critic": (30, 15, 15),
    "tree": (30, 22, 8),
    "chain": (30, 1, 29),
    "cascading_chain": (30, 1, 29),
    "diamond": (30, 23, 23),
    "tournament": pytest.param(
        "tournament", (29, 15, 2),
        marks=pytest.mark.xfail(strict=True, reason="paper relabels the final duelist as manager "
                                "(29 calls, manager reads 2 finalists); we add a separate manager"),
    ),
}

@pytest.mark.parametrize("arch,expected", [
    v if arch == "tournament" else (arch, v) for arch, v in TABLE_S1.items()
])
def test_table_s1_composition_at_30(arch, expected, calls):
    res = ARCHITECTURES[arch]("q", 30, "item")
    manager_prompt = calls[-1][0] #the manager is always the last call
    assert (len(calls), len(res["worker_answers"]), n_reports(manager_prompt)) == expected

def test_diamond_starts_at_three(calls):
    with pytest.raises(AssertionError):
        ARCHITECTURES["diamond"]("q", 2, "item")

def test_diamond_planners_and_balanced_solvers(calls):
    res = ARCHITECTURES["diamond"]("q", 30, "item")
    assert len(res["planner_outputs"]) == 6
    solver_prompts = [p for p, _ in calls if p.startswith("A planner has proposed")]
    assert all(n_reports(p) == 1 for p in solver_prompts) #one plan per solver

def test_persona_star_has_all_six_personas_from_seven(calls):
    ARCHITECTURES["persona_star"]("q", 7, "item")
    for _, directive in PERSONAS_NUMERIC:
        assert sum(p.startswith(directive) for p, _ in calls) == 1

def test_refiner_windows(calls):
    for arch, window in [("chain", 1), ("cascading_chain", 5)]:
        calls.clear()
        ARCHITECTURES[arch]("q", 30, "item")
        seen = [n_reports(p) for p, _ in calls[1:-1]] #refiners sit between the worker and the manager
        assert len(seen) == 28
        assert seen == [min(i + 1, window) for i in range(28)]

def test_proposer_critic_free_proposal_reaches_manager(calls):
    res = ARCHITECTURES["proposer_critic"]("q", 30, "item")
    assert len(res["critic_outputs"]) == 14

def test_final_answer_is_the_managers(calls):
    for arch in TEAMS:
        assert ARCHITECTURES[arch]("q", 5, "item")["final_answer"] == "7"
