"""The Team data model: what a valid team looks like and that every broken one is rejected
before any model call. No model needed."""
import pytest

from src.team import Node, Team, TeamError

def star(n_workers=2, **manager):
    """Star as data: workers feed one final manager. Keyword arguments override the manager's fields."""
    workers = [Node(f"w{i}", "worker", stage="generate", seed_key=("worker", i)) for i in range(n_workers)]
    fields = dict(role="manager", reads=[w.id for w in workers], final=True, seed_key=("manager", 0)) | manager
    return workers + [Node("m", **fields)]

def test_star_is_valid():
    team = Team("star", 3, star())
    assert [[nd.id for nd in level] for level in team.levels()] == [["w0", "w1"], ["m"]]
    assert team.final.id == "m"
    assert [nd.id for nd in team.proposals] == ["w0", "w1"]

def test_single_worker_is_both_proposal_and_final():
    team = Team("single", 1, [Node("w0", "worker", stage="generate", final=True, seed_key=("worker", 0))])
    assert team.final is team.proposals[0]

def test_reads_become_a_tuple_and_seed_key_defaults_to_the_id():
    nd = Node("x", "manager", reads=["a", "b"])
    assert nd.reads == ("a", "b")
    assert nd.seed_key == ("x",)

def test_nodes_cannot_be_changed_after_creation():
    nd = Node("x", "worker")
    with pytest.raises(AttributeError):
        nd.role = "manager"

def test_budget_may_exceed_the_nodes():
    #tournament at N=5 uses only 4 calls, but its seeds still say N=5
    assert Team("tournament", 5, star()).budget == 5

def test_levels_follow_the_deepest_parent():
    #diamond-shaped: two planners, three solvers, a manager; a chain inside it gets its own levels
    nodes = [
        Node("p0", "planner"), Node("p1", "planner"),
        Node("s0", "plan_solver", reads=["p0"], stage="generate"),
        Node("s1", "plan_solver", reads=["p1"], stage="generate"),
        Node("s2", "plan_solver", reads=["p0"], stage="generate"),
        Node("r0", "refiner", reads=["s2"]),
        Node("m", "manager", reads=["s0", "s1", "r0"], final=True),
    ]
    levels = Team("diamond", 7, nodes).levels()
    assert [[nd.id for nd in level] for level in levels] == [["p0", "p1"], ["s0", "s1", "s2"], ["r0"], ["m"]]

def test_a_chain_runs_one_node_per_level():
    nodes = [Node("w", "worker", stage="generate"), Node("r0", "refiner", reads=["w"]),
             Node("r1", "refiner", reads=["r0"]), Node("m", "manager", reads=["w", "r0", "r1"], final=True)]
    assert [len(level) for level in Team("chain", 4, nodes).levels()] == [1, 1, 1, 1]

BROKEN = {
    "too many nodes for the budget": (
        lambda: star(3), 3, "4 nodes exceed the budget N=3"),
    "duplicate id": (
        lambda: star() + [Node("w0", "worker", stage="generate", seed_key=("worker", 9))], 9,
        "node id 'w0' is used more than once"),
    "reads a missing node (typo in an edge)": (
        lambda: star(reads=["w0", "w2"]), 3, "reads 'w2', which is not a node"),
    "reads itself": (
        lambda: star(reads=["w0", "w1", "m"]), 3, "node 'm' reads itself"),
    "reads the same parent twice": (
        lambda: star(reads=["w0", "w1", "w0"]), 3, "reads 'w0' more than once"),
    "unknown role (typo)": (
        lambda: star(role="manger"), 3, "unknown role 'manger'"),
    "unknown stage": (
        lambda: star(stage="judge"), 3, "unknown stage 'judge'"),
    "a worker cannot read reports": (
        lambda: star(reads=["w0", "w1", "w2"]) + [Node("w2", "worker", reads=["w0"], stage="generate")], 9,
        "a worker reads 0 report(s), this one reads 1"),
    "a critic reads exactly one proposal": (
        lambda: star(role="critic"), 3, "a critic reads 1 report(s), this one reads 2"),
    "a duelist reads a pair": (
        lambda: star(n_workers=1, role="duelist"), 2, "a duelist reads 2 report(s), this one reads 1"),
    "a manager needs a report": (
        lambda: [Node("m", "manager", stage="generate", final=True)], 1,
        "a manager reads at least 1 report(s), this one reads 0"),
    "no final node": (
        lambda: star(final=False), 3, "exactly one node must be final, found 0"),
    "two final nodes": (
        lambda: [Node("w0", "worker", stage="generate", final=True),
                 Node("w1", "worker", stage="generate", final=True)], 2,
        "exactly one node must be final, found 2: ['w0', 'w1']"),
    "no proposals": (
        lambda: [Node("p", "planner"), Node("m", "manager", reads=["p"], final=True)], 2,
        "no node has stage=generate"),
    "a node nobody reads (forgotten edge)": (
        lambda: star() + [Node("w2", "worker", stage="generate")], 9, "node 'w2' is never read and is not final"),
    "two nodes share a seed": (
        lambda: star(seed_key=("worker", 0)), 3,
        "seed key ('worker', 0) is used by more than one node"),
    "a DOT keyword as id": (
        lambda: [Node("node", "worker", stage="generate", final=True)], 1, "'node' is a reserved word in DOT"),
    "a cycle": (
        lambda: [Node("w", "worker", stage="generate"),
                 Node("r1", "refiner", reads=["w", "r2"]), Node("r2", "refiner", reads=["r1"]),
                 Node("m", "manager", reads=["r2"], final=True)], 4,
        "in or behind a cycle: r1, r2, m"),
}

@pytest.mark.parametrize("make_nodes,budget,message", BROKEN.values(), ids=BROKEN.keys())
def test_broken_teams_are_rejected(make_nodes, budget, message):
    with pytest.raises(TeamError) as err:
        Team("t", budget, make_nodes())
    assert message in str(err.value)

@pytest.mark.parametrize("role", ["critique", "worker"])
def test_log_roles_must_be_known_and_not_worker(role):
    with pytest.raises(TeamError, match=f"log role '{role}' must be a role other than worker"):
        Team("t", 3, star(), log_roles=[role])

def test_empty_team_is_rejected():
    with pytest.raises(TeamError, match="has no nodes"):
        Team("t", 3, [])

def test_every_problem_is_reported_at_once():
    with pytest.raises(TeamError) as err:
        Team("t", 3, star(role="manger", final=False))
    text = str(err.value)
    assert "unknown role 'manger'" in text and "exactly one node must be final" in text
