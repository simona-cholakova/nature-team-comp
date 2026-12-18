"""Teams as DOT files: every architecture survives build -> DOT -> load, hand-written files load
as expected, and every kind of mistake in a file is rejected with a clear message. No model needed."""
import pytest

from src.architectures import BUILDERS
from src.dot_teams import DotError, load_dot, team_from_dot, team_to_dot
from src.runner import run_team
from src.team import Node, Team, TeamError

#the paper's budgets plus 4, 6 and 11, where tree spends a spare synthesizer and the tournament
#bracket has byes (pydot parses slowly, about 0.2 s a file, so not every N from 2 to 30)
BUDGETS = [2, 3, 4, 5, 6, 7, 10, 11, 15, 20, 30]

def budgets_for(arch: str) -> list[int]:
    return [n for n in BUDGETS if not (arch == "diamond" and n < 3)]

@pytest.mark.parametrize("arch", list(BUILDERS))
def test_every_architecture_round_trips(arch):
    #the proof that DOT can express every team of the paper, with its exact seeds and prompt values
    for n in budgets_for(arch):
        team = BUILDERS[arch](n)
        assert team_from_dot(team_to_dot(team)) == team, f"{arch} N={n}"

HAND_WRITTEN = """
digraph my_team {
    rankdir=LR;                               // drawing only
    node [shape=box];                         // drawing defaults are fine
    w0 [role=worker, stage=generate, color=blue];
    w1 [role=worker, stage=generate];
    subgraph cluster_review {
        label="review";
        merge [role=synthesizer];
    }
    boss [role=manager, final=true];
    w0 -> merge;  w1 -> merge [color=red];
    merge -> boss;
}
"""

def test_a_hand_written_file():
    team = team_from_dot(HAND_WRITTEN)
    assert team == Team("my_team", 4, [
        Node("w0", "worker", stage="generate"),
        Node("w1", "worker", stage="generate"),
        Node("merge", "synthesizer", reads=["w0", "w1"]),
        Node("boss", "manager", reads=["merge"], final=True),
    ], log_roles=["synthesizer"]) #defaults: budget = 4 nodes, seeds from the ids, in-between roles logged

def test_it_runs(calls):
    row = run_team(team_from_dot(HAND_WRITTEN), "q", "item")
    assert len(calls) == 4 and row["architecture"] == "my_team" and row["n"] == 4
    assert len(row["synthesizer_outputs"]) == 1 and row["final_answer"] == "7"

def test_reports_follow_the_order_of_the_edges():
    team = team_from_dot("""digraph t {
        a [role=worker, stage=generate];  b [role=worker, stage=generate];
        m [role=manager, final=true];
        b -> m;  a -> m;
    }""")
    assert team.final.reads == ("b", "a") #b is Report 1

def test_nodes_keep_the_order_of_the_file_across_clusters():
    team = team_from_dot("""digraph t {
        x [role=worker, stage=generate];
        subgraph cluster_q { y [role=worker, stage=generate]; }
        z [role=worker, stage=generate];
        m [role=manager, final=true];
        x -> m;  y -> m;  z -> m;
    }""")
    assert [nd.id for nd in team.proposals] == ["x", "y", "z"] #logged as worker_outputs in this order

@pytest.mark.parametrize("line", ["budget = 6;", "graph [budget=6];"])
def test_budget_in_either_form(line):
    team = team_from_dot(f"digraph t {{ {line} w [role=worker, stage=generate, final=true]; }}")
    assert team.budget == 6

def test_log_roles_can_be_set_or_switched_off():
    text = HAND_WRITTEN.replace("rankdir=LR;", 'log_roles="";')
    assert team_from_dot(text).log_roles == ()

def test_attributes_spread_over_several_lines_are_merged():
    team = team_from_dot("digraph t { w [role=worker]; w [stage=generate, final=true]; }")
    assert team.final == Node("w", "worker", stage="generate", final=True)

def test_names_that_need_quotes_round_trip():
    team = Team("my team", 2, [Node("my worker", "worker", stage="generate"),
                                Node("the \"boss\"", "manager", reads=["my worker"], final=True)])
    assert team_from_dot(team_to_dot(team)) == team

def test_an_unnamed_file_takes_the_file_name(tmp_path):
    path = tmp_path / "solo.dot"
    path.write_text("digraph { w [role=worker, stage=generate, final=true]; }")
    assert load_dot(path).name == "solo"

BROKEN = {
    "curly quotes from a chat": (
        'digraph t {\n  w [role=“worker”];\n}', "line 2 has curly quotes"),
    "not DOT at all": (
        "digraph t { w -> }", "is not valid DOT"),
    "undirected graph": (
        "graph t { w -- m }", "must be a `digraph`"),
    "two graphs in one file": (
        "digraph a { w } digraph b { m }", "holds 2 graphs"),
    "typo in an attribute name": (
        "digraph t { w [role=worker, stgae=generate, final=true]; }",
        "node 'w': unknown attribute 'stgae' (did you mean 'stage'?)"),
    "role given as a default": (
        "digraph t { node [role=worker]; w [stage=generate, final=true]; }",
        "`node [...]` defaults (set role/stage/final on each node, not as defaults): unknown attribute 'role'"),
    "typo in an edge": (
        "digraph t { w [role=worker, stage=generate]; m [role=manager, final=true]; w -> manger; }",
        "node 'manger' appears only in an edge"),
    "a node without a role": (
        "digraph t { w [stage=generate, final=true]; }", "node 'w' has no role"),
    "final that is not true/false": (
        "digraph t { w [role=worker, stage=generate, final=yes]; }", "final must be true or false, not 'yes'"),
    "budget that is not a number": (
        "digraph t { budget=lots; w [role=worker, stage=generate, final=true]; }", "budget must be a whole number"),
    "edge to a group": (
        "digraph t { w [role=worker, stage=generate]; w -> {a b}; }", "an edge to a group"),
    "edge with a port": (
        "digraph t { w [role=worker, stage=generate]; m [role=manager, final=true]; w:out -> m; }",
        "ports like `w:out -> m`"),
    "conditional edge (later step)": (
        'digraph t { w [role=worker, stage=generate]; m [role=manager, final=true]; w -> m [condition="x"]; }',
        "conditional edges are not supported yet"),
    "unknown attribute on the graph": (
        "digraph t { buget=3; w [role=worker, stage=generate, final=true]; }",
        "the graph: unknown attribute 'buget' (did you mean 'budget'?)"),
    #the team itself is checked by Team, with the same messages as for any team
    "unknown role": (
        "digraph t { w [role=worker, stage=generate]; m [role=manger, final=true]; w -> m; }",
        "unknown role 'manger'"),
    "a cycle": (
        "digraph t { w [role=worker, stage=generate]; a [role=refiner]; b [role=refiner];"
        " m [role=manager, final=true]; w -> a; b -> a; a -> b; b -> m; }",
        "in or behind a cycle"),
}

@pytest.mark.parametrize("text,message", BROKEN.values(), ids=BROKEN.keys())
def test_broken_files_are_rejected(text, message):
    with pytest.raises(TeamError) as err: #DotError is a TeamError, so one except catches both
        team_from_dot(text)
    assert message in str(err.value)

def test_every_problem_in_a_file_is_listed_at_once():
    with pytest.raises(DotError) as err:
        team_from_dot("digraph t { w [role=worker, stgae=generate, final=maybe]; w -> ghost; }")
    text = str(err.value)
    assert "'stgae'" in text and "final must be true or false" in text and "'ghost' appears only in an edge" in text
