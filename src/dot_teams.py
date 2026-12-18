#teams as Graphviz DOT files: load a .dot file into a Team, and write any Team back out as DOT.
#
#    digraph my_team {
#        budget = 4;                                  //optional: the N; default = number of nodes
#        w0 [role=worker, stage=generate];            //a proposal (counts for coverage O)
#        w1 [role=worker, stage=generate];
#        merge [role=synthesizer];
#        boss [role=manager, final=true];             //its answer is the team's answer (Y)
#        w0 -> merge;  w1 -> merge;                   //merge reads w0 then w1 (Report 1, Report 2)
#        merge -> boss;
#    }
#
#Node attributes: role (required), stage, final, seed_key, and prompt values a role needs
#(persona, i_one_indexed, M, M_minus_one, round). Graph attributes: budget, log_roles.
#Graphviz drawing attributes (label, color, shape, ...) are allowed everywhere and ignored.
#Anything else is an error, so a typo like `stgae=generate` cannot be silently ignored.

import contextlib
import difflib
import io
import re
from pathlib import Path

import pydot
from pydot import core as _gv

from src.team import Node, Team, TeamError

NODE_FIELDS = {"role", "stage", "final", "seed_key"}
PARAMS = {"persona", "round", "i_one_indexed", "M", "M_minus_one"} #values prompt_for and the runner use
GRAPH_FIELDS = {"budget", "log_roles"}

#Graphviz's own attributes, as listed by pydot: only drawing, the harness ignores them
DRAWING = {
    "node": set(_gv.NODE_ATTRIBUTES),
    "edge": set(_gv.EDGE_ATTRIBUTES),
    "graph": set(_gv.GRAPH_ATTRIBUTES) | set(_gv.CLUSTER_ATTRIBUTES),
}

LATER = {"condition": "conditional edges are not supported yet (planned: step 16)"}

_CURLY = "“”‘’„«»"
_PLAIN_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|-?(?:\.\d+|\d+(?:\.\d*)?)")
_INT = re.compile(r"-?\d+")

class DotError(TeamError):
    """The DOT file cannot be read as a team."""

def load_dot(path: str | Path) -> Team:
    """Read a .dot file into a Team. An unnamed graph takes the file's name."""
    path = Path(path)
    return team_from_dot(path.read_text(), source=str(path), default_name=path.stem)

def team_from_dot(text: str, source: str = "<dot>", default_name: str = "dot_team") -> Team:
    """Turn DOT text into a Team, or raise DotError (file problems) / TeamError (team problems)."""
    graph = _parse(text, source)
    errors = []
    graph_attrs = dict(graph.get_attributes())
    attrs: dict[str, dict] = {}   #node id -> its harness attributes, merged over its statements
    order: list[str] = []         #node ids by first appearance in the file
    declared: set[str] = set()    #node ids that have a statement of their own, not only edges
    edges: list[tuple[str, str]] = []

    def seen(node_id: str) -> None:
        if node_id not in attrs:
            attrs[node_id] = {}
            order.append(node_id)

    def walk(block, top: bool) -> None:
        for kind, obj in _statements(block):
            if kind == "subgraph":
                _check(obj.get_attributes(), set(), DRAWING["graph"], f"cluster {_unquote(obj.get_name())!r}", errors)
                walk(obj, top=False)
            elif kind == "edge":
                ends = [obj.get_source(), obj.get_destination()]
                if not all(isinstance(end, str) for end in ends):
                    errors.append("an edge to a group like `a -> {b c}` is not supported: write one edge per node")
                    continue
                if any(":" in end and not end.startswith('"') for end in ends):
                    errors.append(f"ports like `{ends[0]} -> {ends[1]}` are not supported: connect the nodes themselves")
                    continue
                src, dst = (_unquote(end) for end in ends)
                _check(obj.get_attributes(), set(), DRAWING["edge"], f"edge {src} -> {dst}", errors)
                seen(src)
                seen(dst)
                edges.append((src, dst))
            elif obj.get_name() in ("graph", "node", "edge"): #`graph [...]`, `node [...]`, `edge [...]` statements
                name = obj.get_name()
                if name == "graph" and top:
                    graph_attrs.update(obj.get_attributes())
                else:
                    hint = " (set role/stage/final on each node, not as defaults)" if name == "node" else ""
                    _check(obj.get_attributes(), set(), DRAWING[name], f"`{name} [...]` defaults{hint}", errors)
            else:
                node_id = _unquote(obj.get_name())
                found = {k: _unquote(v) for k, v in obj.get_attributes().items()}
                _check(found, NODE_FIELDS | PARAMS, DRAWING["node"], f"node {node_id!r}", errors)
                seen(node_id)
                declared.add(node_id)
                attrs[node_id].update({k: v for k, v in found.items() if k in NODE_FIELDS | PARAMS})

    walk(graph, top=True)
    graph_attrs = {k: _unquote(v) for k, v in graph_attrs.items()}
    _check(graph_attrs, GRAPH_FIELDS, DRAWING["graph"], "the graph", errors)

    reads: dict[str, list[str]] = {node_id: [] for node_id in order}
    for src, dst in edges:
        reads[dst].append(src)

    nodes = []
    for node_id in order:
        a = attrs[node_id]
        if "role" not in a:
            if node_id in declared:
                errors.append(f"node {node_id!r} has no role")
            else:
                errors.append(f"node {node_id!r} appears only in an edge: is the name a typo, or is its line missing?")
            continue
        final = a.get("final", "false").lower()
        if final not in ("true", "false"):
            errors.append(f"node {node_id!r}: final must be true or false, not {a['final']!r}")
        seed_key = tuple(_number(p) for p in a["seed_key"].split("|")) if "seed_key" in a else ()
        params = {k: _number(v) for k, v in a.items() if k in PARAMS}
        nodes.append(Node(node_id, a["role"], reads=reads[node_id], stage=a.get("stage", "transform"),
                          final=final == "true", params=params, seed_key=seed_key))

    budget = graph_attrs.get("budget", str(len(order)))
    if not _INT.fullmatch(budget):
        errors.append(f"budget must be a whole number, not {budget!r}")
    if errors:
        raise DotError(f"{source} cannot be read as a team:\n  - " + "\n  - ".join(errors))

    if "log_roles" in graph_attrs:
        log_roles = [r.strip() for r in graph_attrs["log_roles"].split(",") if r.strip()]
    else:
        log_roles = default_log_roles(nodes)
    name = _unquote(graph.get_name() or "") or default_name
    return Team(name, int(budget), nodes, log_roles=log_roles)

def default_log_roles(nodes) -> list[str]:
    """Without a log_roles line, every role in between the proposals and the final node gets its
       own list in the result row (synthesizer -> synthesizer_outputs), in order of appearance."""
    roles = []
    for nd in nodes:
        if nd.stage != "generate" and not nd.final and nd.role != "worker" and nd.role not in roles:
            roles.append(nd.role)
    return roles

def team_to_dot(team: Team) -> str:
    """Write a team as DOT text that team_from_dot reads back into the same team."""
    lines = [f"digraph {_id(team.name)} {{", f"    budget={team.budget};"]
    if list(team.log_roles) != default_log_roles(team.nodes):
        lines.append(f"    log_roles={_id(','.join(team.log_roles))};")
    for nd in team.nodes:
        fields = [f"role={_id(nd.role)}"]
        if nd.stage != "transform":
            fields.append(f"stage={_id(nd.stage)}")
        if nd.final:
            fields.append("final=true")
        fields += [f"{k}={_id(str(v))}" for k, v in nd.params.items()]
        if nd.seed_key != (nd.id,):
            if any("|" in str(p) for p in nd.seed_key):
                raise ValueError(f"node {nd.id!r}: a seed_key part containing '|' cannot be written to DOT")
            fields.append(f"seed_key={_id('|'.join(str(p) for p in nd.seed_key))}")
        lines.append(f"    {_id(nd.id)} [{', '.join(fields)}];")
    for nd in team.nodes:
        for parent in nd.reads: #in reads order, so the reports keep their order when read back
            lines.append(f"    {_id(parent)} -> {_id(nd.id)};")
    lines.append("}")
    return "\n".join(lines) + "\n"

def _parse(text: str, source: str):
    """pydot's graph for this text. pydot prints syntax errors instead of raising them,
       so its output is captured and turned into an error."""
    for line_no, line in enumerate(text.splitlines(), 1):
        if any(ch in line for ch in _CURLY):
            raise DotError(f"{source} line {line_no} has curly quotes (“ ” or ‘ ’): DOT needs straight "
                           f"quotes (\" and '). This happens when text is copied from a chat or a document.")
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
        graphs = pydot.graph_from_dot_data(text)
    if not graphs:
        raise DotError(f"{source} is not valid DOT:\n{printed.getvalue().strip()}")
    if len(graphs) > 1:
        raise DotError(f"{source} holds {len(graphs)} graphs: put one team per file")
    graph = graphs[0]
    if graph.get_type() != "digraph":
        raise DotError(f"{source} must be a `digraph` with `->` edges: an edge says who reads whom")
    return graph

def _statements(block) -> list[tuple[str, object]]:
    """The statements of a graph or cluster in file order. pydot numbers each block on its own,
       so clusters are walked where they appear."""
    items = [(nd.obj_dict["sequence"], "node", nd) for nd in block.get_nodes()]
    items += [(e.obj_dict["sequence"], "edge", e) for e in block.get_edges()]
    items += [(sg.obj_dict["sequence"], "subgraph", sg) for sg in block.get_subgraphs()]
    return [(kind, obj) for _, kind, obj in sorted(items, key=lambda item: item[0])]

def _check(found: dict, ours: set, drawing: set, where: str, errors: list) -> None:
    """Record every attribute that is neither one of ours for this place nor a Graphviz drawing one."""
    for name in found:
        if name in ours or name in drawing:
            continue
        if name in LATER:
            errors.append(f"{where}: {LATER[name]}")
            continue
        close = difflib.get_close_matches(name, ours, n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        errors.append(f"{where}: unknown attribute {name!r}{hint}")

def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] == '"':
        return text[1:-1].replace('\\"', '"')
    return text

def _id(text: str) -> str:
    """A DOT identifier: as is when it is a plain name or number, otherwise quoted."""
    if _PLAIN_ID.fullmatch(text):
        return text
    return '"' + text.replace('"', '\\"') + '"'

def _number(text: str):
    return int(text) if _INT.fullmatch(text) else text

if __name__ == "__main__":
    #print any architecture as DOT, e.g.  python -m src.dot_teams tree 10 > tree10.dot
    import sys
    from src.architectures import BUILDERS
    print(team_to_dot(BUILDERS[sys.argv[1]](int(sys.argv[2]))), end="")
