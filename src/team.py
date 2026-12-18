#a team as data: nodes (one model call each) wired by who reads whom.
#Builders (one per architecture) and, later, DOT files produce a Team; one runner executes any Team.
#A Team is checked when it is created, so a broken one never reaches the model.

from dataclasses import dataclass, field

#how many parent reports each role takes, as (min, max); None means no upper limit.
#The limits follow the role prompts in src/prompts.py
ROLES = {
    "worker":      (0, 0),     #answers the question on its own
    "planner":     (0, 0),     #describes a method and never answers
    "critic":      (1, 1),     #critiques exactly one proposal (the {proposal} slot)
    "plan_solver": (1, 1),     #solves by following one plan
    "duelist":     (2, 2),     #judges a pair ("If both agree, verify")
    "synthesizer": (1, None),  #merges a group of reports
    "refiner":     (1, None),  #improves on the most recent reports
    "manager":     (1, None),  #reads every report it is given and answers
}

#generate = a first-tier proposal, counted for coverage O; transform = everything after
STAGES = ("generate", "transform")

#words with a meaning in the DOT language, which cannot name a node in a .dot file
_DOT_KEYWORDS = {"node", "edge", "graph", "digraph", "subgraph", "strict"}

class TeamError(ValueError):
    """The team cannot run. Raised before any model call."""

@dataclass(frozen=True)
class Node:
    """One model call in a team."""
    id: str
    role: str
    reads: tuple[str, ...] = ()   #parents, in the order their reports are shown (Report 1, Report 2, ...)
    stage: str = "transform"
    final: bool = False           #this node's answer is the team's answer
    params: dict = field(default_factory=dict) #extra prompt values, e.g. {"persona": 2}
    seed_key: tuple = ()          #seed parts after the team's own, e.g. ("worker", 0); empty means (id,)

    def __post_init__(self):
        object.__setattr__(self, "reads", tuple(self.reads))
        object.__setattr__(self, "seed_key", tuple(self.seed_key) or (self.id,))

@dataclass(frozen=True)
class Team:
    """A whole architecture at one budget."""
    name: str                #logged as the row's "architecture" and part of every seed
    budget: int              #the requested N: logged as the row's "n" and part of every seed
    nodes: tuple[Node, ...]  #in a fixed order: proposals are logged in this order
    log_roles: tuple[str, ...] = () #roles whose outputs get their own list in the result row
                                    #(critic -> critic_outputs), kept even when this N has none

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "log_roles", tuple(self.log_roles))
        self.validate()

    @property
    def final(self) -> Node:
        """The node whose answer is the team's answer (Y)."""
        return next(nd for nd in self.nodes if nd.final)

    @property
    def proposals(self) -> list[Node]:
        """The generate-stage nodes, whose answers decide coverage (O)."""
        return [nd for nd in self.nodes if nd.stage == "generate"]

    def levels(self) -> list[list[Node]]:
        """Group the nodes into rounds that can run in parallel: a node's level is one
           more than its deepest parent's. Within a level, nodes keep the team order."""
        depth = {}
        remaining = list(self.nodes)
        while remaining:
            ready = [nd for nd in remaining if all(p in depth for p in nd.reads)]
            if not ready:
                raise TeamError("these nodes are in or behind a cycle: " + ", ".join(nd.id for nd in remaining))
            for nd in ready:
                depth[nd.id] = 1 + max((depth[p] for p in nd.reads), default=-1)
            remaining = [nd for nd in remaining if nd.id not in depth]
        levels = [[] for _ in range(max(depth.values()) + 1)]
        for nd in self.nodes:
            levels[depth[nd.id]].append(nd)
        return levels

    def validate(self) -> None:
        """Raise TeamError listing every problem at once."""
        if not self.nodes:
            raise TeamError(f"team {self.name!r} has no nodes")
        errors = []
        ids = [nd.id for nd in self.nodes]
        known = set(ids)

        if len(self.nodes) > self.budget:
            errors.append(f"{len(self.nodes)} nodes exceed the budget N={self.budget}")
        for dup in sorted({i for i in ids if ids.count(i) > 1}):
            errors.append(f"node id {dup!r} is used more than once")

        for nd in self.nodes:
            where = f"node {nd.id!r}"
            if not isinstance(nd.id, str) or not nd.id.strip():
                errors.append(f"{where}: the id must be a non-empty string")
            elif nd.id.lower() in _DOT_KEYWORDS:
                errors.append(f"{where}: {nd.id!r} is a reserved word in DOT, pick another id")
            if nd.role not in ROLES:
                errors.append(f"{where}: unknown role {nd.role!r} (known: {', '.join(ROLES)})")
            else:
                low, high = ROLES[nd.role]
                if len(nd.reads) < low or (high is not None and len(nd.reads) > high):
                    expected = str(low) if low == high else f"at least {low}"
                    errors.append(f"{where}: a {nd.role} reads {expected} report(s), this one reads {len(nd.reads)}")
            if nd.stage not in STAGES:
                errors.append(f"{where}: unknown stage {nd.stage!r} (known: {', '.join(STAGES)})")
            for parent in nd.reads:
                if parent == nd.id:
                    errors.append(f"{where} reads itself")
                elif parent not in known:
                    errors.append(f"{where} reads {parent!r}, which is not a node of this team")
            for dup in sorted({p for p in nd.reads if nd.reads.count(p) > 1}):
                errors.append(f"{where} reads {dup!r} more than once")

        finals = [nd.id for nd in self.nodes if nd.final]
        if len(finals) != 1:
            errors.append(f"exactly one node must be final, found {len(finals)}" + (f": {finals}" if finals else ""))
        if not self.proposals:
            errors.append("no node has stage=generate, so coverage (O) is undefined")

        read = {p for nd in self.nodes for p in nd.reads}
        for nd in self.nodes:
            if not nd.final and nd.id not in read:
                errors.append(f"node {nd.id!r} is never read and is not final, so its call would be wasted")

        for role in self.log_roles:
            if role not in ROLES or role == "worker": #proposals are always logged, as worker_outputs
                errors.append(f"log role {role!r} must be a role other than worker")

        seed_keys = [nd.seed_key for nd in self.nodes]
        for dup in sorted({k for k in seed_keys if seed_keys.count(k) > 1}, key=str):
            errors.append(f"seed key {dup!r} is used by more than one node, so they would share a seed")

        if not errors: #a cycle can only be told apart once every parent exists
            try:
                self.levels()
            except TeamError as e:
                errors.append(str(e))

        if errors:
            raise TeamError(f"team {self.name!r} (N={self.budget}) is invalid:\n  - " + "\n  - ".join(errors))
