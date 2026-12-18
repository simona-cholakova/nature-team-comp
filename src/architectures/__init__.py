#every architecture is a builder: build(n) -> Team, its shape as data (no model calls).
#ARCHITECTURES runs one: it builds the team for n and hands it to the runner.

from src.contracts import Contract, NUMERIC
from src.runner import run_team

from . import (star, single, persona_star, proposer_critic, tournament, tree,
               chain, cascading_chain, diamond)

BUILDERS = {
    "star": star.build,
    "single": single.build,
    "persona_star": persona_star.build,
    "proposer_critic": proposer_critic.build,
    "tournament": tournament.build,
    "tree": tree.build,
    "chain": chain.build,
    "cascading_chain": cascading_chain.build,
    "diamond": diamond.build,
}

def _run_with(build):
    """run(question, n, ...) for one architecture: build its team for n, then run it."""
    def run(question: str, n: int, item_id: str, run_id: int = 0,
            base_seed: int = 42, contract: Contract = NUMERIC) -> dict:
        return run_team(build(n), question, item_id, run_id, base_seed, contract)
    return run

ARCHITECTURES = {name: _run_with(build) for name, build in BUILDERS.items()}
