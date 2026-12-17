from src.architectures.chain import run_chain, build_chain
from src.contracts import Contract, NUMERIC
from src.team import Team

WINDOW = 5 #how many preceding reports each refiner can read

def build(n: int) -> Team:
    """Cascading-Chain: Chain, but each refiner sees up to the five most recent reports."""
    return build_chain(n, window=WINDOW, name="cascading_chain")

def run(question: str, n: int, item_id: str, run_id: int = 0,
        base_seed: int = 42, contract: Contract = NUMERIC) -> dict:
    """Run the Cascading-Chain architecture: Chain, but each refiner sees up to the
       five most recent reports. The manager still sees the complete sequence."""
    return run_chain(question, n, item_id, run_id, base_seed, window=WINDOW, name="cascading_chain", contract=contract)
