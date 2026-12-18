from src.architectures.chain import build_chain
from src.team import Team

WINDOW = 5 #how many preceding reports each refiner can read

def build(n: int) -> Team:
    """Cascading-Chain: Chain, but each refiner sees up to the five most recent reports."""
    return build_chain(n, window=WINDOW, name="cascading_chain")
