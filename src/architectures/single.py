from src.team import Node, Team

def build(n: int) -> Team:
    """Single worker baseline: always one call, logged as n=1 whatever n is asked for."""
    return Team("single", 1, [Node("w0", "worker", stage="generate", final=True, seed_key=("worker", 0))])
