from src.team import Node, Team

def build_chain(n: int, window: int, name: str) -> Team:
    """Shared shape of Chain and Cascading-Chain: one worker, then n-2 refiners that each
       read the `window` most recent reports. The manager reads all n-1 reports (L = 1)."""
    assert n >= 2, "Chain needs at least 1 worker + 1 manager"
    nodes = [Node("w0", "worker", stage="generate", seed_key=("worker", 0))]
    for i in range(n - 2):
        seen = [nd.id for nd in nodes[-window:]]
        nodes.append(Node(f"ref{i}", "refiner", reads=seen, seed_key=("refiner", i)))
    nodes.append(Node("manager", "manager", reads=[nd.id for nd in nodes], final=True, seed_key=("manager", 0)))
    return Team(name, n, nodes, log_roles=["refiner"])

def build(n: int) -> Team:
    """Chain: each refiner sees only the immediately preceding report."""
    return build_chain(n, window=1, name="chain")
