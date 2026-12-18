from src.team import Node, Team

def build(n: int) -> Team:
    """STAR: n-1 independent workers feed one manager (L = n-1)."""
    assert n >= 2, "Star needs at least 1 worker + 1 manager"
    workers = [Node(f"w{i}", "worker", stage="generate", seed_key=("worker", i)) for i in range(n - 1)]
    manager = Node("manager", "manager", reads=[w.id for w in workers], final=True, seed_key=("manager", 0))
    return Team("star", n, workers + [manager])
