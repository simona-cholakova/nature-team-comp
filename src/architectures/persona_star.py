from src.team import Node, Team

def build(n: int) -> Team:
    """Persona-Star: Star's graph, but worker i gets persona i (wrapping around the persona list)."""
    assert n >= 2, "Persona-Star needs at least 1 worker + 1 manager"
    workers = [Node(f"w{i}", "worker", stage="generate", params={"persona": i}, seed_key=("worker", i))
               for i in range(n - 1)]
    manager = Node("manager", "manager", reads=[w.id for w in workers], final=True, seed_key=("manager", 0))
    return Team("persona_star", n, workers + [manager])
