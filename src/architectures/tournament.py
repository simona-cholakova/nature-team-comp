from src.team import Node, Team

def build(n: int) -> Team:
    """Tournament: L = n//2 workers, a bracket of L-1 duels and a separate manager that
       sees only the bracket winner, so 2L calls (n=30 -> 30, n=5 -> 4)."""
    assert n >= 2, "Tournament needs at least 1 worker + 1 manager"
    workers = [Node(f"w{i}", "worker", stage="generate", seed_key=("worker", i)) for i in range(n // 2)]
    nodes = list(workers)

    #Bracket: pair the entrants in order; an odd one out advances to the next round without a call
    current = [w.id for w in workers]
    round_i = 0
    while len(current) > 1:
        advanced = []
        for j in range(0, len(current) - 1, 2):
            duel = Node(f"duel{round_i}_{j // 2}", "duelist", reads=current[j:j + 2],
                        params={"round": round_i}, seed_key=("duel", f"{round_i}-{j // 2}"))
            nodes.append(duel)
            advanced.append(duel.id)
        if len(current) % 2:
            advanced.append(current[-1])
        current = advanced
        round_i += 1

    #with n=2/3 there are no duels: the manager reads the lone worker
    nodes.append(Node("manager", "manager", reads=current, final=True, seed_key=("manager", 0)))
    return Team("tournament", n, nodes, log_roles=["duelist"])
