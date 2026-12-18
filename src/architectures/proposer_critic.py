from src.team import Node, Team

def build(n: int) -> Team:
    """Proposer-Critic: (n-1)//2 proposer-critic pairs; when n-1 is odd one proposal is left
       unpaired and goes straight to the manager (L = ceil((n-1)/2))."""
    assert n >= 2, "Proposer-Critic needs at least 1 worker + 1 manager"
    n_pairs = (n - 1) // 2
    n_workers = n_pairs + (n - 1) % 2
    workers = [Node(f"w{i}", "worker", stage="generate", seed_key=("worker", i)) for i in range(n_workers)]
    critics = [Node(f"critic{i}", "critic", reads=[f"w{i}"], seed_key=("critic", i)) for i in range(n_pairs)]
    #the manager reads the critiques first, then the unpaired proposal, if any
    manager = Node("manager", "manager", reads=[c.id for c in critics] + [w.id for w in workers[n_pairs:]],
                   final=True, seed_key=("manager", 0))
    return Team("proposer_critic", n, workers + critics + [manager], log_roles=["critic"])
