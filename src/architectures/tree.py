from src.team import Node, Team

def _shape(n: int) -> tuple[int, int, int]:
    """Return (workers, fan-in-3 synthesizers, extra synthesizers) filling n calls.
       Complete triples feed a synthesizer and orphan workers feed the manager directly.
       A few budgets (n=4, 20, ...) leave one call over, spent on a synthesizer
       over two orphans."""
    n_workers = max(l for l in range(1, n) if l + l // 3 + 1 <= n)
    n_syn = n_workers // 3
    spare = n - 1 - n_workers - n_syn
    return n_workers, n_syn, spare

def build(n: int) -> Team:
    """Tree: workers merged by fan-in-three synthesizers; the manager reads the
       syntheses plus any orphan workers (n=30 -> L=22, 7 syntheses, 1 orphan)."""
    assert n >= 2, "Tree needs at least 1 worker + 1 manager"
    n_workers, n_syn, spare = _shape(n)
    workers = [Node(f"w{i}", "worker", stage="generate", seed_key=("worker", i)) for i in range(n_workers)]
    ids = [w.id for w in workers]

    #synthesizers over consecutive groups of three (the spare one covers the last two orphans)
    groups = [ids[3 * i:3 * i + 3] for i in range(n_syn)]
    orphans = ids[3 * n_syn:]
    if spare:
        groups.append(orphans)
        orphans = []
    synths = [Node(f"syn{i}", "synthesizer", reads=g, seed_key=("synthesizer", i)) for i, g in enumerate(groups)]

    manager = Node("manager", "manager", reads=[s.id for s in synths] + orphans, final=True, seed_key=("manager", 0))
    return Team("tree", n, workers + synths + [manager], log_roles=["synthesizer"])
