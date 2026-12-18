from src.common import make_seed, call_many, format_reports
from src.llm import call_llm
from src.contracts import Contract, NUMERIC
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
def run(question: str, n: int, item_id: str, run_id: int = 0,
        base_seed: int = 42, contract: Contract = NUMERIC) -> dict:
    """Run the Tournament architecture on one question.
       L = n//2 workers, L-1 duels and a separate manager, so 2L calls (n=30 -> 30).
       The manager sees only the winner of the final duel."""
    assert n >= 2, "Tournament needs at least 1 worker + 1 manager"
    n_workers = n // 2

    #Tier 1: independent workers. L proposals. Generate stage.
    worker_prompt = contract.worker.format(question=question)
    jobs = [
        (worker_prompt, make_seed(base_seed, run_id, n, "tournament", item_id, "worker", i))
        for i in range(n_workers)
    ]
    worker_outputs = call_many(jobs, contract)
    worker_answers = [contract.parse(o) for o in worker_outputs]

    #Bracket: duelists compare two reports each, an odd one out advances without a call
    current = worker_outputs
    duel_outputs = []
    round_i = 0
    while len(current) > 1:
        round_jobs = [
            (contract.duelist.format(b=2, question=question, workers=format_reports(current[j:j + 2], contract)),
             make_seed(base_seed, run_id, n, "tournament", item_id, "duel", f"{round_i}-{j // 2}"))
            for j in range(0, len(current) - 1, 2)
        ]
        advanced = call_many(round_jobs, contract)
        duel_outputs.append(list(advanced))
        if len(current) % 2:
            advanced.append(current[-1])
        current = advanced
        round_i += 1
    winner = current[0] #the bracket winner (with n=2/3 there are no duels: the lone worker)

    #Tier 3: a separate manager that sees only the bracket winner
    manager_prompt = contract.manager.format(
        m = 1,
        question = question,
        reports = format_reports([winner], contract)
    )
    manager_seed = make_seed(base_seed, run_id, n, "tournament", item_id, "manager", 0)
    manager_output = call_llm(manager_prompt, seed=manager_seed, max_tokens=contract.max_tokens)

    return {
        "architecture": "tournament",
        "n": n,
        "item_id": item_id,
        "run_id": run_id,
        "worker_outputs": worker_outputs,
        "worker_answers": worker_answers,
        "duel_outputs": duel_outputs, #per round; the last round holds the bracket winner
        "manager_output": manager_output,
        "final_answer": contract.parse(manager_output), #manager's answer
    }
