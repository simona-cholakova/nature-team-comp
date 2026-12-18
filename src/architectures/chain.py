from src.common import make_seed, format_reports
from src.llm import call_llm
from src.contracts import Contract, NUMERIC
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
def run_chain(question: str, n: int, item_id: str, run_id: int, base_seed: int,
              window: int, name: str, contract: Contract) -> dict:
    """Shared body of Chain and Cascading-Chain: one worker, then n-2 refiners that each
       read the `window` most recent reports. The manager reads all n-1 reports (L = 1)."""
    assert n >= 2, "Chain needs at least 1 worker + 1 manager"

    #Tier 1: a single worker. L = 1 proposal. Generate stage.
    worker_seed = make_seed(base_seed, run_id, n, name, item_id, "worker", 0)
    reports = [call_llm(contract.worker.format(question=question), seed=worker_seed, max_tokens=contract.max_tokens)]

    #Tier 2: serial refiners, each building on the most recent reports
    for i in range(n - 2):
        seen = reports[-window:]
        prompt = contract.refiner.format(b=len(seen), question=question, workers=format_reports(seen, contract))
        reports.append(call_llm(prompt, seed=make_seed(base_seed, run_id, n, name, item_id, "refiner", i), max_tokens=contract.max_tokens))

    #Tier 3: the manager reads the complete sequence
    manager_prompt = contract.manager.format(
        m = len(reports),
        question = question,
        reports = format_reports(reports, contract)
    )
    manager_seed = make_seed(base_seed, run_id, n, name, item_id, "manager", 0)
    manager_output = call_llm(manager_prompt, seed=manager_seed, max_tokens=contract.max_tokens)

    return {
        "architecture": name,
        "n": n,
        "item_id": item_id,
        "run_id": run_id,
        "worker_outputs": reports[:1],
        "worker_answers": [contract.parse(reports[0])],
        "refiner_outputs": reports[1:],
        "manager_output": manager_output,
        "final_answer": contract.parse(manager_output), #manager's answer
    }

def run(question: str, n: int, item_id: str, run_id: int = 0,
        base_seed: int = 42, contract: Contract = NUMERIC) -> dict:
    """Run the Chain architecture: each refiner sees only the immediately preceding report."""
    return run_chain(question, n, item_id, run_id, base_seed, window=1, name="chain", contract=contract)
