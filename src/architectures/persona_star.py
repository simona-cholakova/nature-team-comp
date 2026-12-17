from src.common import make_seed, call_many, format_reports
from src.llm import call_llm
from src.contracts import Contract, NUMERIC
from src.team import Node, Team

def build(n: int) -> Team:
    """Persona-Star: Star's graph, but worker i gets persona i (wrapping around the persona list)."""
    assert n >= 2, "Persona-Star needs at least 1 worker + 1 manager"
    workers = [Node(f"w{i}", "worker", stage="generate", params={"persona": i}, seed_key=("worker", i))
               for i in range(n - 1)]
    manager = Node("manager", "manager", reads=[w.id for w in workers], final=True, seed_key=("manager", 0))
    return Team("persona_star", n, workers + [manager])
def run(question: str, n: int, item_id: str, run_id: int = 0,
        base_seed: int = 42, contract: Contract = NUMERIC) -> dict:
    """Persona-Star: same graph and manager as Star; worker i gets persona i mod 6."""
    assert n >= 2, "Persona-Star needs at least 1 worker + 1 manager"
    n_workers = n - 1

    #Tier 1: workers, each with a different leading directive
    worker_prompt = contract.worker.format(question=question)
    fmt = contract.worker_format.format(question=question)
    persona_names = []
    jobs = []
    for i in range(n_workers):
        name, directive = contract.personas[i % len(contract.personas)]
        persona_names.append(name)
        prompt = directive + "\n" + fmt
        seed = make_seed(base_seed, run_id, n, "persona_star", item_id, "worker", i)
        jobs.append((prompt, seed))
    worker_outputs = call_many(jobs, contract)
    worker_answers = [contract.parse(o) for o in worker_outputs]

    #Tier 2: the manager is identical to Star's
    manager_prompt = contract.manager.format(
        m = n_workers,
        question = question,
        reports = format_reports(worker_outputs, contract) #we do not use worker_answers here, because we want the manager to see the full reasoning of each worker
    )
    manager_seed = make_seed(base_seed, run_id, n, "persona_star", item_id, "manager", 0)
    manager_output = call_llm(manager_prompt, seed=manager_seed, max_tokens=contract.max_tokens)

    return {
        "architecture": "persona_star",
        "n": n,
        "item_id": item_id,
        "run_id": run_id,
        "worker_outputs": worker_outputs,
        "worker_answers": worker_answers,
        "manager_output": manager_output,
        "final_answer": contract.parse(manager_output), #manager's answer
    }


