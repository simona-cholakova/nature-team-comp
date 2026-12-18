from src.common import make_seed, call_many, format_reports
from src.llm import call_llm
from src.contracts import Contract, NUMERIC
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
def run(question: str, n: int, item_id: str, run_id: int = 0,
        base_seed: int = 42, contract: Contract = NUMERIC) -> dict:
    """Run the Proposer-Critic architecture on one question.
       (n-1)//2 proposer-critic pairs; when n-1 is odd one proposal is left unpaired
       and goes straight to the manager (L = ceil((n-1)/2))."""
    assert n >= 2, "Proposer-Critic needs at least 1 worker + 1 manager"
    n_pairs = (n - 1) // 2
    n_free = (n - 1) % 2
    n_workers = n_pairs + n_free

    #Tier 1: independent proposers. L proposals. Generate stage.
    worker_prompt = contract.worker.format(question=question)
    jobs = [
        (worker_prompt, make_seed(base_seed, run_id, n, "proposer_critic", item_id, "worker", i))
        for i in range(n_workers)
    ]
    worker_outputs = call_many(jobs, contract)
    worker_answers = [contract.parse(o) for o in worker_outputs]

    #Tier 2: each critic sees exactly one (truncated) proposal. The last proposal is unpaired when n-1 is odd.
    critic_jobs = [
        (contract.critic.format(question=question, proposal=contract.clip(worker_outputs[i])),
         make_seed(base_seed, run_id, n, "proposer_critic", item_id, "critic", i))
        for i in range(n_pairs)
    ]
    critic_outputs = call_many(critic_jobs, contract)

    #Tier 3: the manager reads the critics plus the unpaired proposal, if any
    manager_inputs = critic_outputs + worker_outputs[n_pairs:]
    manager_prompt = contract.manager.format(
        m = len(manager_inputs),
        question = question,
        reports = format_reports(manager_inputs, contract)
    )
    manager_seed = make_seed(base_seed, run_id, n, "proposer_critic", item_id, "manager", 0)
    manager_output = call_llm(manager_prompt, seed=manager_seed, max_tokens=contract.max_tokens)

    return {
        "architecture": "proposer_critic",
        "n": n,
        "item_id": item_id,
        "run_id": run_id,
        "worker_outputs": worker_outputs,
        "worker_answers": worker_answers,
        "critic_outputs": critic_outputs,
        "manager_output": manager_output,
        "final_answer": contract.parse(manager_output), #manager's answer
    }
