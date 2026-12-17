from src.common import make_seed
from src.llm import call_llm
from src.contracts import Contract, NUMERIC
from src.team import Node, Team

def build(n: int) -> Team:
    """Single worker baseline: always one call, logged as n=1 whatever n is asked for."""
    return Team("single", 1, [Node("w0", "worker", stage="generate", final=True, seed_key=("worker", 0))])

def run(question: str, n: int, item_id: str, run_id: int = 0,
        base_seed: int = 42, contract: Contract = NUMERIC) -> dict:
    """Single worker baseline (N=1). The n argument is ignored, kept so all
    architectures share one signature."""
    seed = make_seed(base_seed, run_id, 1, "single", item_id, "worker", 0)
    out = call_llm(contract.worker.format(question=question), seed=seed, max_tokens=contract.max_tokens)
    answer = contract.parse(out)
    return {
        "architecture": "single",
        "n": 1,
        "item_id": item_id,
        "run_id": run_id,
        "worker_outputs": [out],
        "worker_answers": [answer],
        "manager_output": None,
        "final_answer": answer,
    }