#the runner executes any Team on one question: level by level, each node's prompt built by the
#contract from its parents' outputs and run by an executor. It returns the result row that
#run_experiment.py writes to results/*.jsonl, in the same shape the architectures always logged.

from concurrent.futures import ThreadPoolExecutor

from src.common import MAX_WORKERS, make_seed
from src.contracts import Contract, NUMERIC
from src.executors import NodeResult, SingleCallExecutor
from src.team import Team

def run_team(team: Team, question: str, item_id: str, run_id: int = 0, base_seed: int = 42,
             contract: Contract = NUMERIC, executor=None) -> dict:
    """Run every node of the team on one question and return the result row."""
    executor = executor or SingleCallExecutor()
    results: dict[str, NodeResult] = {}

    for level in team.levels(): #nodes in one level never read each other, so they run in parallel
        jobs = [
            (contract.prompt_for(nd, question, [results[p].output for p in nd.reads]),
             make_seed(base_seed, run_id, team.budget, team.name, item_id, *nd.seed_key))
            for nd in level
        ]
        if len(jobs) == 1:
            done = [executor.run(*jobs[0], contract)]
        else:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                done = list(pool.map(lambda job: executor.run(*job, contract), jobs))
        for nd, result in zip(level, done):
            results[nd.id] = result

    return _row(team, item_id, run_id, results)

def _row(team: Team, item_id: str, run_id: int, results: dict[str, NodeResult]) -> dict:
    """The result row: proposals as worker_*, each logged role under its own key, the final node's
       output as manager_output (None when a proposal is itself final, as in single) and its answer."""
    final = team.final
    row = {
        "architecture": team.name,
        "n": team.budget,
        "item_id": item_id,
        "run_id": run_id,
        "worker_outputs": [results[nd.id].output for nd in team.proposals],
        "worker_answers": [results[nd.id].answer for nd in team.proposals],
    }
    for role in team.log_roles:
        row[_row_key(role)] = _outputs_of([nd for nd in team.nodes if nd.role == role], results)
    row["manager_output"] = None if final.stage == "generate" else results[final.id].output
    row["final_answer"] = results[final.id].answer
    return row

def _row_key(role: str) -> str:
    """The key a role's outputs are logged under (the tournament has always called them duels)."""
    return "duel_outputs" if role == "duelist" else f"{role}_outputs"

def _outputs_of(nodes: list, results: dict[str, NodeResult]) -> list:
    """The outputs of these nodes in team order; grouped into one list per round when the nodes
       carry a "round" param (the tournament logs its bracket round by round)."""
    if not any("round" in nd.params for nd in nodes):
        return [results[nd.id].output for nd in nodes]
    rounds: dict[int, list[str]] = {}
    for nd in nodes:
        rounds.setdefault(nd.params["round"], []).append(results[nd.id].output)
    return [rounds[r] for r in sorted(rounds)]
