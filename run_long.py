# teams of agents on a toy ledger task of growing length K
#   python run_long.py single star:4 teams/synth_refine.dot
import json
import os
import random
import sys

from src.architectures import BUILDERS
from src.contracts import NUMERIC
from src.dot_teams import load_dot
from src.executors import AgentExecutor, make_chat
from src.llm import BASE_URL
from src.metrics import score
from src.runner import run_team

MODEL = os.environ.get("MODEL", "qwen2.5:7b")
API_URL = os.environ.get("API_URL", BASE_URL)
API_KEY = os.environ.get("API_KEY", "ollama")
KS = [3]
N_ITEMS = 5


def make_item(k: int, i: int) -> dict:
    rng = random.Random(f"ledger-{k}-{i}")
    files, balance = {}, 0
    for day in range(1, k + 1):
        lines = []
        for _ in range(3):
            kind, amount = rng.choice(["sale", "sale", "refund"]), rng.randint(1, 99)
            balance += amount if kind == "sale" else -amount
            lines.append(f"{kind} {amount}")
        files[f"day{day}.txt"] = "\n".join(lines)
    question = (f"The files day1.txt to day{k}.txt hold transactions. Sales add to the balance, "
                "refunds subtract. What is the final balance, starting from 0?")
    return {"item_id": f"ledger-k{k}-{i}", "question": question, "gold": str(balance), "files": files}


class Recording(AgentExecutor):
    """Keeps every node's result, so steps and traces can be logged."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.results = []

    def run(self, *args):
        result = super().run(*args)
        self.results.append(result)
        return result


def load_team(spec: str):
    """A .dot file, or a built-in name with its size, e.g. star:4 (single needs no size)."""
    if spec.endswith(".dot"):
        return load_dot(spec)
    name, _, n = spec.partition(":")
    if name not in BUILDERS or name == "diamond":  # diamond's planners never write FINAL
        sys.exit(f"unknown or unsupported team: {name}")
    if name != "single" and not n:
        sys.exit(f"give a size, for example {name}:4")
    return BUILDERS[name](int(n or 1))


def main() -> None:
    teams = [load_team(spec) for spec in sys.argv[1:] or ["single"]]
    chat = make_chat(MODEL, base_url=API_URL, api_key=API_KEY, temperature=0.4)
    os.makedirs("results", exist_ok=True)
    with open("results/ledger_dev.jsonl", "a") as out:
        for k in KS:
            for team in teams:
                correct = covered = calls = 0
                for i in range(N_ITEMS):
                    item = make_item(k, i)
                    agent = Recording(item["files"], chat, max_steps=2 * k + 5)
                    row = run_team(team, item["question"], item["item_id"],
                                   contract=NUMERIC, executor=agent)
                    row = score(row, item, NUMERIC)
                    row.update(k=k, model=MODEL, steps=[r.steps for r in agent.results],
                               stopped=[r.stopped for r in agent.results],
                               traces=[r.trace for r in agent.results])
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    correct += row["Y"]
                    covered += row["O"]
                    calls += sum(row["steps"])
                    print(f"  {team.name} {item['item_id']} gold={item['gold']} got={row['final_answer']}")
                print(f"K={k} {team.name} N={team.budget}: Y={correct}/{N_ITEMS} "
                      f"O={covered}/{N_ITEMS} calls/item={calls / N_ITEMS:.1f}")


if __name__ == "__main__":
    main()