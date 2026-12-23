import argparse
import json
import random
from pathlib import Path

from src.architectures import BUILDERS
from src.dot_teams import load_dot
from src.contracts import NUMERIC
from src.executors import AgentExecutor, make_chat
from src.metrics import score
from src.runner import run_team


MODELS = [
    "llama3.1:8b",
    "ministral-3:8b",
    "oamazonasgabriel/nemotron-nano-9b-v2:q4-km-16gbGPU",
    "qwen2.5:7b",
    "qwen3:8b",
]

API_URL = "http://localhost:11434/v1"
API_KEY = "ollama"

KS = [3, 5, 10, 20]
N_ITEMS = 10


def make_item(k: int, i: int) -> dict:
    rng = random.Random(f"ledger-{k}-{i}")
    files, balance = {}, 0

    for day in range(1, k + 1):
        lines = []

        for _ in range(3):
            kind = rng.choice(["sale", "sale", "refund"])
            amount = rng.randint(1, 99)

            balance += amount if kind == "sale" else -amount
            lines.append(f"{kind} {amount}")

        files[f"day{day}.txt"] = "\n".join(lines)

    question = (
        f"The files day1.txt to day{k}.txt hold transactions. "
        "Sales add to the balance, refunds subtract. "
        "What is the final balance, starting from 0?"
    )

    return {
        "item_id": f"ledger-k{k}-{i}",
        "question": question,
        "gold": str(balance),
        "files": files,
    }


class Recording(AgentExecutor):
    """Records every node's AgentResult."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.results = []

    def run(self, *args):
        result = super().run(*args)
        self.results.append(result)
        return result


def get_team(team_arg: str, parser: argparse.ArgumentParser):
    """
    Accept either:
      - architecture:size, e.g. tree:5
      - path to an existing DOT file
    """

    if ":" in team_arg:
        architecture, size_text = team_arg.rsplit(":", 1)

        if architecture not in BUILDERS:
            parser.error(
                f"Unknown architecture '{architecture}'. "
                f"Available architectures: {', '.join(BUILDERS.keys())}"
            )

        try:
            size = int(size_text)
        except ValueError:
            parser.error("Architecture size must be an integer.")

        if size < 1:
            parser.error("Architecture size must be positive.")

        team = BUILDERS[architecture](size)

        print(f"Generated architecture: {architecture}")
        print(f"Requested size: {size}")

        return team

    team_path = Path(team_arg)

    if not team_path.is_file():
        parser.error(f"DOT file not found: {team_path}")

    team = load_dot(team_path)

    print(f"Loaded DOT file: {team_path}")

    return team


def main():
    parser = argparse.ArgumentParser(
        description="Run agent-team experiments with generated architectures or DOT files."
    )

    parser.add_argument(
        "team",
        help="Architecture:size (e.g. tree:5) or path to a DOT file",
    )

    args = parser.parse_args()

    team = get_team(args.team, parser)

    print(f"Team: {team.name}")
    print(f"Team budget: {team.budget}")
    print(f"Number of nodes: {len(team.nodes)}")
    print(f"Models: {len(MODELS)}")
    print(f"Tasks per model: {len(KS) * N_ITEMS}")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    for model in MODELS:
        print(f"\n{'=' * 60}")
        print(f"MODEL: {model}")
        print(f"TEAM: {team.name}")
        print(f"{'=' * 60}")

        chat = make_chat(
            model,
            base_url=API_URL,
            api_key=API_KEY,
            temperature=0.4,
        )

        safe_model = model.replace("/", "_").replace(":", "_")

        output_path = results_dir / (
            f"ledger_{team.name}_{safe_model}.jsonl"
        )

        with output_path.open("w", encoding="utf-8") as out:
            for k in KS:
                correct = 0

                for i in range(N_ITEMS):
                    item = make_item(k, i)

                    agent = Recording(
                        item["files"],
                        chat,
                        max_steps=2 * k + 5,
                    )

                    row = run_team(
                        team,
                        item["question"],
                        item["item_id"],
                        contract=NUMERIC,
                        executor=agent,
                    )

                    row = score(row, item, NUMERIC)

                    row.update(
                        k=k,
                        model=model,
                        team=team.name,
                        steps=[r.steps for r in agent.results],
                        stopped=[r.stopped for r in agent.results],
                        traces=[r.trace for r in agent.results],
                    )

                    out.write(json.dumps(row) + "\n")
                    out.flush()

                    correct += row["Y"]

                print(f"K={k}: {correct}/{N_ITEMS} correct")

        print(f"Saved results to: {output_path}")


if __name__ == "__main__":
    main()
