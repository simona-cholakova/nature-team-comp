import hashlib
import json
import os
import sys
from dataclasses import dataclass
from typing import Callable

from src.architectures import ARCHITECTURES
from src.dot_teams import load_dot, team_to_dot
from src.load_data import TASKS
from src.metrics import decompose, score, summarize
from src.runner import run_team
from src.team import TeamError

#What to run:  python run_experiment.py [task ...] [team.dot ...]
#  tasks:      the benchmarks named, or all of them when none is named. gpqa needs a Hugging
#              Face login; humaneval executes model-written code on this machine (src/code_eval.py).
#  .dot files: run only these teams (each at its own size) next to the single baseline,
#              e.g. `python run_experiment.py gsm8k teams/synth_refine.dot`.
#              Without any, the paper's sweep runs: every architecture at every budget.
N_ITEMS = 20
RUNS = [0] #the paper uses three runs per cell: [0, 1, 2]
BUDGETS = [2, 3, 5, 7, 10, 15, 20, 30]
TEAMS = ["star", "persona_star", "proposer_critic", "tournament", "tree",
         "chain", "cascading_chain", "diamond"]

@dataclass
class Config:
    """One team at one size: what a row's (architecture, n) names."""
    name: str
    n: int
    run: Callable                   #run(question, item_id, run_id, contract) -> result row
    fingerprint: str | None = None  #DOT teams only: changes whenever the team in the file changes

def builtin(arch: str, n: int) -> Config:
    return Config(arch, n, lambda question, item_id, run_id, contract:
                  ARCHITECTURES[arch](question, n, item_id, run_id, contract=contract))

def from_dot(path: str) -> Config:
    team = load_dot(path)
    if team.name in ARCHITECTURES:
        raise TeamError(f"{path}: the graph is called {team.name!r} like a built-in architecture, so their "
                        f"results would mix: give it its own name (digraph my_name {{ ... }})")
    #taken from the team itself, not the file text, so comments and drawing attributes do not count
    fingerprint = hashlib.sha256(team_to_dot(team).encode()).hexdigest()[:12]
    return Config(team.name, team.budget, lambda question, item_id, run_id, contract:
                  run_team(team, question, item_id, run_id, contract=contract), fingerprint)

def make_configs(dot_paths: list[str]) -> list[Config]:
    """The DOT teams next to the single baseline, or else the paper's sweep
       (single is the N=1 baseline; Diamond is undefined at N=2)."""
    if dot_paths:
        configs = [builtin("single", 1)] + [from_dot(p) for p in dot_paths]
        names = [c.name for c in configs]
        for name in sorted({x for x in names if names.count(x) > 1}):
            raise TeamError(f"two team files are both called {name!r}: give each graph its own name")
        return configs
    return [builtin("single", 1)] + [builtin(arch, n) for arch in TEAMS for n in BUDGETS
                                     if not (arch == "diamond" and n < 3)]

def main(argv: list[str]) -> None:
    dot_paths = [a for a in argv if a.endswith(".dot")]
    task_names = [a for a in argv if not a.endswith(".dot")] or list(TASKS)
    unknown = [t for t in task_names if t not in TASKS]
    if unknown:
        sys.exit(f"unknown task(s) {unknown}: choose from {list(TASKS)}, or give a team file ending in .dot")
    try:
        configs = make_configs(dot_paths)
    except TeamError as e:
        sys.exit(str(e))

    os.makedirs("results", exist_ok=True)

    for task in task_names:
        load_fn, contract = TASKS[task]
        try:
            items = load_fn(N_ITEMS)
        except Exception as e: #e.g. gpqa without a Hugging Face login
            print(f"\n{task}: skipped, could not load the dataset ({type(e).__name__}: {e})")
            continue
        OUT = f"results/{task}_dev.jsonl"
        print(f"\n=== {task}: {len(items)} items -> {OUT}")

        #Resume: trials already in the log are not run again
        done = {}
        if os.path.exists(OUT):
            with open(OUT) as f:
                for line in f:
                    r = json.loads(line)
                    done[(r["architecture"], r["n"], r["run_id"], r["item_id"])] = r

        summaries = {}
        with open(OUT, "a") as f:
            for cfg in configs:
                rows = []
                for run_id in RUNS:
                    for it in items:
                        key = (cfg.name, cfg.n, run_id, it["item_id"])
                        if key in done and cfg.fingerprint and done[key].get("team_sha") != cfg.fingerprint:
                            sys.exit(f"the team {cfg.name!r} changed since its rows in {OUT} were written: "
                                     f"rename its graph, or remove its old rows from {OUT}")
                        if key not in done:
                            res = score(cfg.run(it["question"], it["item_id"], run_id, contract), it, contract)
                            res["task"] = task
                            if cfg.fingerprint:
                                res["team_sha"] = cfg.fingerprint
                            f.write(json.dumps(res) + "\n")
                            f.flush()
                            done[key] = res
                        rows.append(done[key])
                s = summaries[(cfg.name, cfg.n)] = summarize(rows)
                print(f"{task} {cfg.name} N={cfg.n}: Y={s['Y']:.2f}  O={s['O']:.2f}  "
                      f"loss={s['loss']:.2f}  recovery={s['recovery']:.2f}")

        #Generate-Transform decomposition of the scaling gain from N=3 to N=30 (dY = E + I)
        if not dot_paths:
            print(f"\n{task}: scaling N=3 -> N=30")
        for arch in TEAMS:
            if (arch, 3) not in summaries or (arch, 30) not in summaries:
                continue
            d = decompose(summaries[(arch, 3)], summaries[(arch, 30)])
            split = "E, I undefined (s or g has no cases)" if d["E"] is None else f"E={d['E']:+.2f}  I={d['I']:+.2f}"
            print(f"{arch}: dY={d['dY']:+.2f}  dO={d['dO']:+.2f}  {split}")

if __name__ == "__main__":
    main(sys.argv[1:])
