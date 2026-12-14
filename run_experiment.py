import json
import os
import sys

from src.architectures import ARCHITECTURES
from src.load_data import TASKS
from src.metrics import decompose, score, summarize

#Tasks to run: every benchmark, or the ones named on the command line,
#e.g. `python run_experiment.py arc mmlu_hard`. gpqa needs a Hugging Face login.
#humaneval executes model-written code on this machine (see src/code_eval.py).
TASK_NAMES = sys.argv[1:] or list(TASKS)
N_ITEMS = 20
RUNS = [0] #the paper uses three runs per cell: [0, 1, 2]
BUDGETS = [2, 3, 5, 7, 10, 15, 20, 30]
TEAMS = ["star", "persona_star", "proposer_critic", "tournament", "tree",
         "chain", "cascading_chain", "diamond"]

#single is the N=1 baseline; Diamond is undefined at N=2
configs = [("single", 1)] + [(arch, n) for arch in TEAMS for n in BUDGETS
                             if not (arch == "diamond" and n < 3)]

os.makedirs("results", exist_ok=True)

for task in TASK_NAMES:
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
        for arch, n in configs:
            run_fn = ARCHITECTURES[arch]
            rows = []
            for run_id in RUNS:
                for it in items:
                    key = (arch, n, run_id, it["item_id"])
                    if key not in done:
                        res = score(run_fn(it["question"], n, it["item_id"], run_id, contract=contract), it, contract)
                        res["task"] = task
                        f.write(json.dumps(res) + "\n")
                        f.flush()
                        done[key] = res
                    rows.append(done[key])
            s = summaries[(arch, n)] = summarize(rows)
            print(f"{task} {arch} N={n}: Y={s['Y']:.2f}  O={s['O']:.2f}  "
                  f"loss={s['loss']:.2f}  recovery={s['recovery']:.2f}")

    #Generate-Transform decomposition of the scaling gain from N=3 to N=30 (dY = E + I)
    print(f"\n{task}: scaling N=3 -> N=30")
    for arch in TEAMS:
        if (arch, 3) not in summaries or (arch, 30) not in summaries:
            continue
        d = decompose(summaries[(arch, 3)], summaries[(arch, 30)])
        split = "E, I undefined (s or g has no cases)" if d["E"] is None else f"E={d['E']:+.2f}  I={d['I']:+.2f}"
        print(f"{arch}: dY={d['dY']:+.2f}  dO={d['dO']:+.2f}  {split}")
