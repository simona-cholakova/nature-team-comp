#this script turns logged team trials into the paper's proposal and transfer metrics (Sec. 3.2-3.3)

from itertools import combinations

def pair_agreement(answers: list[str | None]) -> float | None:
    """Exact-answer pairwise agreement over the valid proposals. Undefined (None) below two."""
    valid = [a for a in answers if a is not None]
    if len(valid) < 2:
        return None
    pairs = list(combinations(valid, 2))
    return sum(a == b for a, b in pairs) / len(pairs)

def score(res: dict, item: dict, contract) -> dict:
    """Add the gold answer, final correctness Y and proposal coverage O to one trial.
       worker_correct is the first-tier correctness vector that O is built from."""
    res["gold"] = item["gold"]
    res["worker_correct"] = [int(contract.correct(a, item)) for a in res["worker_answers"]]
    res["Y"] = int(contract.correct(res["final_answer"], item))
    res["O"] = int(any(res["worker_correct"]))
    return res

def summarize(rows: list[dict]) -> dict:
    """Coverage, accuracy and transfer masses of one condition (one architecture at one budget).
       loss = P(O=1, Y=0), recovery = P(O=0, Y=1), so Y - O = recovery - loss exactly.
       s = P(Y=1 | O=1) and g = P(Y=1 | O=0) are None when their condition never occurs."""
    total = len(rows)
    covered = [r for r in rows if r["O"]]
    uncovered = [r for r in rows if not r["O"]]
    s = sum(r["Y"] for r in covered) / len(covered) if covered else None
    g = sum(r["Y"] for r in uncovered) / len(uncovered) if uncovered else None
    return {
        "trials": total,
        "Y": sum(r["Y"] for r in rows) / total,
        "O": len(covered) / total,
        "loss": sum(1 - r["Y"] for r in covered) / total,
        "recovery": sum(r["Y"] for r in uncovered) / total,
        "s": s,
        "g": g,
        "v": s - g if s is not None and g is not None else None, #proposal leverage
    }

def decompose(a: dict, b: dict) -> dict:
    """Two-margin Generate-Transform decomposition between two summaries (Eq. 6):
       dY = E + I, with E = mean(v) * dO and I = dg + mean(O) * dv.
       E and I are None when s or g is undefined on either side."""
    out = {"dY": b["Y"] - a["Y"], "dO": b["O"] - a["O"], "E": None, "I": None}
    if a["v"] is None or b["v"] is None:
        return out
    out["E"] = (a["v"] + b["v"]) / 2 * (b["O"] - a["O"])
    out["I"] = (b["g"] - a["g"]) + (a["O"] + b["O"]) / 2 * (b["v"] - a["v"])
    return out
