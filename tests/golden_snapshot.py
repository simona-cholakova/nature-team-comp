"""Golden snapshot: what every architecture does today, recorded with a fake model.

For every architecture x budget x contract x run_id it records
  - every model call: (seed, hash of the prompt, max_tokens, temperature, top_p)
  - the result row the architecture returns: its keys and a hash of their values.
tests/test_golden.py checks the code still reproduces this exactly, which is the
proof that a refactor of the architectures changed nothing.

Re-record ONLY when a behaviour change is intended (then commit the new file):
    .venv/bin/python -m tests.golden_snapshot
"""
import hashlib
import inspect
import json
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import src.architectures  # noqa: F401  (imports every module that holds a call_llm reference)
import src.llm
from src.architectures import ARCHITECTURES
from src.contracts import CODE, MCQ, NUMERIC

GOLDEN_PATH = Path(__file__).parent / "golden" / "architectures.json"

BUDGETS = [2, 3, 5, 7, 10, 15, 20, 30]
RUN_IDS = (0, 1)  #two runs, so the run_id part of every seed is covered
ITEM_ID = "golden-item"
CONTRACTS = {"numeric": NUMERIC, "mcq": MCQ, "code": CODE}
QUESTIONS = {
    "numeric": "A shop sells 3 apples for $2. How much do 12 apples cost?",
    "mcq": "Which gas do plants absorb?\nA) Oxygen\nB) Carbon dioxide\nC) Nitrogen\nD) Helium",
    "code": 'Complete the following Python function.\ndef add(a: int, b: int) -> int:\n    """Return a + b."""',
}

#the real signature, so every call is recorded with its effective defaults
_CALL_LLM_SIGNATURE = inspect.signature(src.llm.call_llm)

def _words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))

def fake_reply(prompt: str, seed: int) -> str:
    """A reply that is unique to the node (it carries the node's seed), parses under the
       contract the prompt asks for, and is longer than the per-report cap, so routing
       mistakes change downstream prompts and the truncation is exercised."""
    tag = f"node-{seed}"
    if "SOLUTION:" in prompt:  #code contract: a fenced function, then notes past the 512-word cap
        return ("CONF: 90\nSOLUTION:\n```python\n"
                f"def add(a, b):\n    return a + b  # {tag}\n```\n"
                f"NOTES: {tag} {_words(600)}")
    if "<A, B, C, or D>" in prompt:  #multiple-choice contract
        final = "ABCD"[seed % 4]
    else:  #numeric contract (and the planners, which give no FINAL line of their own)
        final = str(seed % 50)
    return f"FINAL: {final}\nCONF: 90\nRATIONALE: {tag} {_words(150)}"  #past the 120-word cap

@contextmanager
def fake_model():
    """Replace call_llm in every loaded src module with fake_reply.
       Yields the log of (prompt, effective call parameters) and restores the real model."""
    log = []
    lock = threading.Lock()

    def fake_llm(*args, **kwargs):
        bound = _CALL_LLM_SIGNATURE.bind(*args, **kwargs)
        bound.apply_defaults()
        params = dict(bound.arguments)
        prompt = params.pop("prompt")
        with lock:
            log.append((prompt, params))
        return fake_reply(prompt, params["seed"])

    patched = []
    for name, module in list(sys.modules.items()):
        if name.startswith("src.") and hasattr(module, "call_llm"):
            patched.append((module, module.call_llm))
            module.call_llm = fake_llm
    try:
        yield log
    finally:
        for module, original in patched:
            module.call_llm = original

def budgets_for(arch: str) -> list[int]:
    if arch == "single":
        return [1]
    return [n for n in BUDGETS if not (arch == "diamond" and n < 3)]

CASES = [(arch, n, contract, run_id)
         for arch in ARCHITECTURES
         for n in budgets_for(arch)
         for contract in CONTRACTS
         for run_id in RUN_IDS]

def case_key(case: tuple) -> str:
    arch, n, contract, run_id = case
    return f"{arch}|n={n}|{contract}|run={run_id}"

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def row_digest(row: dict, keys: list[str]) -> str:
    """Hash of the row restricted to the given keys (extra keys added later are allowed)."""
    return _sha(json.dumps({k: row[k] for k in keys}, sort_keys=True))

def record_case(case: tuple) -> dict:
    """Run one case under the fake model. Returns the sorted call fingerprints, the row,
       and the first line of each prompt by hash (for readable failure messages)."""
    arch, n, contract, run_id = case
    with fake_model() as log:
        row = ARCHITECTURES[arch](QUESTIONS[contract], n, ITEM_ID, run_id,
                                  contract=CONTRACTS[contract])
    calls = sorted([p["seed"], _sha(prompt), p["max_tokens"], p["temperature"], p["top_p"]]
                   for prompt, p in log)
    first_lines = {_sha(prompt): prompt.splitlines()[0][:80] for prompt, _ in log}
    return {"calls": calls, "row": row, "first_lines": first_lines}

def main() -> None:
    lines = []
    total_calls = 0
    for case in CASES:
        got = record_case(case)
        keys = sorted(got["row"])
        entry = {"calls": got["calls"], "row_keys": keys, "row_sha": row_digest(got["row"], keys)}
        total_calls += len(got["calls"])
        lines.append(f"  {json.dumps(case_key(case))}: {json.dumps(entry, separators=(',', ':'))}")
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    #one case per line, so a re-recording shows up as a readable git diff
    GOLDEN_PATH.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print(f"recorded {len(CASES)} cases, {total_calls} model calls -> {GOLDEN_PATH}")

if __name__ == "__main__":
    main()
