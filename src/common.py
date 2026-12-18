import hashlib

MAX_WORKERS = 8 #how many requests are in flight at once (the runner's parallel nodes)

def make_seed(*parts) -> int:
    """Deterministic seed from any combination of identifying parts."""
    key = "|".join(str(p) for p in parts)
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % (2**31)

def format_reports(outputs: list[str], contract) -> str:
    """Label each upstream output 'Report i' and truncate it to the contract's
       per-report cap, for a downstream prompt."""
    return "\n\n".join(
        f"Report {i + 1}:\n{contract.clip(o)}"
        for i, o in enumerate(outputs)
    )