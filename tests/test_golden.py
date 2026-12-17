"""Every architecture still sends exactly the recorded prompts, seeds and generation
settings, and returns the recorded result row (see tests/golden_snapshot.py)."""
import json

import pytest

from tests.golden_snapshot import CASES, GOLDEN_PATH, case_key, record_case, row_digest

GOLDEN = json.loads(GOLDEN_PATH.read_text())

def test_golden_file_covers_every_case():
    assert sorted(GOLDEN) == sorted(case_key(c) for c in CASES)

@pytest.mark.parametrize("case", CASES, ids=case_key)
def test_matches_golden(case):
    want = GOLDEN[case_key(case)]
    got = record_case(case)

    want_calls = {tuple(c) for c in want["calls"]}
    got_calls = {tuple(c) for c in got["calls"]}
    missing = sorted(want_calls - got_calls)[:3]
    extra = sorted(got_calls - want_calls)[:3]
    assert got["calls"] == want["calls"], (
        f"{len(got['calls'])} calls, golden has {len(want['calls'])}.\n"
        f"recorded but not sent now (seed, prompt hash, max_tokens, temperature, top_p): {missing}\n"
        f"sent now but not recorded: "
        f"{[(c, got['first_lines'].get(c[1])) for c in extra]}")

    missing_keys = [k for k in want["row_keys"] if k not in got["row"]]
    assert not missing_keys, f"result row lost keys: {missing_keys}"
    assert row_digest(got["row"], want["row_keys"]) == want["row_sha"], (
        "the result row's values changed for keys "
        f"{want['row_keys']}")
