import sys
import threading

import pytest

import src.architectures  # noqa: F401  (imports every module that holds a call_llm reference)

@pytest.fixture
def calls(monkeypatch):
    """Replace the model with a canned reply and record every (prompt, seed) sent."""
    log = []
    lock = threading.Lock()

    def fake_llm(prompt, seed=None, **kwargs):
        with lock:
            log.append((prompt, seed))
        return "FINAL: 7\nCONF: 90\nRATIONALE: canned"

    for name, module in list(sys.modules.items()):
        if name.startswith("src.") and hasattr(module, "call_llm"):
            monkeypatch.setattr(module, "call_llm", fake_llm)
    return log
