#an executor decides how one node of a team runs. The runner gives it the node's prompt and seed
#and gets back a NodeResult; it never needs to know how the result was produced.
#Today there is one way: a single model call. Long-horizon tasks will add an agent executor.

from dataclasses import dataclass

from src.contracts import Contract
from src.llm import call_llm

@dataclass(frozen=True)
class NodeResult:
    """What one node produced."""
    output: str           #the text the model wrote, shown to the nodes that read this one
    answer: str | None    #the answer parsed from it by the contract; None if it could not be read

class SingleCallExecutor:
    """Runs a node as one model call under the contract's generation cap, then parses it:
       exactly what every architecture does for each of its calls today."""

    def run(self, prompt: str, seed: int, contract: Contract) -> NodeResult:
        output = call_llm(prompt, seed=seed, max_tokens=contract.max_tokens)
        return NodeResult(output=output, answer=contract.parse(output))
