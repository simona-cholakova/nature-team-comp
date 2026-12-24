#an executor decides how one node of a team runs. The runner gives it the node's prompt and seed
#and gets back a NodeResult; it never needs to know how the result was produced.
#SingleCallExecutor is a single model call; AgentExecutor is a multi-step agent that reads files.

import re
from dataclasses import dataclass, field

from src.common import make_seed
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


INSTRUCTIONS = """You solve a task using files. You cannot see a file until you read it.
To see a file, reply with only one line, for example:
ACTION: read day1.txt
You will then get its contents. Read every file you need, one per reply.
Only after that, reply with the final answer in the format below.
Do not add numbers in your head. After reading all files, use the calculator, for example:
ACTION: calc 37+30-76

"""

_ACTION = re.compile(r"ACTION:[ \t*`]*(list|read|calc)\b[ \t]*([^\n*`]*)", re.I)

def make_chat(model: str, base_url: str | None = None, api_key: str | None = None,
              token_param: str = "max_tokens", **options):
    """Build a chat function. This builder talks to any OpenAI-compatible server (OpenAI, Ollama, vLLM, OpenRouter, ...).
    With no api_key, the client reads OPENAI_API_KEY. `options` are sent with every request
    (temperature, top_p, ...). Some models want token_param="max_completion_tokens"."""
    from openai import OpenAI
    client = OpenAI(base_url=base_url, api_key=api_key)

    def chat(messages: list[dict], seed: int, max_tokens: int) -> str:
        response = client.chat.completions.create(
            model=model, messages=messages, seed=seed, **{token_param: max_tokens}, **options) # type: ignore
        return response.choices[0].message.content or ""

    return chat


@dataclass(frozen=True)
class AgentResult(NodeResult):
    """A NodeResult plus how the agent got there. `output` is its last reply."""
    steps: int = 0                #model calls used
    stopped: str = ""             #"answered" or "max_steps"
    trace: list = field(default_factory=list)  #full message history


class AgentExecutor:
    def __init__(self, files: dict[str, str], chat, max_steps: int = 20):
        self.files = files      # read-only, so parallel nodes can share it
        self.max_steps = max_steps
        self.chat = chat        # any function (messages, seed, max_tokens) -> str

    def run(self, prompt: str, seed: int, contract) -> AgentResult:
        messages = [{"role": "user", "content": INSTRUCTIONS + prompt}]
        reply = ""
        seen = set()
        for step in range(self.max_steps):
            reply = self.chat(messages, make_seed(seed, step), min(contract.max_tokens, 200))
            action = _ACTION.search(reply)
            if action:
                reply = reply[:action.end()]    # drop everything after the first action
            messages.append({"role": "assistant", "content": reply})

            if action:
                key = (action[1].lower(), action[2].strip())
                if key in seen:
                    observation = "You already did that. Read a new file or give the final answer."
                else:
                    observation = self._apply(*key)
                seen.add(key)
            else:
                answer = contract.parse(reply)
                if answer is not None:
                    return AgentResult(reply, answer, step + 1, "answered", messages)
                observation = "No action or final answer found. Follow the format."
            if step >= self.max_steps - 3:
                observation += "\nYou are almost out of steps. Give the FINAL answer now, in the required format."
            messages.append({"role": "user", "content": observation})
        return AgentResult(reply, None, self.max_steps, "max_steps", messages)

    def _apply(self, name: str, arg: str) -> str:
        arg = arg.strip()
        if name == "calc":
            if not re.fullmatch(r"-?\s*\d+(\s*[+-]\s*\d+)*", arg):
                return "Use only whole numbers with + and -."
            total = sum(int(t.replace(" ", "")) for t in re.findall(r"[+-]?\s*\d+", arg))
            return f"Result: {total}"
        if name == "list":
            return "Files: " + ", ".join(sorted(self.files))
        if arg in self.files:
            return f"Contents of {arg}:\n{self.files[arg]}"
        return f"No file named {arg!r}. Use ACTION: list."