#this script turns the model's output into clean answer

import re

#The FINAL label as models actually write it, not only the exact "FINAL: ":
#any letter case ("Final:"), markdown around the label or the value ("**FINAL:** 4", "**Final: 3**",
#"__FINAL__:", "`FINAL: B`") and a bracket before the value ("FINAL: <5>", "[18]", "(c)").
#It must not be the end of a longer word, so "semifinal:" is not a label.
_MARKUP = r"[*_`]*"
_LABEL = rf"(?<![A-Za-z0-9])FINAL{_MARKUP}\s*:\s*{_MARKUP}\s*[<\[(]?\s*"

_FINAL = re.compile(_LABEL + r"\$?\s*(-?[\d,]*\.?\d+)", re.I) #extracts the final numerical answer from the model's output

def parse_final_numeric(text: str) -> str | None:
    """Extract the FINAL answer and canonicalize to an integer string."""
    m = _FINAL.search(text or "")
    if not m:
        return None
    num = m.group(1).replace(",","") #remove commas
    try:
        val = float(num)
    except ValueError:
        return None
    return str(int(val)) if val == int(val) else None

def truncate_report(text: str, max_tokens: int = 120) -> str:
    """Truncate the report to a maximum number of tokens."""
    words = text.split()
    return " ".join(words[:max_tokens])



#extracts the final option letter from the model's output. A letter followed by ", <capital letter>"
#is an echo of the template line "FINAL: <A, B, C, or D>", not an answer, so that match is skipped
_FINAL_MCQ = re.compile(_LABEL + r"([A-D])\b(?!(?-i:\s*,\s*[A-D]\b))", re.I)

def parse_final_mcq(text: str) -> str | None:
    """Extract the FINAL answer and canonicalize to an option letter A-D."""
    m = _FINAL_MCQ.search(text or "")
    return m.group(1).upper() if m else None

_FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\r?\n(.*?)(?:```|\Z)", re.S | re.I) #a fenced code block (the closing fence may be cut off)

def parse_final_code(text: str) -> str | None:
    """Extract the candidate program: the first fenced block that holds a function definition."""
    blocks = [b.rstrip() + "\n" for b in _FENCE.findall(text or "") if b.strip()]
    for block in blocks:
        if re.search(r"^\s*def\s+\w+\s*\(", block, re.M):
            return block
    return None

def truncate_code_report(text: str, max_tokens: int = 512) -> str:
    """Truncate to a maximum number of tokens while keeping newlines and indentation,
       which truncate_report would flatten and which Python code depends on."""
    words = list(re.finditer(r"\S+", text))
    if len(words) <= max_tokens:
        return text
    return text[:words[max_tokens - 1].end()]
