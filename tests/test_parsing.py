"""FINAL-line parsing, including the formatting models produce around it. No model needed."""
import pytest

from src.parsing import parse_final_mcq, parse_final_numeric

@pytest.mark.parametrize("text,expected", [
    #the plain contract
    ("FINAL: 18\nCONF: 90", "18"),
    ("FINAL: $1,234\nCONF: 80", "1234"),
    ("FINAL: -7", "-7"),
    ("FINAL: 18.00", "18"),
    ("FINAL: 18.5", None),  #not an integer
    ("no answer here", None),
    #manager replies from qwen2.5:1.5b on GSM8K that the strict parser rejected
    ("**FINAL:** 4\n**CONF:** 100\n**RATIONALE:** The problem states", "4"),
    ("**Final: 3**\n**CONF: 95**\n**RATIONALE:**", "3"),
    ("### Approach: Set up equation in x **STEPS:** 1. Define the variable "
     "### Format: **FINAL:** <5> **CONF:** <100>", "5"),
    #other markdown, case and bracket variants
    ("FINAL: **18**", "18"),
    ("__FINAL__: 18", "18"),
    ("final: 18", "18"),
    ("FINAL: [18]", "18"),
    ("`FINAL: 18`", "18"),
    #an echoed template line is skipped in favour of the real answer
    ("FINAL: <integer>\nFINAL: 7", "7"),
    #a word that only ends in "final" is not the label
    ("semifinal: 3", None),
])
def test_parse_final_numeric(text, expected):
    assert parse_final_numeric(text) == expected

@pytest.mark.parametrize("text,expected", [
    ("FINAL: B\nCONF: 80", "B"),
    ("**FINAL:** C\n**CONF:** 90", "C"),
    ("**Final: d**", "D"),
    ("FINAL: **[A]**", "A"),
    ("`FINAL: B`", "B"),
    #the template line "FINAL: <A, B, C, or D>" echoed back is not an answer
    ("FINAL: <A, B, C, or D>", None),
    ("FINAL: <A, B, C, or D>\nCONF: <0-100>\nFINAL: C", "C"),
    #a comma after the letter is fine when what follows is prose, not another option
    ("FINAL: B, a strong distractor is C", "B"),
    ("FINAL: E", None),
    ("semifinal: A", None),
])
def test_parse_final_mcq_formatting(text, expected):
    assert parse_final_mcq(text) == expected
