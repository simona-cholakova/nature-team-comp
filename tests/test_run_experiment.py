"""run_experiment.py end to end on a made-up benchmark with the canned model: the paper's sweep,
DOT teams next to the single baseline, resuming, and the guards. No model or network needed."""
import json
from pathlib import Path

import pytest

import run_experiment
from src.contracts import NUMERIC
from src.dot_teams import load_dot

ITEMS = [{"item_id": f"toy-{i}", "question": f"question {i}", "gold": "7"} for i in range(2)]
TEAM = "digraph duo {{ a [role=worker, stage=generate]; b [role=worker, stage=generate]; " \
       "m [role={role}, final=true]; a -> m; b -> m; }}"

@pytest.fixture
def toy(monkeypatch, tmp_path):
    """A made-up task 'toy', run inside an empty folder so results/ is fresh."""
    monkeypatch.setattr(run_experiment, "TASKS", {"toy": (lambda n: ITEMS[:n], NUMERIC)})
    monkeypatch.chdir(tmp_path)
    (tmp_path / "duo.dot").write_text(TEAM.format(role="manager"))
    return tmp_path

def rows(folder: Path) -> list[dict]:
    return [json.loads(line) for line in (folder / "results" / "toy_dev.jsonl").read_text().splitlines()]

def test_without_dot_files_the_paper_sweep_runs():
    configs = run_experiment.make_configs([])
    assert len(configs) == 64 and configs[0].name == "single" #single + 8 architectures x 8 budgets, Diamond from N=3
    assert all(c.fingerprint is None for c in configs)

def test_example_team_files_load():
    paths = list((Path(__file__).parent.parent / "teams").glob("*.dot"))
    assert paths
    for path in paths:
        load_dot(path)

def test_a_dot_team_runs_next_to_the_single_baseline(toy, calls):
    run_experiment.main(["toy", "duo.dot"])
    got = rows(toy)
    assert [(r["architecture"], r["n"]) for r in got] == [("single", 1)] * 2 + [("duo", 3)] * 2
    assert len(calls) == 2 * 1 + 2 * 3 #two items: one call for single, three for the team
    assert all(r["Y"] == 1 and r["task"] == "toy" for r in got) #the canned answer 7 is the gold one
    assert all("team_sha" in r for r in got if r["architecture"] == "duo")

def test_a_second_run_resumes_without_calls(toy, calls):
    run_experiment.main(["toy", "duo.dot"])
    calls.clear()
    run_experiment.main(["toy", "duo.dot"])
    assert calls == [] and len(rows(toy)) == 4

def test_drawing_changes_do_not_count_as_a_changed_team(toy, calls):
    run_experiment.main(["toy", "duo.dot"])
    (toy / "duo.dot").write_text(TEAM.format(role="manager").replace("m [", "// a comment\n m [color=red, "))
    run_experiment.main(["toy", "duo.dot"]) #still the same team: resumes

def test_a_changed_team_is_not_mixed_with_its_old_rows(toy, calls):
    run_experiment.main(["toy", "duo.dot"])
    (toy / "duo.dot").write_text(TEAM.format(role="synthesizer")) #a different team under the same name
    with pytest.raises(SystemExit, match="the team 'duo' changed since its rows"):
        run_experiment.main(["toy", "duo.dot"])

def test_a_dot_team_cannot_take_a_builtin_name(toy, calls):
    (toy / "star.dot").write_text(TEAM.replace("duo", "star").format(role="manager"))
    with pytest.raises(SystemExit, match="called 'star' like a built-in architecture"):
        run_experiment.main(["toy", "star.dot"])

def test_two_files_with_one_name_are_refused(toy, calls):
    (toy / "copy.dot").write_text(TEAM.format(role="manager")) #also digraph duo
    with pytest.raises(SystemExit, match="two team files are both called 'duo'"):
        run_experiment.main(["toy", "duo.dot", "copy.dot"])

def test_a_broken_team_file_stops_before_any_call(toy, calls):
    (toy / "bad.dot").write_text("digraph bad { w [role=worker, stgae=generate, final=true]; }")
    with pytest.raises(SystemExit, match="did you mean 'stage'"):
        run_experiment.main(["toy", "bad.dot"])
    assert calls == []

def test_an_unknown_task_is_named(toy):
    with pytest.raises(SystemExit, match=r"unknown task\(s\) \['gsm9k'\]"):
        run_experiment.main(["gsm9k"])
