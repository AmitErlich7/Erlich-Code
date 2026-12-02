import json
import subprocess
from pathlib import Path

import httpx
import pytest

from erlich_code import bakeoff
from erlich_code.bakeoff import BakeoffError, Row
from erlich_code.runner import Report
from test_agent import APPLY, DONE, ORIGINAL, READ


def git(folder, *arguments):
    subprocess.run(
        ["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", "commit.gpgsign=false", *arguments],
        check=True, capture_output=True,
    )  # fmt: skip


@pytest.fixture
def repo(tmp_path):
    """A repository whose demo/ folder holds main.py, plus an ignored file."""
    root = tmp_path / "repo"
    (root / "demo").mkdir(parents=True)
    (root / "demo" / "main.py").write_bytes(ORIGINAL)
    (root / ".gitignore").write_text("secret.txt\n")
    git(root, "init", "-q")
    git(root, "config", "core.autocrlf", "false")  # keep the bytes as written
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "start")
    return root


@pytest.fixture
def check(tmp_path):
    script = tmp_path / "checks" / "acceptance.py"
    script.parent.mkdir()
    script.write_text("import sys\n")
    return script


# Choosing the models


def test_models_from_one_family_are_refused():
    assert bakeoff.different_families(["openai/gpt-5", "openai/gpt-5-mini"])


def test_a_leading_tilde_is_not_part_of_the_family():
    assert bakeoff.vendor("~deepseek/deepseek-v4-flash-latest") == "deepseek"
    assert bakeoff.different_families(["~deepseek/a", "google/b"]) is None


# The clean copy


def test_the_copy_holds_what_was_committed_not_what_is_on_disk(repo, tmp_path):
    (repo / "demo" / "main.py").write_bytes(b"edited after the commit\n")
    (repo / "demo" / "secret.txt").write_text("key")
    (repo / "demo" / "new.py").write_text("untracked")

    bakeoff.copy_revision(repo / "demo", "HEAD", tmp_path / "copy")

    assert sorted(p.name for p in (tmp_path / "copy").iterdir()) == ["main.py"]
    assert (tmp_path / "copy" / "main.py").read_bytes() == ORIGINAL


def test_a_revision_that_does_not_exist_is_reported(repo, tmp_path):
    with pytest.raises(BakeoffError, match="git"):
        bakeoff.copy_revision(repo / "demo", "nope", tmp_path / "copy")


# The acceptance run


class Docker:
    def __init__(self, monkeypatch, code=0, out="", err=""):
        self.commands = []
        self.mounts = {}
        done = subprocess.CompletedProcess([], code, out, err)

        def run(command, **options):
            self.commands.append(command)
            if command[1] == "run":
                # Read the folder while it exists, before the temporary copy goes
                for i, part in enumerate(command):
                    if part == "--mount":
                        source = command[i + 1].split("source=")[1].split(",")[0]
                        self.mounts[command[i + 1]] = Path(source).exists()
            return done

        monkeypatch.setattr(bakeoff.subprocess, "run", run)


def test_the_acceptance_test_runs_in_the_locked_down_container(
    tmp_path, check, monkeypatch
):
    (tmp_path / "version").mkdir()
    docker = Docker(monkeypatch)

    result = bakeoff.run_acceptance(tmp_path / "version", check, 30)

    assert result == ("passed", "")
    command = docker.commands[0]
    for option in ("--network", "none", "--read-only", "--cap-drop", "ALL"):
        assert option in command
    assert any(f"source={check}" in part and part.endswith("readonly") for part in command)
    assert command[-2:] == [bakeoff.CHECK_PATH, "/work/splitter.py"]


def test_a_failing_acceptance_test_gives_its_reason(tmp_path, check, monkeypatch):
    (tmp_path / "version").mkdir()
    Docker(monkeypatch, code=1, out="unexpected output: ['x']\n")

    assert bakeoff.run_acceptance(tmp_path / "version", check, 30) == (
        "failed", "unexpected output: ['x']",
    )


def test_a_docker_failure_is_could_not_run_not_a_failed_program(
    tmp_path, check, monkeypatch
):
    (tmp_path / "version").mkdir()
    Docker(monkeypatch, code=125, err="daemon not running")

    status, detail = bakeoff.run_acceptance(tmp_path / "version", check, 30)

    assert status == "could not run" and "daemon" in detail


# The whole comparison


def reply(message, tokens, cost):
    return {"choices": [{"message": message}], "usage": {"completion_tokens": tokens, "cost": cost}}


class Models(httpx.MockTransport):
    """Answers each model with its own script, by the model named in the request."""

    def __init__(self, scripts):
        self.scripts = {model: iter(replies) for model, replies in scripts.items()}
        self.asked = []

        def handle(request):
            body = json.loads(request.content)
            self.asked.append(body["model"])
            return httpx.Response(200, json=next(self.scripts[body["model"]]))

        super().__init__(handle)


@pytest.fixture
def stubs(monkeypatch):
    """Visible tests pass; the acceptance test passes only for the first model."""
    passed = Report("passed", 30, exit_code=0, ran=1, passed=1)
    monkeypatch.setattr(bakeoff, "run_tests", lambda folder, timeout: passed)

    def acceptance(folder, script, timeout):
        if "model-a" in folder.name:
            return "passed", ""
        return "failed", "unexpected output"

    monkeypatch.setattr(bakeoff, "run_acceptance", acceptance)


def run(repo, check, tmp_path, transport, models=("a/model-a", "b/model-b"), **options):
    return bakeoff.run_bakeoff(
        "key", list(models), "make a two", repo / "demo", "HEAD", check,
        tmp_path / "out", options.pop("max_calls", 8), 30, transport=transport, **options,
    )


def test_each_model_gets_its_own_clean_copy_and_one_row(repo, check, tmp_path, stubs, capsys):
    transport = Models(
        {
            "a/model-a": [reply(READ, 10, 0.01), reply(APPLY, 20, 0.02), reply(DONE, 5, 0.01)],
            "b/model-b": [reply(READ, 7, None), reply(DONE, 3, None)],
        }
    )

    rows = run(repo, check, tmp_path, transport)

    first, second = rows
    assert (first.calls, first.tokens, first.stopped) == (3, 35, "the model finished")
    assert first.cost == pytest.approx(0.04)
    assert first.acceptance == "passed"
    assert (second.calls, second.tokens, second.cost) == (2, 10, None)
    assert second.acceptance == "failed: unexpected output"
    # The first model's edit is saved in its own folder and did not reach the other
    assert (first.folder / "main.py").read_bytes() != ORIGINAL
    assert (second.folder / "main.py").read_bytes() == ORIGINAL
    assert (repo / "demo" / "main.py").read_bytes() == ORIGINAL
    out = capsys.readouterr().out
    assert "a/model-a" in out and "b/model-b" in out
    assert "Call limit: 8" in out


def test_the_table_has_one_row_per_model_and_marks_what_is_unavailable(
    repo, check, tmp_path, stubs, capsys
):
    transport = Models(
        {"a/model-a": [reply(DONE, 4, 0.5)], "b/model-b": [reply(DONE, 6, None)]}
    )

    run(repo, check, tmp_path, transport)

    lines = capsys.readouterr().out.splitlines()
    head = next(line for line in lines if line.startswith("Model ") and "Cost" in line)
    rows = [
        line for line in lines
        if line.startswith(("a/model-a ", "b/model-b ")) and "stopped" not in line
    ]
    assert len(rows) == 2
    for title in ("Visible tests", "Acceptance", "Calls", "Time", "Out tokens", "Cost"):
        assert title in head
    assert "unavailable" in rows[1] and "$0.5000" in rows[0]


def test_both_models_use_the_same_call_limit_and_the_reason_is_reported(
    repo, check, tmp_path, stubs, capsys
):
    transport = Models(
        {
            "a/model-a": [reply(READ, 1, 0.0), reply(READ, 1, 0.0), reply(READ, 1, 0.0)],
            "b/model-b": [reply(READ, 1, 0.0), reply(READ, 1, 0.0), reply(READ, 1, 0.0)],
        }
    )

    rows = run(repo, check, tmp_path, transport, max_calls=2)

    assert [row.calls for row in rows] == [2, 2]
    assert transport.asked.count("a/model-a") == 2
    assert "a/model-a stopped because reached the call limit." in capsys.readouterr().out


def test_a_model_that_fails_is_recorded_and_the_next_one_still_runs(
    repo, check, tmp_path, stubs
):
    def handle(request):
        if json.loads(request.content)["model"] == "a/model-a":
            return httpx.Response(500, json={"error": {"message": "down"}})
        return httpx.Response(200, json=reply(DONE, 2, 0.1))

    rows = run(repo, check, tmp_path, httpx.MockTransport(handle))

    assert rows[0].stopped == "a model call failed" and rows[0].tokens is None
    assert rows[1].stopped == "the model finished"


def test_a_crash_inside_one_run_is_recorded_not_raised(
    repo, check, tmp_path, stubs, monkeypatch
):
    def crash(*arguments, **options):
        raise RuntimeError("boom")

    monkeypatch.setattr(bakeoff, "run_agent", crash)

    rows = run(repo, check, tmp_path, None)

    assert all(row.stopped == "crashed: RuntimeError: boom" for row in rows)
    assert all(row.acceptance != "not run" for row in rows)  # still checked


def test_the_acceptance_test_inside_the_workspace_is_refused(repo, tmp_path, stubs):
    inside = repo / "demo" / "acceptance.py"
    inside.write_text("")

    with pytest.raises(BakeoffError, match="outside the workspace"):
        run(repo, inside, tmp_path, None)


def test_models_from_the_same_family_are_refused_before_any_call(
    repo, check, tmp_path, stubs
):
    transport = Models({})

    with pytest.raises(BakeoffError, match="different families"):
        run(repo, check, tmp_path, transport, models=("a/one", "a/two"))

    assert transport.asked == []


def test_an_existing_output_folder_is_never_overwritten(repo, check, tmp_path, stubs):
    transport = Models({"a/model-a": [reply(DONE, 1, 0)], "b/model-b": [reply(DONE, 1, 0)]})
    run(repo, check, tmp_path, transport)

    with pytest.raises(BakeoffError, match="already exists"):
        run(repo, check, tmp_path, transport)


def test_the_trace_of_each_run_is_sent(repo, check, tmp_path, stubs):
    sent = []
    transport = Models({"a/model-a": [reply(DONE, 1, 0)], "b/model-b": [reply(DONE, 1, 0)]})

    run(repo, check, tmp_path, transport, send_trace=lambda trace: sent.append(trace.model))

    assert sent == ["a/model-a", "b/model-b"]


def test_a_row_records_a_missing_measurement_as_none():
    assert Row("a/b").seconds is None and Row("a/b").cost is None
