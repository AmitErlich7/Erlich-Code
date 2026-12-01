import json

import httpx
import pytest

from erlich_code import cli
from erlich_code.cli import main
from erlich_code.runner import Report
from erlich_code.tools import DEFINITIONS, Tools

DIFF = (
    "--- a/main.py\n+++ b/main.py\n@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n print(a)\n"
)
SECOND_DIFF = DIFF.replace("a = 2", "a = 3").replace("-a = 1", "-a = 2")


def passed():
    return Report("passed", 30, exit_code=0, ran=3, passed=3, output="OK-output")


def failed():
    return Report(
        "failed",
        30,
        exit_code=1,
        ran=3,
        passed=2,
        failed=1,
        failures=[("test_x.T.test_a", "AssertionError: 1 != 2")],
        output="TRACEBACK-output",
    )


def unverified():
    return Report("unverified", 30, "no tests ran", exit_code=5)


def call(call_id, name, arguments):
    function = {"name": name, "arguments": arguments}
    return {"id": call_id, "type": "function", "function": function}


def asks(call_id, name, **arguments):
    calls = [call(call_id, name, json.dumps(arguments))]
    return {"role": "assistant", "content": None, "tool_calls": calls}


READ = asks("r", "read_file", path="main.py")
APPLY = asks("a1", "apply_diff", path="main.py", diff=DIFF)
APPLY_AGAIN = asks("a2", "apply_diff", path="main.py", diff=SECOND_DIFF)
RUN = asks("t", "run_tests")
DONE = {"role": "assistant", "content": "Done."}


@pytest.fixture
def session(tmp_path, monkeypatch):
    """Run one request with scripted model replies and scripted test results."""
    (tmp_path / "main.py").write_bytes(b"a = 1\nprint(a)\n")

    def go(replies, reports=(), extra=("--auto",)):
        replies = iter(replies)
        reports = iter(reports)
        requests = iter(["make a two"])
        seen = {"sent": [], "runs": []}

        def run_tests(workspace, timeout):
            seen["runs"].append((workspace, timeout, (workspace / "main.py").read_text()))
            return next(reports)

        def handle(request):
            seen["sent"].append(json.loads(request.content))
            body = {"choices": [{"message": next(replies)}]}
            return httpx.Response(200, json=body)

        monkeypatch.setattr(cli, "run_tests", run_tests)
        monkeypatch.setattr("builtins.input", lambda p="": next(requests, ""))
        argv = ["--workspace", str(tmp_path), "--model", "vendor/model", *extra]
        assert main(argv, transport=httpx.MockTransport(handle)) == 0
        return seen

    return go


def result_of(seen, call_id):
    messages = seen["sent"][-1]["messages"]
    return next(m["content"] for m in messages if m.get("tool_call_id") == call_id)


def test_offers_a_test_tool_without_arguments():
    tool = DEFINITIONS[2]["function"]

    assert tool["name"] == "run_tests"
    assert tool["parameters"]["required"] == []


@pytest.mark.parametrize("arguments", ["", "{}"])
def test_the_test_tool_accepts_empty_arguments(tmp_path, arguments):
    tools = Tools(tmp_path, lambda path, diff: True, passed)

    assert "Result: PASSED" in tools.run("run_tests", arguments)


def test_returns_the_failure_output_and_exit_status_to_the_model(session, capsys):
    seen = session([RUN, DONE], [failed()])

    result = result_of(seen, "t")
    assert "python -B -m unittest discover -s tests -v" in result
    assert "test_x.T.test_a: AssertionError: 1 != 2" in result
    assert "Exit status: 1" in result
    assert "TRACEBACK-output" in result
    out = capsys.readouterr().out
    assert "2 passed, 1 failed (3 run)" in out
    assert "test_x.T.test_a: AssertionError: 1 != 2" in out


def test_runs_the_whole_suite_after_an_edit(session, capsys):
    seen = session([READ, APPLY, DONE], [passed()])

    ((workspace, timeout, content),) = seen["runs"]
    assert (timeout, content) == (30, "a = 2\nprint(a)\n")
    assert result_of(seen, "a1").startswith("Applied the diff to main.py.")
    assert "Result: PASSED" in result_of(seen, "a1")
    out = capsys.readouterr().out
    assert "Edit verified: all 3 tests passed." in out


def test_lets_the_model_repair_a_failing_edit(session, capsys):
    seen = session([READ, APPLY, APPLY_AGAIN, DONE], [failed(), passed()])

    assert len(seen["runs"]) == 2
    assert "AssertionError: 1 != 2" in result_of(seen, "a1")
    out = capsys.readouterr().out
    assert "Edit verified: all 3 tests passed." in out


def test_does_not_report_success_while_tests_fail(session, capsys):
    session([READ, APPLY, DONE], [failed()])

    out = capsys.readouterr().out
    assert "Edit NOT successful: 1 test(s) failing." in out
    assert "Edit verified" not in out


def test_says_when_an_edit_is_unverified(session, capsys):
    session([READ, APPLY, DONE], [unverified()])

    out = capsys.readouterr().out
    assert "Result: UNVERIFIED, no tests ran" in out
    assert "Edit unverified: no tests ran." in out


def test_checks_the_edit_even_at_the_call_limit(session, capsys):
    session([READ, APPLY], [passed()], extra=("--auto", "--max-calls", "2"))

    out = capsys.readouterr().out
    assert "Stopped: reached the call limit." in out
    assert "Edit verified" in out


def test_no_edit_means_no_automatic_run(session, capsys):
    seen = session([READ, DONE])

    assert seen["runs"] == []
    assert "Edit" not in capsys.readouterr().out


def test_passes_the_chosen_timeout(session):
    seen = session([RUN, DONE], [passed()], extra=("--test-timeout", "5"))

    assert seen["runs"][0][1] == 5


def test_a_whole_file_edit_is_tested_too(tmp_path, session, capsys):
    (tmp_path / "tests").mkdir()
    whole = {"role": "assistant", "content": "```python\na = 2\n```"}

    seen = session([whole], [failed()], extra=("--whole-file",))

    assert len(seen["runs"]) == 1
    assert "Edit NOT successful: 1 test(s) failing." in capsys.readouterr().out
