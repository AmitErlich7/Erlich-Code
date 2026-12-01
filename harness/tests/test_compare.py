import json
import tempfile

import httpx
import pytest

from erlich_code.cli import main

ORIGINAL = b"a = 1\nprint(a)\n"
WHOLE = "```python\na = 2\nprint(a)\n```"
DIFF = "```diff\n--- a/main.py\n+++ b/main.py\n@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n print(a)\n```"
BAD_DIFF = DIFF.replace("-a = 1", "-a = 100")

# Passes when the program given to it prints 2
CHECK = """
import subprocess, sys
done = subprocess.run([sys.executable, sys.argv[1]], capture_output=True, text=True)
sys.exit(0 if done.stdout == "2\\n" else 1)
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "main.py").write_bytes(ORIGINAL)
    (tmp_path / "check.py").write_text(CHECK, encoding="utf-8")
    copies = tmp_path / "copies"
    copies.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(copies))
    return tmp_path


@pytest.fixture
def compare(project, typed):
    """Run a comparison where the model gives these answers in order."""

    def run(*answers, replies=("make a two", "y", "y")):
        typed(*replies)
        sent = []
        remaining = iter(answers)

        def handle(request):
            sent.append(json.loads(request.content)["messages"])
            answer = next(remaining)
            if isinstance(answer, int):
                return httpx.Response(answer, json={"error": {"message": "busy"}})
            body = {
                "choices": [{"message": {"content": answer}}],
                "usage": {"completion_tokens": 10, "cost": 0.001},
            }
            return httpx.Response(200, json=body)

        argv = ["--workspace", str(project / "ws"), "--model", "vendor/model"]
        argv += ["--compare", str(project / "check.py")]
        code = main(argv, transport=httpx.MockTransport(handle))
        return code, sent

    return run


def row(capsys_out, mode):
    """The table row for a mode, split into its columns."""
    table = capsys_out.split("Comparison for")[1]
    line = next(line for line in table.splitlines() if line.startswith(mode))
    return [column.strip() for column in line[len(mode) :].split("|") if column.strip()]


def test_compares_both_ways_on_identical_copies(project, compare, capsys):
    code, sent = compare(WHOLE, DIFF)

    out = capsys.readouterr().out
    assert code == 0
    assert [messages[1]["content"].split("\n")[0] for messages in sent] == [
        "Current main.py:",
        "Current main.py:",
    ]
    assert "entire" in sent[0][1]["content"]
    assert "unified diff" in sent[1][0]["content"]
    for mode in ("whole file", "diff"):
        edit, test, attempts, tokens, seconds, cost = row(out, mode)
        assert (edit, test, attempts, tokens, cost) == (
            "applied",
            "passed",
            "1",
            "10",
            "$0.001000",
        )
    assert (project / "ws" / "main.py").read_bytes() == ORIGINAL


def test_shows_what_changed_before_asking_to_run_it(compare, capsys):
    compare(WHOLE, DIFF)

    out = capsys.readouterr().out
    assert out.count("-a = 1\n+a = 2\n") == 2


def test_retries_once_and_adds_up_both_calls(compare, capsys):
    code, sent = compare(WHOLE, BAD_DIFF, DIFF)

    edit, test, attempts, tokens, seconds, cost = row(capsys.readouterr().out, "diff")
    assert (edit, test, attempts, tokens, cost) == (
        "applied",
        "passed",
        "2",
        "20",
        "$0.002000",
    )
    assert sent[2][2] == {"role": "assistant", "content": BAD_DIFF}
    assert "does not apply" in sent[2][3]["content"]


def test_keeps_every_reply_beside_its_copy(project, compare):
    compare(WHOLE, BAD_DIFF, DIFF)

    (folder,) = (project / "copies").iterdir()
    saved = {
        path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8")
        for path in folder.rglob("reply-*.txt")
    }
    assert saved == {
        "whole-file/reply-1.txt": WHOLE,
        "diff/reply-1.txt": BAD_DIFF,
        "diff/reply-2.txt": DIFF,
    }


def test_a_patch_that_never_applies_is_a_failed_edit(compare, capsys):
    compare(WHOLE, BAD_DIFF, BAD_DIFF, replies=("make a two", "y"))

    edit, test, attempts, *_ = row(capsys.readouterr().out, "diff")
    assert (edit, test, attempts) == ("FAILED", "failed edit", "2")


def test_reports_a_test_that_fails(compare, capsys):
    compare(WHOLE.replace("a = 2", "a = 3"), DIFF)

    assert row(capsys.readouterr().out, "whole file")[:2] == ["applied", "FAILED"]


def test_does_not_run_code_the_user_declines(compare, capsys):
    compare(WHOLE, DIFF, replies=("make a two", "n", ""))

    out = capsys.readouterr().out
    assert row(out, "whole file")[1] == "not run"
    assert row(out, "diff")[1] == "not run"


def test_marks_totals_unavailable_after_a_failed_call(compare, capsys):
    compare(429, WHOLE, DIFF)

    edit, test, attempts, tokens, seconds, cost = row(
        capsys.readouterr().out, "whole file"
    )
    assert (edit, attempts, tokens, cost) == (
        "applied",
        "2",
        "unavailable",
        "unavailable",
    )


def test_the_check_runs_without_the_api_key(project, compare, capsys):
    (project / "check.py").write_text(
        "import os, sys\nsys.exit('OPENROUTER_API_KEY' in os.environ)\n",
        encoding="utf-8",
    )

    compare(WHOLE, DIFF)

    assert row(capsys.readouterr().out, "diff")[1] == "passed"


@pytest.mark.parametrize(
    "problem, reason",
    [
        ("no target", "needs an existing file"),
        ("no check", "Test file not found"),
        ("check inside", "outside the workspace"),
    ],
)
def test_refuses_to_start_when_something_is_wrong(
    project, capsys, openrouter, problem, reason
):
    workspace = project / "ws"
    check = project / "check.py"
    if problem == "no target":
        (workspace / "main.py").unlink()
    elif problem == "no check":
        check.unlink()
    else:
        check = workspace / "check.py"
        check.write_text("", encoding="utf-8")
    fake = openrouter()
    argv = ["--workspace", str(workspace), "--model", "vendor/model"]

    code = main([*argv, "--compare", str(check)], transport=fake)

    assert code == 2
    assert reason in capsys.readouterr().err
    assert fake.requests == []
