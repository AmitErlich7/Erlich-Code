import json

import pytest

from erlich_code.runner import Report
from erlich_code.tools import DEFINITIONS, Tools

ORIGINAL = b"a = 1\nprint(a)\n"
DIFF = "--- a/main.py\n+++ b/main.py\n@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n print(a)\n"


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "ws"
    folder.mkdir()
    (folder / "main.py").write_bytes(ORIGINAL)
    (folder / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "outside.py").write_text("private = True\n", encoding="utf-8")
    return folder


class Approver:
    def __init__(self):
        self.answer = True
        self.asked = []

    def __call__(self, path, diff):
        self.asked.append((path, diff))
        return self.answer


@pytest.fixture
def approve():
    return Approver()


@pytest.fixture
def tools(workspace, approve):
    return Tools(workspace, approve, lambda: Report("passed", 30, passed=1))


def read(tools, path="main.py"):
    return tools.run("read_file", json.dumps({"path": path}))


def apply(tools, diff=DIFF, path="main.py"):
    return tools.run("apply_diff", json.dumps({"path": path, "diff": diff}))


def test_offers_the_file_tools_first():
    functions = [definition["function"] for definition in DEFINITIONS[:2]]

    assert [f["name"] for f in functions] == ["read_file", "apply_diff"]
    assert functions[0]["parameters"]["required"] == ["path"]
    assert functions[1]["parameters"]["required"] == ["path", "diff"]


def test_reads_a_file(tools):
    assert read(tools) == "a = 1\nprint(a)\n"


@pytest.mark.parametrize(
    "path",
    ["../outside.py", "..\\outside.py", ".env", "sub/main.py", "main.py:stream", ""],
)
def test_reads_only_plain_files_in_the_workspace(tools, path):
    result = read(tools, path)

    assert result.startswith("Error:")
    assert "private" not in result and "SECRET" not in result


def test_rejects_an_absolute_path_outside(tools, workspace):
    assert read(tools, str(workspace.parent / "outside.py")).startswith("Error:")


def test_reports_a_missing_file(tools):
    assert read(tools, "nothing.py").startswith("Error:")


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("delete_file", '{"path": "main.py"}'),
        ("read_file", "not json"),
        ("read_file", '["main.py"]'),
        ("read_file", "{}"),
        ("read_file", '{"path": 5}'),
        ("apply_diff", '{"path": "main.py"}'),
    ],
)
def test_checks_the_request_before_running_it(tools, approve, workspace, name, arguments):
    assert tools.run(name, arguments).startswith("Error:")
    assert approve.asked == []
    assert (workspace / "main.py").read_bytes() == ORIGINAL


def test_applies_a_diff_after_reading_and_approval(tools, approve, workspace):
    read(tools)

    result = apply(tools)

    assert result.startswith("Applied the diff to main.py.")
    assert approve.asked == [("main.py", DIFF)]
    assert (workspace / "main.py").read_bytes() == b"a = 2\nprint(a)\n"


def test_a_second_diff_can_follow_the_first(tools, workspace):
    read(tools)
    apply(tools)

    again = DIFF.replace("a = 2", "a = 3").replace("-a = 1", "-a = 2")

    assert apply(tools, again).startswith("Applied")
    assert (workspace / "main.py").read_bytes() == b"a = 3\nprint(a)\n"


def test_will_not_edit_a_file_that_was_not_read(tools, approve, workspace):
    assert "Read main.py first" in apply(tools)
    assert approve.asked == []
    assert (workspace / "main.py").read_bytes() == ORIGINAL


def test_will_not_edit_a_file_that_changed_since_it_was_read(tools, workspace):
    read(tools)
    (workspace / "main.py").write_bytes(b"edited by hand\n")

    assert "changed since it was read" in apply(tools)
    assert (workspace / "main.py").read_bytes() == b"edited by hand\n"


def test_a_declined_diff_changes_nothing(tools, approve, workspace):
    approve.answer = False
    read(tools)

    assert "declined" in apply(tools)
    assert (workspace / "main.py").read_bytes() == ORIGINAL


def test_a_diff_that_does_not_apply_is_not_offered(tools, approve, workspace):
    read(tools)

    result = apply(tools, DIFF.replace("-a = 1", "-a = 100"))

    assert result.startswith("Error:") and "does not apply" in result
    assert approve.asked == []
    assert (workspace / "main.py").read_bytes() == ORIGINAL


def test_refuses_a_very_large_file(tools, workspace):
    (workspace / "big.py").write_text("x" * 200_001, encoding="utf-8")

    assert "too large" in read(tools, "big.py")
