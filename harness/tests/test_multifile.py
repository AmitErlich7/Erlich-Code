import json

import httpx
import pytest

from erlich_code.cli import main
from erlich_code.runner import Report
from erlich_code.tools import Tools, project_files

REQUEST = "Stop treating a blank payer name as a person"
DIFF = (
    "--- a/shares/ledger.py\n+++ b/shares/ledger.py\n"
    "@@ -1,3 +1,3 @@\n def total(rows):\n-    return 1\n+    return 2\n \n"
)


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "ws"
    (folder / "shares").mkdir(parents=True)
    (folder / "tests").mkdir()
    (folder / ".git").mkdir()
    (folder / "node_modules").mkdir()
    (folder / "shares" / "__pycache__").mkdir()
    (folder / "main.py").write_text("from shares import ledger\n", encoding="utf-8")
    (folder / "shares" / "ledger.py").write_text(
        "def total(rows):\n    return 1\n\n# Total is computed here\n", encoding="utf-8"
    )
    (folder / "tests" / "test_it.py").write_text("# total of rows\n", encoding="utf-8")
    (folder / ".env").write_text("total=SECRET\n", encoding="utf-8")
    (folder / ".git" / "config").write_text("total\n", encoding="utf-8")
    (folder / "node_modules" / "lib.py").write_text("total\n", encoding="utf-8")
    (folder / "shares" / "__pycache__" / "ledger.cpython-312.pyc").write_bytes(b"total")
    (folder / "key.pem").write_text("total\n", encoding="utf-8")
    (tmp_path / "outside.py").write_text("total = 'private'\n", encoding="utf-8")
    return folder


@pytest.fixture
def tools(workspace):
    return Tools(workspace, lambda path, diff: True, lambda: Report("passed", 30, passed=1))


def run(tools, name, **arguments):
    return tools.run(name, json.dumps(arguments))


def test_lists_source_files_in_folders_without_secrets_or_generated_files(tools):
    listing = run(tools, "list_files")

    assert listing.splitlines() == [
        "main.py (1 lines)",
        "shares/ledger.py (4 lines)",
        "tests/test_it.py (1 lines)",
    ]


def test_project_files_skips_links_that_leave_the_workspace(workspace, tmp_path):
    try:
        (workspace / "shares" / "escape").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not allowed here")

    assert "outside.py" not in " ".join(project_files(workspace.resolve()))


def test_searching_returns_path_line_and_text_for_each_hit(tools):
    result = run(tools, "search_text", text="TOTAL")

    assert result.splitlines() == [
        "shares/ledger.py:1: def total(rows):",
        "shares/ledger.py:4: # Total is computed here",
        "tests/test_it.py:1: # total of rows",
    ]


def test_search_never_looks_in_hidden_dependency_or_generated_files(tools):
    result = run(tools, "search_text", text="SECRET")

    assert result == "No matches for 'SECRET'."


def test_search_reports_when_there_are_too_many_hits(workspace, tools):
    (workspace / "many.py").write_text("hit\n" * 150, encoding="utf-8")

    result = run(tools, "search_text", text="hit")

    assert len(result.splitlines()) == 101
    assert "50 more" in result


def test_reads_a_range_of_lines_with_their_numbers(tools):
    result = run(tools, "read_lines", path="shares/ledger.py", start="2", end="4")

    assert result == (
        "shares/ledger.py lines 2-4 of 4:\n2:     return 1\n3: \n4: # Total is computed here"
    )


@pytest.mark.parametrize(
    "start, end", [("0", "2"), ("3", "2"), ("one", "2"), ("-1", "2"), ("9", "12")]
)
def test_rejects_a_line_range_that_makes_no_sense(tools, start, end):
    result = run(tools, "read_lines", path="shares/ledger.py", start=start, end=end)

    assert result.startswith("Error:")


@pytest.mark.parametrize(
    "path",
    [
        "../outside.py",
        "shares/../../outside.py",
        "shares//ledger.py",
        "/etc/passwd",
        ".env",
        ".git/config",
        "node_modules/lib.py",
        "shares/__pycache__/ledger.cpython-312.pyc",
        "key.pem",
        "shares\\ledger.py",
    ],
)
def test_reading_stays_inside_the_visible_workspace(tools, path):
    for name, extra in [("read_file", {}), ("read_lines", {"start": "1", "end": "1"})]:
        result = run(tools, name, path=path, **extra)

        assert result.startswith("Error:")
        assert "private" not in result and "SECRET" not in result


def test_edits_a_file_in_a_folder(tools, workspace):
    run(tools, "read_file", path="shares/ledger.py")

    result = run(tools, "apply_diff", path="shares/ledger.py", diff=DIFF)

    assert result.startswith("Applied the diff to shares/ledger.py.")
    assert "return 2" in (workspace / "shares" / "ledger.py").read_text(encoding="utf-8")


def test_a_diff_may_not_create_a_second_file(tools, workspace):
    run(tools, "read_file", path="shares/ledger.py")
    sneaky = DIFF + "--- /dev/null\n+++ b/shares/new.py\n@@ -0,0 +1 @@\n+x = 1\n"

    result = run(tools, "apply_diff", path="shares/ledger.py", diff=sneaky)

    assert result.startswith("Error:")
    assert not (workspace / "shares" / "new.py").exists()


def test_a_request_alone_is_enough_to_start_in_a_multi_file_project(
    workspace, monkeypatch
):
    sent = []
    replies = iter(
        [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "s1", "type": "function", "function": {
                    "name": "search_text", "arguments": json.dumps({"text": "total"})}}
            ]},
            {"role": "assistant", "content": "Done."},
        ]
    )

    def handle(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": next(replies)}]})

    requests = iter([REQUEST])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(requests, ""))
    argv = ["--workspace", str(workspace), "--model", "vendor/model"]

    assert main(argv, transport=httpx.MockTransport(handle)) == 0

    # Neither a file name nor any code is in the prompt, only the request
    assert [m["content"] for m in sent[0]["messages"][1:]] == [REQUEST]
    answer = sent[1]["messages"][-1]
    assert answer["role"] == "tool" and "shares/ledger.py:1:" in answer["content"]
