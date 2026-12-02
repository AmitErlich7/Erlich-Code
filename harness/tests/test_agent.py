import json

import httpx
import pytest

from erlich_code import cli
from erlich_code.cli import main
from erlich_code.runner import Report

ORIGINAL = b"a = 1\nprint(a)\n"
CHANGED = b"a = 2\nprint(a)\n"
DIFF = "--- a/main.py\n+++ b/main.py\n@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n print(a)\n"


def call(call_id, name, **arguments):
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {"id": call_id, "type": "function", "function": function}


def asks(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def says(text):
    return {"role": "assistant", "content": text}


READ = asks(call("c1", "read_file", path="main.py"))
APPLY = asks(call("c2", "apply_diff", path="main.py", diff=DIFF))
DONE = says("a is now 2.")


class Session:
    """A workspace with one file, a scripted model and a scripted user."""

    def __init__(self, workspace, monkeypatch):
        self.workspace = workspace
        self.target = workspace / "main.py"
        self.target.write_bytes(ORIGINAL)
        self.monkeypatch = monkeypatch
        report = Report("passed", 30, exit_code=0, ran=1, passed=1)
        monkeypatch.setattr(cli, "run_tests", lambda workspace, timeout: report)
        self.sent = []
        self.prompts = []

    def run(
        self, *replies, extra=(), answers=("y",), on_approval=None,
        requests=("make a two",),
    ):
        replies = iter(replies)
        answers = iter(answers)
        requests = iter(requests)

        def handle(request):
            self.sent.append(json.loads(request.content))
            reply = next(replies)
            if isinstance(reply, int):
                return httpx.Response(reply, json={"error": {"message": "busy"}})
            return httpx.Response(200, json={"choices": [{"message": reply}]})

        def typed(prompt=""):
            self.prompts.append(prompt)
            if prompt.startswith("Apply"):
                if on_approval:
                    on_approval()
                return next(answers)
            return next(requests, "")

        self.monkeypatch.setattr("builtins.input", typed)
        argv = ["--workspace", str(self.workspace), "--model", "vendor/model", *extra]
        assert main(argv, transport=httpx.MockTransport(handle)) == 0

    def tool_results(self):
        messages = self.sent[-1]["messages"]
        return {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}


@pytest.fixture
def session(tmp_path, monkeypatch):
    return Session(tmp_path, monkeypatch)


def test_offers_the_tools_and_sends_the_request_without_the_file(session):
    session.run(says("Nothing to do."))

    first = session.sent[0]
    names = [tool["function"]["name"] for tool in first["tools"]]
    system, user = first["messages"]
    assert names == [
        "read_file",
        "apply_diff",
        "run_tests",
        "list_files",
        "read_lines",
        "search_text",
        "semantic_search",
    ]
    assert "main.py" not in system["content"]
    assert user == {"role": "user", "content": "make a two"}


def test_reads_edits_and_finishes(session, capsys):
    session.run(READ, APPLY, DONE)

    out = capsys.readouterr().out
    assert session.target.read_bytes() == CHANGED
    assert "-a = 1\n+a = 2\n" in out
    assert "a is now 2." in out
    assert "Call limit: 8" in out
    assert "Model calls: 3 of 8. Changes applied: 1." in out
    assert "Stopped: the model finished." in out


def test_returns_each_result_with_its_call_id(session):
    two_reads = asks(
        call("first", "read_file", path="main.py"),
        call("second", "read_file", path="../secret.py"),
    )

    session.run(two_reads, DONE)

    messages = session.sent[1]["messages"]
    # The model's own request goes back before the results
    assert messages[2] == two_reads
    assert [m["tool_call_id"] for m in messages[3:]] == ["first", "second"]
    results = session.tool_results()
    assert results["first"] == ORIGINAL.decode()
    assert results["second"].startswith("Error:")


def test_stops_at_the_call_limit(session, capsys):
    session.run(READ, READ, READ, extra=["--max-calls", "2"])

    out = capsys.readouterr().out
    assert len(session.sent) == 2
    assert "Model calls: 2 of 2. Changes applied: 0." in out
    assert "Stopped: reached the call limit." in out


def test_each_request_gets_its_own_limit(session, monkeypatch, capsys):
    replies = iter([says("one"), says("two")])
    requests = iter(["first", "second"])

    def handle(request):
        return httpx.Response(200, json={"choices": [{"message": next(replies)}]})

    monkeypatch.setattr("builtins.input", lambda prompt="": next(requests, ""))
    argv = ["--workspace", str(session.workspace), "--model", "vendor/model"]
    main([*argv, "--max-calls", "1"], transport=httpx.MockTransport(handle))

    assert capsys.readouterr().out.count("Model calls: 1 of 1.") == 2


def test_stops_and_explains_when_a_call_fails(session, capsys):
    session.run(READ, 429)

    captured = capsys.readouterr()
    assert "429: busy" in captured.err
    assert "Model calls: 2 of 8." in captured.out
    assert "Stopped: a model call failed." in captured.out


def test_stops_on_a_tool_call_it_cannot_answer(session, capsys):
    session.run({"role": "assistant", "tool_calls": [{"type": "function"}]})

    out = capsys.readouterr().out
    assert "Stopped: the model sent an unusable tool call." in out
    assert session.target.read_bytes() == ORIGINAL


@pytest.mark.parametrize("answer", ["", "n", "sure"])
def test_a_declined_change_is_reported_to_the_model(session, answer):
    session.run(READ, APPLY, DONE, answers=[answer])

    assert session.target.read_bytes() == ORIGINAL
    assert "declined" in session.tool_results()["c2"]


def test_ctrl_c_at_the_approval_prompt_declines(session):
    def interrupt():
        raise KeyboardInterrupt

    session.run(READ, APPLY, DONE, on_approval=interrupt)

    assert session.target.read_bytes() == ORIGINAL


def test_keeps_an_edit_made_while_the_user_was_deciding(session):
    def edit_by_hand():
        session.target.write_bytes(b"edited by hand\n")

    session.run(READ, APPLY, DONE, on_approval=edit_by_hand)

    assert session.target.read_bytes() == b"edited by hand\n"
    assert "changed since" in session.tool_results()["c2"]


def test_a_diff_that_does_not_apply_is_not_offered_and_can_be_retried(session, capsys):
    wrong = DIFF.replace("-a = 1", "-a = 100")
    bad = asks(call("bad", "apply_diff", path="main.py", diff=wrong))

    session.run(READ, bad, APPLY, DONE)

    assert "does not apply" in capsys.readouterr().out
    assert len([p for p in session.prompts if p.startswith("Apply")]) == 1
    assert session.target.read_bytes() == CHANGED


def test_auto_applies_without_asking_but_still_shows_the_diff(session, capsys):
    session.run(READ, APPLY, DONE, extra=["--auto"])

    assert not any(prompt.startswith("Apply") for prompt in session.prompts)
    assert "-a = 1\n+a = 2\n" in capsys.readouterr().out
    assert session.target.read_bytes() == CHANGED


@pytest.mark.parametrize("limit", ["0", "-1", "many"])
def test_rejects_a_call_limit_below_one(session, limit):
    with pytest.raises(SystemExit):
        session.run(extra=["--max-calls", limit])

    assert session.sent == []
