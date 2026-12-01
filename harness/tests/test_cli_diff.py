import json

import pytest

from erlich_code.cli import main

ORIGINAL = b"a = 1\nprint(a)\n"
DIFF = "--- a/main.py\n+++ b/main.py\n@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n print(a)\n"
WRONG_DIFF = DIFF.replace("-a = 1", "-a = 100")


def fenced_diff(diff):
    return f"```diff\n{diff}```"


@pytest.fixture
def target(tmp_path):
    path = tmp_path / "main.py"
    path.write_bytes(ORIGINAL)
    return path


@pytest.fixture
def edit(tmp_path, openrouter):
    """Run the harness on the workspace with a model that sends this reply."""

    def run(reply, *extra):
        fake = openrouter(body={"choices": [{"message": {"content": reply}}]})
        argv = ["--workspace", str(tmp_path), "--model", "vendor/model", *extra]
        assert main(argv, transport=fake) == 0
        return fake

    return run


def sent_messages(fake):
    return [m["content"] for m in json.loads(fake.requests[0].content)["messages"]]


def test_asks_for_a_diff_of_an_existing_file(target, typed, edit):
    typed("make a two")

    instructions, content = sent_messages(edit(fenced_diff(DIFF)))

    assert "unified diff" in instructions
    assert "--- a/main.py" in instructions
    assert "```\na = 1\nprint(a)\n```" in content
    assert "make a two" in content
    assert "entire" not in instructions + content


@pytest.mark.parametrize("answer", ["y", " YES "])
def test_shows_the_diff_and_applies_it_when_approved(
    target, typed, edit, capsys, answer
):
    typed("make a two", answer)

    edit(fenced_diff(DIFF))

    out = capsys.readouterr().out
    assert "-a = 1\n+a = 2\n" in out
    assert "Applied" in out
    assert target.read_bytes() == b"a = 2\nprint(a)\n"


def test_accepts_a_diff_sent_without_a_code_block(target, typed, edit):
    typed("make a two", "y")

    edit(DIFF)

    assert target.read_bytes() == b"a = 2\nprint(a)\n"


@pytest.mark.parametrize("answer", ["", "n", "sure"])
def test_leaves_the_file_when_not_approved(target, typed, edit, capsys, answer):
    typed("make a two", answer)

    edit(fenced_diff(DIFF))

    assert "Not applied" in capsys.readouterr().out
    assert target.read_bytes() == ORIGINAL


def test_ctrl_c_at_the_approval_prompt_declines(target, monkeypatch, edit):
    replies = iter(["make a two"])

    def answer(prompt=""):
        if prompt.startswith("Apply"):
            raise KeyboardInterrupt
        return next(replies, "")

    monkeypatch.setattr("builtins.input", answer)

    edit(fenced_diff(DIFF))

    assert target.read_bytes() == ORIGINAL


def test_a_patch_that_does_not_apply_is_reported_without_asking(
    target, monkeypatch, edit, capsys
):
    prompts = []
    replies = iter(["make a two"])

    def answer(prompt=""):
        prompts.append(prompt)
        return next(replies, "")

    monkeypatch.setattr("builtins.input", answer)

    edit(fenced_diff(WRONG_DIFF))

    captured = capsys.readouterr()
    assert "does not apply" in captured.err
    assert "-a = 100" in captured.out
    assert not any(prompt.startswith("Apply") for prompt in prompts)
    assert target.read_bytes() == ORIGINAL


def test_refuses_if_the_file_changed_while_the_user_was_deciding(
    target, monkeypatch, edit, capsys
):
    replies = iter(["make a two"])

    def answer(prompt=""):
        if prompt.startswith("Apply"):
            target.write_bytes(b"edited by hand\n")
            return "y"
        return next(replies, "")

    monkeypatch.setattr("builtins.input", answer)

    edit(fenced_diff(DIFF))

    assert "changed since it was read" in capsys.readouterr().err
    assert target.read_bytes() == b"edited by hand\n"


def test_a_whole_file_reply_is_not_accepted_as_a_diff(target, typed, edit, capsys):
    typed("make a two", "y")

    edit("```python\na = 2\nprint(a)\n```")

    assert "does not apply" in capsys.readouterr().err
    assert target.read_bytes() == ORIGINAL


def test_whole_file_option_replaces_the_file(target, typed, edit):
    typed("make a two")

    fake = edit("```python\na = 2\n```", "--whole-file")

    assert "entire" in sent_messages(fake)[1]
    assert target.read_bytes() == b"a = 2\n"


def test_a_new_file_is_still_written_from_a_whole_reply(tmp_path, typed, edit):
    typed("write it")

    fake = edit("```python\nprint(1)\n```")

    assert "unified diff" not in sent_messages(fake)[0]
    assert (tmp_path / "main.py").read_bytes() == b"print(1)\n"
