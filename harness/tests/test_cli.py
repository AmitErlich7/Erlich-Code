import json
import os

import pytest

from erlich_code import cli
from erlich_code.cli import main


def run(tmp_path, fake, *extra):
    return main(["--workspace", str(tmp_path), *extra], transport=fake)


def test_shows_name_model_and_workspace(tmp_path, capsys, typed, openrouter):
    typed("say hi")

    code = run(tmp_path, openrouter(), "--model", "vendor/model")

    out = capsys.readouterr().out
    assert code == 0
    assert "Erlich Code" in out
    assert "Model: vendor/model" in out
    assert f"Workspace: {tmp_path.resolve()}" in out


def test_sends_instructions_and_the_typed_request(tmp_path, typed, openrouter):
    typed("  write a splitter  ")
    fake = openrouter()

    code = run(tmp_path, fake, "--model", "vendor/model")

    sent = json.loads(fake.requests[0].content)
    assert code == 0
    system, user = sent["messages"]
    assert system["role"] == "system"
    assert "main.py" in system["content"]
    assert user == {"role": "user", "content": "write a splitter"}
    assert len(fake.requests) == 1


def test_starts_on_the_built_in_default_without_opening_the_picker(
    tmp_path, capsys, typed, openrouter
):
    typed("say hi")
    fake = openrouter()

    code = run(tmp_path, fake)

    sent = json.loads(fake.requests[0].content)
    assert code == 0
    assert sent["model"] == "~deepseek/deepseek-v4-flash-latest"
    assert "Model: ~deepseek/deepseek-v4-flash-latest (default)" in capsys.readouterr().out
    # The model list is only fetched when the picker is asked for
    assert [request.method for request in fake.requests] == ["POST"]


def test_stops_when_the_given_model_is_blank(tmp_path, capsys, typed, openrouter):
    fake = openrouter()

    code = run(tmp_path, fake, "--model", "   ")

    assert code == 2
    assert "No model chosen" in capsys.readouterr().err
    assert fake.requests == []


def test_stops_when_the_key_is_missing(tmp_path, capsys, monkeypatch, openrouter):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    fake = openrouter()

    code = run(tmp_path, fake, "--model", "vendor/model")

    assert code == 2
    assert "OPENROUTER_API_KEY is not set" in capsys.readouterr().err
    assert fake.requests == []


def test_a_blank_request_quits_without_a_call(tmp_path, typed, openrouter):
    typed("   ")
    fake = openrouter()

    code = run(tmp_path, fake, "--model", "vendor/model")

    assert code == 0
    assert fake.requests == []


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, EOFError])
def test_ctrl_c_or_end_of_input_quits_cleanly(
    tmp_path, monkeypatch, openrouter, interrupt
):
    def stop(prompt=""):
        raise interrupt

    monkeypatch.setattr("builtins.input", stop)

    assert run(tmp_path, openrouter(), "--model", "vendor/model") == 0


def test_reports_a_failed_call_and_accepts_another_request(
    tmp_path, capsys, typed, openrouter
):
    typed("first try", "second try")
    fake = openrouter(status=401, body={"error": {"message": "No auth"}})

    code = run(tmp_path, fake, "--model", "vendor/model")

    captured = capsys.readouterr()
    assert code == 0
    assert len(fake.requests) == 2
    assert "401: No auth" in captured.err
    assert "test-key" not in captured.out + captured.err


def test_workspace_defaults_to_current_folder(
    tmp_path, capsys, monkeypatch, typed, openrouter
):
    monkeypatch.chdir(tmp_path)
    typed("say hi")

    main(["--model", "vendor/model"], transport=openrouter())

    assert f"Workspace: {tmp_path.resolve()}" in capsys.readouterr().out


def test_rejects_a_workspace_that_is_not_a_folder(tmp_path, capsys):
    missing = tmp_path / "missing"

    code = main(["--workspace", str(missing), "--model", "vendor/model"])

    assert code == 2
    assert "Workspace is not a folder" in capsys.readouterr().err
    assert not missing.exists()


def test_help_names_the_harness(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])

    assert stopped.value.code == 0
    assert "Erlich Code" in capsys.readouterr().out


def sent_key(fake):
    return fake.requests[0].headers["Authorization"]


def test_reads_the_key_from_the_env_file(tmp_path, monkeypatch, typed, openrouter):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    cli.ENV_FILE.write_text("OPENROUTER_API_KEY=file-key\n", encoding="utf-8-sig")
    typed("say hi")
    fake = openrouter()

    code = run(tmp_path, fake, "--model", "vendor/model")

    assert code == 0
    assert sent_key(fake) == "Bearer file-key"
    assert "OPENROUTER_API_KEY" not in os.environ


def test_a_set_variable_wins_over_the_env_file(tmp_path, typed, openrouter):
    cli.ENV_FILE.write_text("OPENROUTER_API_KEY=file-key\n", encoding="utf-8")
    typed("say hi")
    fake = openrouter()

    run(tmp_path, fake, "--model", "vendor/model")

    assert sent_key(fake) == "Bearer test-key"


def test_ignores_an_env_file_in_the_workspace(
    tmp_path, monkeypatch, openrouter
):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=other\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    fake = openrouter()

    code = main(["--model", "vendor/model"], transport=fake)

    assert code == 2
    assert fake.requests == []


def replying(openrouter, content):
    return openrouter(body={"choices": [{"message": {"content": content}}]})


def test_writes_the_reply_to_one_file(tmp_path, capsys, typed, openrouter):
    typed("write a splitter")
    fake = replying(openrouter, "```python\nprint('split')\n```")

    code = run(tmp_path, fake, "--model", "vendor/model", "--file", "splitter.py")

    assert code == 0
    assert (tmp_path / "splitter.py").read_bytes() == b"print('split')\n"
    assert [path.name for path in tmp_path.iterdir()] == ["splitter.py"]
    assert f"Wrote {tmp_path.resolve() / 'splitter.py'}" in capsys.readouterr().out


def test_file_is_named_main_py_by_default(tmp_path, typed, openrouter):
    typed("write a splitter")

    run(tmp_path, openrouter(), "--model", "vendor/model")

    assert (tmp_path / "main.py").exists()


def test_writes_nothing_when_the_reply_has_no_code(
    tmp_path, capsys, typed, openrouter
):
    typed("write a splitter")
    fake = replying(openrouter, "I cannot help with that.")

    code = run(tmp_path, fake, "--model", "vendor/model")

    captured = capsys.readouterr()
    assert code == 0
    assert "I cannot help with that." in captured.out
    assert "No file written" in captured.err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["../out.py", "sub/out.py", ".env", "notes.txt"])
def test_rejects_a_file_name_that_is_not_a_plain_python_file(
    tmp_path, capsys, openrouter, name
):
    fake = openrouter()

    code = run(tmp_path, fake, "--model", "vendor/model", "--file", name)

    assert code == 2
    assert "plain .py file name" in capsys.readouterr().err
    assert fake.requests == []


def user_message(fake, index):
    return json.loads(fake.requests[index].content)["messages"][-1]["content"]


def test_sends_the_existing_file_and_replaces_it(tmp_path, typed, openrouter):
    (tmp_path / "main.py").write_text("print('old')\n", encoding="utf-8-sig")
    typed("make it say new")
    fake = replying(openrouter, "```python\nprint('new')\n```")

    run(tmp_path, fake, "--model", "vendor/model", "--whole-file")

    sent = user_message(fake, 0)
    assert "```\nprint('old')\n```" in sent
    assert "make it say new" in sent
    assert "﻿" not in sent
    assert (tmp_path / "main.py").read_bytes() == b"print('new')\n"


def test_a_follow_up_sends_the_file_as_it_is_now(tmp_path, typed, openrouter):
    typed("write it", "change it")
    fake = replying(openrouter, "```python\nprint('first')\n```")

    run(tmp_path, fake, "--model", "vendor/model", "--whole-file")

    assert user_message(fake, 0) == "write it"
    assert "print('first')" in user_message(fake, 1)
    assert "change it" in user_message(fake, 1)
    # Each call carries the instructions, the file and the request only
    assert len(json.loads(fake.requests[1].content)["messages"]) == 2


def test_fences_a_file_that_contains_backticks(tmp_path, typed, openrouter):
    (tmp_path / "main.py").write_text('doc = """\n```\n"""\n', encoding="utf-8")
    typed("change it")
    fake = openrouter()

    run(tmp_path, fake, "--model", "vendor/model", "--whole-file")

    assert '````\ndoc = """\n```\n"""\n````' in user_message(fake, 0)


def test_a_bad_reply_leaves_the_existing_file_alone(
    tmp_path, capsys, typed, openrouter
):
    (tmp_path / "main.py").write_text("keep me\n", encoding="utf-8")
    typed("change it")
    fake = replying(openrouter, "```python\nprint('cut off')")

    run(tmp_path, fake, "--model", "vendor/model", "--whole-file")

    assert "No file written" in capsys.readouterr().err
    assert (tmp_path / "main.py").read_text(encoding="utf-8") == "keep me\n"


def test_does_not_send_a_file_it_cannot_read(tmp_path, capsys, typed, openrouter):
    (tmp_path / "main.py").write_bytes(b"\xff\xfe\x00bad")
    typed("change it")
    fake = openrouter()

    run(tmp_path, fake, "--model", "vendor/model", "--whole-file")

    assert "Could not read" in capsys.readouterr().err
    assert fake.requests == []
    assert (tmp_path / "main.py").read_bytes() == b"\xff\xfe\x00bad"


@pytest.mark.parametrize("word", ["exit", "quit", "  EXIT  "])
def test_exit_words_quit_without_a_call(tmp_path, typed, openrouter, word):
    typed(word, "never read")
    fake = openrouter()

    code = run(tmp_path, fake, "--model", "vendor/model")

    assert code == 0
    assert fake.requests == []


def test_a_request_that_mentions_exit_is_still_sent(tmp_path, typed, openrouter):
    typed("exit with code 1 on bad input")
    fake = openrouter()

    run(tmp_path, fake, "--model", "vendor/model")

    assert len(fake.requests) == 1
