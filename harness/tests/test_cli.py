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


def test_asks_for_a_model_when_none_is_given(tmp_path, capsys, typed, openrouter):
    typed("  vendor/typed  ", "say hi")

    code = run(tmp_path, openrouter())

    assert code == 0
    assert "Model: vendor/typed" in capsys.readouterr().out


def test_stops_when_no_model_is_chosen(tmp_path, capsys, typed, openrouter):
    typed("   ")
    fake = openrouter()

    code = run(tmp_path, fake)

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


def test_stops_when_the_request_is_empty(tmp_path, capsys, typed, openrouter):
    typed("   ")
    fake = openrouter()

    code = run(tmp_path, fake, "--model", "vendor/model")

    assert code == 2
    assert "No request typed" in capsys.readouterr().err
    assert fake.requests == []


def test_reports_a_failed_call(tmp_path, capsys, typed, openrouter):
    typed("say hi")
    fake = openrouter(status=401, body={"error": {"message": "No auth"}})

    code = run(tmp_path, fake, "--model", "vendor/model")

    captured = capsys.readouterr()
    assert code == 1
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
    assert code == 1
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


def test_does_not_overwrite_an_existing_file(tmp_path, capsys, openrouter):
    (tmp_path / "main.py").write_text("keep me", encoding="utf-8")
    fake = openrouter()

    code = run(tmp_path, fake, "--model", "vendor/model")

    assert code == 2
    assert "already exists" in capsys.readouterr().err
    assert (tmp_path / "main.py").read_text(encoding="utf-8") == "keep me"
    assert fake.requests == []
