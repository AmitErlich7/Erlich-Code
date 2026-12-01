import pytest

from erlich_code.cli import main


def answer_prompt_with(monkeypatch, reply):
    monkeypatch.setattr("builtins.input", lambda prompt="": reply)


def test_shows_name_model_and_workspace(tmp_path, capsys):
    code = main(["--workspace", str(tmp_path), "--model", "vendor/model"])

    out = capsys.readouterr().out
    assert code == 0
    assert "Erlich Code" in out
    assert "Model: vendor/model" in out
    assert f"Workspace: {tmp_path.resolve()}" in out


def test_asks_for_a_model_when_none_is_given(tmp_path, capsys, monkeypatch):
    answer_prompt_with(monkeypatch, "  vendor/typed  ")

    code = main(["--workspace", str(tmp_path)])

    assert code == 0
    assert "Model: vendor/typed" in capsys.readouterr().out


def test_stops_when_no_model_is_chosen(tmp_path, capsys, monkeypatch):
    answer_prompt_with(monkeypatch, "   ")

    code = main(["--workspace", str(tmp_path)])

    assert code == 2
    assert "No model chosen" in capsys.readouterr().err


def test_workspace_defaults_to_current_folder(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)

    main(["--model", "vendor/model"])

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
