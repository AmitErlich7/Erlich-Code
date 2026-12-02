import json

import pytest

from erlich_code import cli
from erlich_code.config import load_default_model, save_default_model


def start(tmp_path, fake, *extra):
    return cli.main(["--workspace", str(tmp_path), *extra], transport=fake)


def models_used(fake):
    """The model named in each chat request, in order."""
    return [
        json.loads(request.content)["model"]
        for request in fake.requests
        if request.method == "POST"
    ]


@pytest.fixture
def picks(monkeypatch):
    """Make the model picker answer with these IDs, in order, and count its use."""
    answers = []

    def choose(transport=None):
        return answers.pop(0)

    monkeypatch.setattr(cli, "choose_model", choose)
    return answers


def test_model_command_switches_to_the_picked_model(
    tmp_path, typed, openrouter, picks, capsys
):
    picks.append("acme/second")
    typed("first request", "/model", "second request")
    fake = openrouter()

    assert start(tmp_path, fake, "--model", "vendor/first") == 0

    assert models_used(fake) == ["vendor/first", "acme/second"]
    assert "Model: acme/second" in capsys.readouterr().out


def test_model_command_takes_an_id_without_opening_the_picker(
    tmp_path, typed, openrouter, picks
):
    typed("/model acme/typed", "a request")
    fake = openrouter()

    start(tmp_path, fake, "--model", "vendor/first")

    assert models_used(fake) == ["acme/typed"]
    assert picks == []


def test_cancelling_the_picker_keeps_the_model(
    tmp_path, typed, openrouter, picks, capsys
):
    picks.append("")
    typed("/model", "a request")
    fake = openrouter()

    start(tmp_path, fake, "--model", "vendor/first")

    assert models_used(fake) == ["vendor/first"]
    assert "Model unchanged: vendor/first" in capsys.readouterr().out


def test_model_command_rejects_something_that_is_not_a_model_id(
    tmp_path, typed, openrouter, capsys
):
    typed("/model not a model", "a request")
    fake = openrouter()

    start(tmp_path, fake, "--model", "vendor/first")

    assert models_used(fake) == ["vendor/first"]
    assert "full model ID" in capsys.readouterr().err


def test_default_command_goes_back_to_the_built_in_default(
    tmp_path, typed, openrouter
):
    typed("/model acme/other", "one", "/default", "two")
    fake = openrouter()

    start(tmp_path, fake, "--model", "vendor/first")

    assert models_used(fake) == ["acme/other", cli.DEFAULT_MODEL]


def test_a_saved_default_is_used_without_asking_and_is_marked(
    tmp_path, typed, openrouter, picks, capsys
):
    save_default_model(cli.CONFIG_FILE, "saved/model")
    typed("a request")
    fake = openrouter()

    start(tmp_path, fake)

    assert models_used(fake) == ["saved/model"]
    assert "Model: saved/model (default)" in capsys.readouterr().out


def test_default_goes_back_to_the_saved_default_even_after_model_was_given(
    tmp_path, typed, openrouter
):
    save_default_model(cli.CONFIG_FILE, "saved/model")
    typed("one", "/default", "two")
    fake = openrouter()

    start(tmp_path, fake, "--model", "vendor/given")

    assert models_used(fake) == ["vendor/given", "saved/model"]


def test_assert_default_keeps_the_current_model_for_the_next_session(
    tmp_path, typed, openrouter, picks, capsys
):
    typed("/model acme/chosen", "/assert-default")
    start(tmp_path, openrouter(), "--model", "vendor/first")
    assert "Default model for next sessions: acme/chosen" in capsys.readouterr().out
    assert load_default_model(cli.CONFIG_FILE) == "acme/chosen"

    typed("a request")
    next_session = openrouter()
    start(tmp_path, next_session)

    assert models_used(next_session) == ["acme/chosen"]


def test_default_command_follows_the_newly_asserted_default(
    tmp_path, typed, openrouter
):
    typed("/model acme/chosen", "/assert-default", "/model acme/other", "/default", "go")
    fake = openrouter()

    start(tmp_path, fake, "--model", "vendor/first")

    assert models_used(fake) == ["acme/chosen"]


def test_a_failure_to_save_is_reported_and_changes_nothing(
    tmp_path, typed, openrouter, capsys, monkeypatch
):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a folder", encoding="utf-8")
    monkeypatch.setattr(cli, "CONFIG_FILE", blocker / "config.json")
    typed("/assert-default")

    assert start(tmp_path, openrouter(), "--model", "vendor/first") == 0

    assert "Could not save the default model" in capsys.readouterr().err


def test_unknown_commands_and_help_never_reach_the_model(
    tmp_path, typed, openrouter, capsys
):
    typed("/modle", "/help")
    fake = openrouter()

    start(tmp_path, fake, "--model", "vendor/first")

    out = capsys.readouterr().out
    assert fake.requests == []
    assert "Unknown command /modle" in out
    assert "/assert-default" in out and "/default" in out and "/model" in out


@pytest.mark.parametrize(
    "content",
    ["not json", "{}", '{"default_model": 5}', '{"default_model": "no spaces/ok x"}', '["a"]'],
)
def test_an_unusable_config_file_is_ignored(tmp_path, content):
    file = tmp_path / "config.json"
    file.write_text(content, encoding="utf-8")

    assert load_default_model(file) is None


def test_a_missing_config_file_means_no_default(tmp_path):
    assert load_default_model(tmp_path / "nothing.json") is None
