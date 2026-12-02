import pytest

from erlich_code import bakeoff, cli
from erlich_code.picker import ModelCatalog, parse_models


def listing(*ids, no_tools=()):
    return [
        {
            "id": model,
            "supported_parameters": ["temperature"] if model in no_tools else ["tools"],
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        }
        for model in ids
    ]


class Catalog(ModelCatalog):
    def __init__(self, *ids, no_tools=()):
        super().__init__()
        self.models = parse_models(listing(*ids, no_tools=no_tools))


@pytest.fixture
def catalog():
    return Catalog(
        "deepseek/deepseek-v4-flash", "google/gemini-3-flash", "openai/gpt-5-mini",
        "google/gemma-4", "plain/no-tools", no_tools=("plain/no-tools",),
    )


def test_two_models_from_different_families_are_chosen(catalog):
    assert cli.choose_models(["deepseek", "gemini flash"], catalog) == [
        "deepseek/deepseek-v4-flash", "google/gemini-3-flash",
    ]


def test_a_model_without_tool_support_is_explained_and_the_user_picks_another(
    catalog, typed, capsys
):
    typed("deepseek")

    chosen = cli.choose_models(["plain/no-tools"], catalog, count=1)

    assert chosen == ["deepseek/deepseek-v4-flash"]
    assert "'plain/no-tools' cannot be used" in capsys.readouterr().out


def test_a_model_from_the_same_family_is_refused_and_the_user_picks_another(
    catalog, typed, capsys
):
    typed("openai")

    chosen = cli.choose_models(["google/gemini-3-flash", "google/gemma-4"], catalog)

    assert chosen == ["google/gemini-3-flash", "openai/gpt-5-mini"]
    assert "same family" in capsys.readouterr().out


def test_the_same_model_twice_is_refused(catalog, typed, capsys):
    typed("openai")

    chosen = cli.choose_models(["deepseek", "deepseek/deepseek-v4-flash"], catalog)

    assert chosen == ["deepseek/deepseek-v4-flash", "openai/gpt-5-mini"]
    assert "already chosen" in capsys.readouterr().out


def test_pressing_enter_instead_of_a_model_cancels(catalog, typed):
    typed("")

    assert cli.choose_models(["deepseek"], catalog) is None


def test_the_models_are_asked_for_when_not_given(catalog, typed):
    typed("deepseek", "openai")

    assert cli.choose_models(None, catalog) == [
        "deepseek/deepseek-v4-flash", "openai/gpt-5-mini",
    ]


def test_the_command_passes_everything_to_the_comparison(
    tmp_path, typed, openrouter, monkeypatch, catalog
):
    seen = {}

    def fake(api_key, models, request, workspace, revision, script, output,
             max_calls, timeout, send_trace=None, transport=None):
        seen.update(models=models, request=request, revision=revision,
                    script=script.name, calls=max_calls, workspace=workspace)  # fmt: skip

    monkeypatch.setattr(cli, "run_bakeoff", fake)
    monkeypatch.setattr(cli, "ModelCatalog", lambda transport=None: catalog)
    typed()
    check = tmp_path / "check.py"
    check.write_text("")
    workspace = tmp_path / "ws"
    workspace.mkdir()

    code = cli.main(
        ["--workspace", str(workspace), "--bakeoff", str(check),
         "--models", "deepseek", "openai", "--request", "do it",
         "--revision", "abc123", "--max-calls", "5"],
        transport=openrouter(),
    )  # fmt: skip

    assert code == 0
    assert seen["models"] == ["deepseek/deepseek-v4-flash", "openai/gpt-5-mini"]
    assert (seen["request"], seen["revision"], seen["script"], seen["calls"]) == (
        "do it", "abc123", "check.py", 5,
    )


def test_a_comparison_that_cannot_start_reports_why_and_fails(
    tmp_path, typed, openrouter, monkeypatch, catalog, capsys
):
    def refuse(*arguments, **options):
        raise bakeoff.BakeoffError("The acceptance test must be outside the workspace.")

    monkeypatch.setattr(cli, "run_bakeoff", refuse)
    monkeypatch.setattr(cli, "ModelCatalog", lambda transport=None: catalog)
    typed()

    code = cli.main(
        ["--workspace", str(tmp_path), "--bakeoff", "x.py",
         "--models", "deepseek", "openai", "--request", "go"],
        transport=openrouter(),
    )  # fmt: skip

    assert code == 1
    assert "outside the workspace" in capsys.readouterr().err


def test_no_request_means_no_comparison(tmp_path, typed, openrouter, monkeypatch, catalog):
    monkeypatch.setattr(cli, "run_bakeoff", lambda *a, **k: pytest.fail("ran"))
    monkeypatch.setattr(cli, "ModelCatalog", lambda transport=None: catalog)
    typed("")

    code = cli.main(
        ["--workspace", str(tmp_path), "--bakeoff", "x.py", "--models", "deepseek", "openai"],
        transport=openrouter(),
    )  # fmt: skip

    assert code == 2
