import asyncio
import json

import httpx
import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from erlich_code import cli, ui
from erlich_code.picker import ModelCatalog, parse_models, search_models


def entry(model_id, prompt="0.000001", completion="0.000002", tools=True):
    return {
        "id": model_id,
        "pricing": {"prompt": prompt, "completion": completion},
        "supported_parameters": ["tools"] if tools else ["temperature"],
    }


LISTING = [
    entry("deepseek/deepseek-v4-flash"),
    entry("~deepseek/deepseek-v4-flash-latest"),
    entry("deepseek/deepseek-v4-pro"),
    entry("deepseek/deepseek-r1-distill", tools=False),
    entry("google/gemini-2.5-flash"),
    entry("google/gemini-2.5-pro"),
    entry("google/gemini-2.5-flash-image"),
    entry("openai/gpt-5-mini"),
    entry("acme/only-one"),
]
MODELS = parse_models(LISTING)


def ids(found):
    return [model.id for model in found]


def test_a_part_of_a_name_finds_the_models_that_contain_it():
    assert ids(search_models(MODELS, "deepseek")) == [
        "deepseek/deepseek-v4-pro",
        "deepseek/deepseek-v4-flash",
        "~deepseek/deepseek-v4-flash-latest",
    ]


def test_every_word_must_appear_in_any_order_ignoring_case():
    assert ids(search_models(MODELS, "FLASH gemini")) == [
        "google/gemini-2.5-flash",
        "google/gemini-2.5-flash-image",
    ]


def test_an_exact_id_comes_first():
    found = ids(search_models(MODELS, "google/gemini-2.5-flash"))

    assert found[0] == "google/gemini-2.5-flash"


def test_models_without_tool_support_are_never_suggested():
    assert "deepseek/deepseek-r1-distill" not in ids(search_models(MODELS, "distill"))


def test_a_misspelling_still_finds_the_closest_models():
    found = ids(search_models(MODELS, "gemni-2.5-pro"))

    assert found[0] == "google/gemini-2.5-pro"
    assert all(model.startswith("google/gemini") for model in found)


def test_nothing_matches_gibberish_or_an_empty_query():
    assert search_models(MODELS, "zzzzqqq") == []
    assert search_models(MODELS, "   ") == []


def test_the_number_of_suggestions_is_limited():
    assert len(search_models(MODELS, "e", limit=3)) == 3


class Server(httpx.MockTransport):
    """Serves the model list and answers every chat request."""

    def __init__(self, listing=LISTING, list_status=200):
        self.requests = []

        def handle(request):
            self.requests.append(request)
            if request.method == "GET":
                if list_status != 200:
                    return httpx.Response(list_status, json={"error": "down"})
                return httpx.Response(200, json={"data": listing})
            message = {"content": "```python\nprint(1)\n```"}
            return httpx.Response(200, json={"choices": [{"message": message}]})

        super().__init__(handle)

    def chat_models(self):
        posts = [r for r in self.requests if r.method == "POST"]
        return [json.loads(r.content)["model"] for r in posts]

    def lists(self):
        return len([r for r in self.requests if r.method == "GET"])


def session(tmp_path, typed, server, *lines):
    typed(*lines)
    argv = ["--workspace", str(tmp_path), "--model", "vendor/start"]
    assert cli.main(argv, transport=server) == 0


def test_one_match_switches_to_it(tmp_path, typed, capsys):
    server = Server()

    session(tmp_path, typed, server, "/model only-one", "go")

    assert "Found acme/only-one" in capsys.readouterr().out
    assert server.chat_models() == ["acme/only-one"]


def test_an_exact_id_switches_without_a_list_of_choices(tmp_path, typed, capsys):
    server = Server()

    session(tmp_path, typed, server, "/model google/gemini-2.5-flash", "go")

    assert "Models matching" not in capsys.readouterr().out
    assert server.chat_models() == ["google/gemini-2.5-flash"]


def test_several_matches_are_listed_and_you_pick_by_number(tmp_path, typed, capsys):
    server = Server()

    session(tmp_path, typed, server, "/model gemini", "2", "go")

    out = capsys.readouterr().out
    assert "Models matching 'gemini':" in out
    assert "1. google/gemini-2.5-pro" in out
    assert server.chat_models() == ["google/gemini-2.5-flash"]


@pytest.mark.parametrize("answer", ["", "9", "x"])
def test_leaving_the_choice_empty_or_wrong_keeps_the_model(
    tmp_path, typed, capsys, answer
):
    server = Server()

    session(tmp_path, typed, server, "/model gemini", answer, "go")

    assert "Model unchanged: vendor/start" in capsys.readouterr().out
    assert server.chat_models() == ["vendor/start"]


def test_no_match_says_so_and_suggests_what_to_try(tmp_path, typed, capsys):
    server = Server()

    session(tmp_path, typed, server, "/model zzzzqqq", "go")

    captured = capsys.readouterr()
    assert "No model that supports tools matches 'zzzzqqq'" in captured.out
    assert "Model unchanged" in captured.out
    assert server.chat_models() == ["vendor/start"]


def test_a_model_without_tool_support_is_explained_not_used(tmp_path, typed, capsys):
    server = Server()

    session(tmp_path, typed, server, "/model r1-distill", "go")

    assert "supports tools matches" in capsys.readouterr().out
    assert server.chat_models() == ["vendor/start"]


def test_the_list_is_fetched_once_for_the_whole_session(tmp_path, typed):
    server = Server()

    session(tmp_path, typed, server, "/model only-one", "/model gemini", "1")

    assert server.lists() == 1


def test_when_the_list_is_down_a_full_id_is_still_accepted(tmp_path, typed, capsys):
    server = Server(list_status=503)

    session(tmp_path, typed, server, "/model acme/typed", "go")

    assert server.chat_models() == ["acme/typed"]
    assert "Using acme/typed as typed" in capsys.readouterr().err


def test_when_the_list_is_down_a_partial_name_cannot_be_resolved(
    tmp_path, typed, capsys
):
    server = Server(list_status=503)

    session(tmp_path, typed, server, "/model deepseek", "go")

    assert "Type the full model ID" in capsys.readouterr().err
    assert server.chat_models() == ["vendor/start"]


def test_a_failed_list_is_asked_for_again_next_time():
    calls = []

    def handle(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503, json={})
        return httpx.Response(200, json={"data": LISTING})

    catalog = ModelCatalog(httpx.MockTransport(handle))

    assert catalog.get() == [] and catalog.error
    assert len(catalog.get()) == 8  # the 9th has no tool support


def offered(text, models=lambda: MODELS):
    completer = ui.CommandCompleter(cli.COMMANDS, models)
    found = completer.get_completions(Document(text), CompleteEvent())
    return [(c.text, c.start_position, c.display_meta_text) for c in found]


def test_typing_model_and_a_name_suggests_model_ids_live():
    suggestions = offered("/model flash")

    assert [s[0] for s in suggestions] == [
        "google/gemini-2.5-flash",
        "deepseek/deepseek-v4-flash",
        "google/gemini-2.5-flash-image",
        "~deepseek/deepseek-v4-flash-latest",
    ]
    # Each replaces what was typed after "/model " and shows its price
    assert suggestions[0][1] == -len("flash")
    assert "per 1M tokens" in suggestions[0][2]


def test_typing_model_and_a_space_suggests_nothing_odd():
    assert [s[0] for s in offered("/model ")] == []
    assert offered("/image-generate flash") == []


def test_command_names_are_still_offered_before_the_space():
    assert [s[0] for s in offered("/mod")] == ["/model"]


def test_suggestions_work_in_the_real_input_line_and_tab_fills_one_in():
    async def typing(pipe):
        prompt = ui.build_session(cli.COMMANDS, pipe, DummyOutput(), lambda: MODELS)
        sent = asyncio.create_task(prompt.prompt_async("> "))
        for key in ["/model pro", "\t", "\r", "\r"]:
            await asyncio.sleep(0.3)
            pipe.send_text(key)
        return await asyncio.wait_for(sent, 5)

    with create_pipe_input() as pipe:
        line = asyncio.run(typing(pipe))

    assert line == "/model google/gemini-2.5-pro"
