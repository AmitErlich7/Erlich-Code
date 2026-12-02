import json

import httpx
import pytest

from erlich_code.cli import main
from erlich_code.openrouter import OpenRouterError, list_models
from erlich_code.picker import parse_models, pick_model


def entry(model_id, prompt="0.000001", completion="0.000002", tools=True):
    return {
        "id": model_id,
        "pricing": {"prompt": prompt, "completion": completion},
        "supported_parameters": ["tools"] if tools else ["temperature"],
    }


LISTING = [
    entry("zeta/paid-only"),
    entry("acme/big"),
    entry("acme/small:free", "0", "0"),
    entry("acme/no-tools", "0", "0", tools=False),
    entry("~acme/latest"),
    entry("mix/router", "-1", "-1"),
]


@pytest.fixture
def models():
    return parse_models(LISTING)


def test_lists_families_with_their_free_counts(models, typed, capsys):
    typed("")

    assert pick_model(models) == ""

    out = capsys.readouterr().out
    assert "1. acme (3 models, 1 free)" in out
    assert "2. mix (1 model)" in out
    assert "3. zeta (1 model)" in out


@pytest.mark.parametrize("family", ["1", "acme", " ACM "])
def test_picks_a_family_then_a_model_by_number(models, typed, capsys, family):
    typed(family, "1")

    assert pick_model(models) == "acme/small:free"

    out = capsys.readouterr().out
    assert "1. acme/small:free  FREE" in out
    assert "acme/big  $1.00 in / $2.00 out per 1M tokens" in out
    assert "no-tools" not in out


def test_free_models_come_first_and_paid_ones_show_a_price(models, typed, capsys):
    typed("acme", "2")

    assert pick_model(models) == "acme/big"
    assert "This model is paid" in capsys.readouterr().out


def test_says_when_a_price_varies(models, typed, capsys):
    typed("mix", "")

    pick_model(models)

    assert "mix/router  price varies" in capsys.readouterr().out


def test_an_empty_answer_at_the_model_list_goes_back(models, typed):
    typed("acme", "", "zeta", "1")

    assert pick_model(models) == "zeta/paid-only"


def test_asks_again_after_an_unknown_answer(models, typed, capsys):
    typed("99", "nothing", "acme", "42", "1")

    assert pick_model(models) == "acme/small:free"
    assert capsys.readouterr().out.count("No match") == 3


def test_a_partial_name_matching_several_families_asks_again(typed, capsys):
    models = parse_models([entry("deep/a"), entry("deepmind/b")])
    typed("dee", "deep", "1")

    assert pick_model(models) == "deep/a"
    assert "deep, deepmind" in capsys.readouterr().out


def test_a_full_model_id_can_be_pasted_at_either_prompt(models, typed):
    typed("other/model")
    assert pick_model(models) == "other/model"

    typed("acme", "other/model:free")
    assert pick_model(models) == "other/model:free"


def test_skips_entries_it_cannot_read():
    broken = [{"id": 5}, {"id": "no-slash"}, {}, "text", entry("a/b\x1b[2J")]

    assert parse_models(broken) == []


def test_fetches_the_list_without_a_key(openrouter):
    fake = openrouter(body={"data": LISTING})

    assert list_models(transport=fake) == LISTING

    request = fake.requests[0]
    assert request.method == "GET"
    assert str(request.url) == "https://openrouter.ai/api/v1/models"
    assert "Authorization" not in request.headers


@pytest.mark.parametrize(
    "response",
    [
        {"status": 500, "text": "oops"},
        {"text": "not json"},
        {"body": {"data": "wrong"}},
        {"error": httpx.ConnectError("offline")},
    ],
)
def test_explains_when_the_list_cannot_be_loaded(openrouter, response):
    with pytest.raises(OpenRouterError, match="model list"):
        list_models(transport=openrouter(**response))


def test_the_chosen_model_is_the_one_called(tmp_path, typed):
    sent = []

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": LISTING})
        sent.append(json.loads(request.content))
        reply = {"content": "```python\nprint(1)\n```"}
        return httpx.Response(200, json={"choices": [{"message": reply}]})

    # The picker opens only on /model: family, then model, then the request
    typed("/model", "acme", "1", "write it")

    code = main(["--workspace", str(tmp_path)], transport=httpx.MockTransport(handle))

    assert code == 0
    assert sent[0]["model"] == "acme/small:free"
