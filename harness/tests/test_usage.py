import pytest

from erlich_code import openrouter as api
from erlich_code.cli import main


def body(usage):
    choices = [{"message": {"content": "```python\nprint(1)\n```"}}]
    return {"choices": choices} if usage is None else {"choices": choices, "usage": usage}


@pytest.fixture
def clock(monkeypatch):
    """Make every call appear to take two and a half seconds."""
    ticks = iter([10.0, 12.5])
    monkeypatch.setattr(api, "perf_counter", lambda: next(ticks), raising=False)


def send(openrouter, usage):
    fake = openrouter(body=body(usage))
    return api.send("secret", "vendor/model", [], transport=fake)


def test_records_output_tokens_time_and_cost(openrouter, clock):
    usage = {"prompt_tokens": 900, "completion_tokens": 120, "cost": 0.00042}

    reply = send(openrouter, usage)

    assert (reply.output_tokens, reply.seconds, reply.cost) == (120, 2.5, 0.00042)
    assert reply.summary() == "120 output tokens, 2.5 s, cost $0.000420"


def test_a_free_call_shows_a_cost_of_zero(openrouter, clock):
    reply = send(openrouter, {"completion_tokens": 7, "cost": 0})

    assert reply.summary() == "7 output tokens, 2.5 s, cost $0.000000"


@pytest.mark.parametrize(
    "usage",
    [None, {}, "wrong", {"completion_tokens": "many", "cost": None}],
)
def test_marks_missing_measurements_as_unavailable(openrouter, clock, usage):
    reply = send(openrouter, usage)

    assert reply.output_tokens is None
    assert reply.cost is None
    assert reply.summary() == "output tokens unavailable, 2.5 s, cost unavailable"


def test_the_harness_prints_the_measurements(
    tmp_path, capsys, typed, openrouter, clock
):
    typed("write it")
    fake = openrouter(body=body({"completion_tokens": 120, "cost": 0.00042}))

    main(["--workspace", str(tmp_path), "--model", "vendor/model"], transport=fake)

    out = capsys.readouterr().out
    assert "Model call: 120 output tokens, 2.5 s, cost $0.000420" in out
