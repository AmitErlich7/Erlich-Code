import httpx

from erlich_code.agent import run_agent
from erlich_code.runner import Report
from erlich_code.tools import Tools
from erlich_code.tracing import Trace
from test_agent import APPLY, DONE, ORIGINAL, READ


def reply(message, tokens=10, cost=0.5):
    usage = {"completion_tokens": tokens}
    if cost is not None:
        usage["cost"] = cost
    return {"choices": [{"message": message}], "usage": usage}


def agent(tmp_path, replies, max_calls=8, passed=True):
    (tmp_path / "main.py").write_bytes(ORIGINAL)
    report = Report(
        "passed" if passed else "failed", 30, exit_code=0 if passed else 1,
        ran=1, passed=int(passed), failed=int(not passed),
    )
    tools = Tools(tmp_path, lambda path, diff: True, lambda: report)
    queue = iter(replies)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=next(queue)))
    return run_agent("key", "vendor/m", "go", tools, max_calls, Trace("vendor/m", "go"), transport)


def test_a_finished_request_reports_its_calls_tokens_and_cost(tmp_path):
    run = agent(tmp_path, [reply(READ), reply(APPLY), reply(DONE)])

    assert (run.calls, run.changes, run.reason) == (3, 1, "the model finished")
    assert run.output_tokens == 30
    assert run.cost == 1.5
    assert run.seconds >= 0
    assert run.verified is True


def test_a_failing_test_run_means_the_request_is_not_verified(tmp_path):
    run = agent(tmp_path, [reply(READ), reply(APPLY), reply(DONE)], passed=False)

    assert run.reason == "the model finished" and run.verified is False


def test_the_call_limit_is_the_reason_when_the_model_keeps_going(tmp_path):
    run = agent(tmp_path, [reply(READ), reply(READ), reply(READ)], max_calls=2)

    assert (run.calls, run.reason) == (2, "reached the call limit")
    assert run.verified is False


def test_a_missing_cost_makes_the_total_unavailable(tmp_path):
    run = agent(tmp_path, [reply(READ), reply(DONE, cost=None)])

    assert run.cost is None
    assert run.output_tokens == 20


def test_a_failed_model_call_is_recorded_as_the_reason(tmp_path):
    (tmp_path / "main.py").write_bytes(ORIGINAL)
    tools = Tools(tmp_path, lambda path, diff: True, lambda: None)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(500, json={"error": {"message": "down"}})
    )

    run = run_agent("key", "vendor/m", "go", tools, 3, Trace("vendor/m", "go"), transport)

    assert (run.calls, run.reason) == (1, "a model call failed")
    assert run.output_tokens is None
