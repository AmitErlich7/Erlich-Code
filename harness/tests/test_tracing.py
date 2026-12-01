import json

import httpx
import pytest

from erlich_code import cli
from erlich_code.cli import main

READ = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call-7",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "main.py"}'},
        }
    ],
}
DONE = {"role": "assistant", "content": "All read."}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run one request with a scripted model and a fake Respan."""
    (tmp_path / "main.py").write_text("print('hello')\n", encoding="utf-8")

    def go(*replies, key="respan-key", respan=200):
        if key:
            monkeypatch.setenv("RESPAN_API_KEY", key)
        replies_left = iter(replies)
        requests = iter(["look at it"])
        received = {"openrouter": [], "respan": []}

        def handle(request):
            if request.url.host == "api.respan.ai":
                received["respan"].append(request)
                if respan is None:
                    raise httpx.ConnectError("offline")
                return httpx.Response(respan, json={"message": "ok"})
            received["openrouter"].append(request)
            reply = next(replies_left)
            if isinstance(reply, int):
                return httpx.Response(reply, json={"error": {"message": "busy"}})
            usage = {"completion_tokens": 11, "cost": 0.002}
            body = {"choices": [{"message": reply}], "usage": usage}
            return httpx.Response(200, json=body)

        monkeypatch.setattr("builtins.input", lambda p="": next(requests, ""))
        argv = ["--workspace", str(tmp_path), "--model", "vendor/model"]
        assert main(argv, transport=httpx.MockTransport(handle)) == 0
        return received

    return go


def spans(received):
    (request,) = received["respan"]
    return json.loads(request.content)


def test_sends_one_trace_with_the_model_and_tool_calls(run, capsys):
    received = run(READ, DONE)

    request = received["respan"][0]
    assert str(request.url) == "https://api.respan.ai/api/v1/traces/ingest"
    assert request.headers["Authorization"] == "Bearer respan-key"

    root, first, tool, second = spans(received)
    assert [s["log_type"] for s in (root, first, tool, second)] == [
        "agent",
        "chat",
        "tool",
        "chat",
    ]
    assert len({s["trace_unique_id"] for s in (root, first, tool, second)}) == 1
    assert root["span_parent_id"] is None
    assert first["span_parent_id"] == second["span_parent_id"] == root["span_unique_id"]
    # The tool call hangs under the model call that asked for it
    assert tool["span_parent_id"] == first["span_unique_id"]
    assert root["input"] == "look at it"
    assert f"Trace sent to Respan: {root['trace_unique_id']}" in capsys.readouterr().out


def test_records_what_went_in_and_out(run):
    root, first, tool, second = spans(run(READ, DONE))

    assert first["model"] == "vendor/model"
    assert first["usage"] == {"completion_tokens": 11}
    assert first["cost"] == 0.002
    assert "call-7" in first["output"]
    assert tool["span_name"] == "read_file"
    assert json.loads(tool["input"]) == {
        "tool_call_id": "call-7",
        "arguments": '{"path": "main.py"}',
    }
    assert tool["output"] == "print('hello')\n"
    # The second model call saw the tool result
    assert "print('hello')" in second["input"]
    assert "print('hello')" not in first["input"]
    assert "the model finished" in root["output"]
    for span in (root, first, tool, second):
        assert span["start_time"] <= span["timestamp"]
        assert span["latency"] >= 0
        assert span["status"] == "success"


def test_a_failed_model_call_is_traced_as_an_error(run):
    root, call = spans(run(429))

    assert call["status"] == root["status"] == "error"
    assert "429: busy" in call["output"]


def test_each_key_goes_only_to_its_own_service(run):
    received = run(DONE)

    to_openrouter = received["openrouter"][0]
    assert to_openrouter.headers["Authorization"] == "Bearer test-key"
    assert b"respan-key" not in to_openrouter.content
    assert b"test-key" not in received["respan"][0].content


def test_removes_keys_that_appear_in_the_code(run, tmp_path):
    source = "A = 'test-key'\nB = 'respan-key'\n"
    (tmp_path / "main.py").write_text(source, encoding="utf-8")

    content = run(READ, DONE)["respan"][0].content

    assert b"test-key" not in content and b"respan-key" not in content
    assert b"[redacted]" in content


def test_reads_the_respan_key_from_the_env_file(run):
    cli.ENV_FILE.write_text("RESPAN_API_KEY=from-file\n", encoding="utf-8")

    received = run(DONE, key=None)

    assert received["respan"][0].headers["Authorization"] == "Bearer from-file"


def test_works_without_a_respan_key_and_says_so(run, capsys):
    received = run(DONE, key=None)

    assert received["respan"] == []
    assert "Tracing is off: RESPAN_API_KEY is not set." in capsys.readouterr().out


@pytest.mark.parametrize("respan", [401, 500, None])
def test_a_trace_that_cannot_be_sent_does_not_stop_the_run(run, capsys, respan):
    run(DONE, respan=respan)

    captured = capsys.readouterr()
    assert "Trace not sent" in captured.err
    assert "Stopped: the model finished." in captured.out
    assert "respan-key" not in captured.out + captured.err
