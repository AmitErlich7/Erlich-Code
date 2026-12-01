import json

import httpx
import pytest

from erlich_code.openrouter import OpenRouterError, send

MESSAGES = [{"role": "user", "content": "say hi"}]


def test_sends_model_messages_and_key(openrouter):
    fake = openrouter()

    reply = send("secret", "vendor/model", MESSAGES, transport=fake)

    request = fake.requests[0]
    assert reply.text == "```python\nfake reply\n```"
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer secret"
    assert json.loads(request.content) == {
        "model": "vendor/model",
        "messages": MESSAGES,
    }


@pytest.mark.parametrize(
    "response, reason",
    [
        ({"status": 401, "body": {"error": {"message": "No auth"}}}, "401: No auth"),
        ({"status": 502, "text": "<html>Bad gateway</html>"}, "502"),
        ({"body": {"error": {"message": "Model overloaded"}}}, "Model overloaded"),
        ({"body": {"choices": []}}, "no reply text"),
        ({"body": {"choices": [{"message": {"content": None}}]}}, "no reply text"),
        ({"text": "not json"}, "no reply text"),
        ({"error": httpx.ConnectError("offline")}, "offline"),
    ],
)
def test_explains_why_a_call_failed(openrouter, response, reason):
    with pytest.raises(OpenRouterError, match=reason):
        send("secret", "vendor/model", MESSAGES, transport=openrouter(**response))
