"""Calls to OpenRouter's chat completions API."""

from dataclasses import dataclass
from time import perf_counter

import httpx

URL = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT_SECONDS = 120
MODELS_URL = "https://openrouter.ai/api/v1/models"
LIST_TIMEOUT_SECONDS = 30


class OpenRouterError(Exception):
    """A model call that produced no reply, with the reason."""


@dataclass(frozen=True)
class Reply:
    """A model's answer, with what it took. None means not reported."""

    text: str
    seconds: float
    output_tokens: int | None
    cost: float | None
    # The model's message as received, and any tool calls it asked for
    message: dict | None = None
    tool_calls: tuple = ()
    # What the model reasoned before answering, when the provider sends it
    reasoning: str = ""

    def summary(self):
        if self.output_tokens is None:
            tokens = "output tokens unavailable"
        else:
            tokens = f"{self.output_tokens} output tokens"
        cost = "unavailable" if self.cost is None else f"${self.cost:.6f}"
        return f"{tokens}, {self.seconds:.1f} s, cost {cost}"


def number(value, kinds):
    """Return value if it is a number of these kinds, otherwise None."""
    if isinstance(value, bool) or not isinstance(value, kinds):
        return None
    return value


def send(api_key, model, messages, transport=None, tools=None):
    """Send the messages to the model and return its Reply."""
    payload = {"model": model, "messages": messages}
    if tools:
        payload["tools"] = tools
    started = perf_counter()
    try:
        with httpx.Client(transport=transport, timeout=TIMEOUT_SECONDS) as client:
            response = client.post(
                URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
    except httpx.HTTPError as error:
        raise OpenRouterError(f"Could not reach OpenRouter: {error}") from error
    seconds = perf_counter() - started

    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        body = {}

    # OpenRouter can report an error inside a successful HTTP response
    if response.status_code != 200 or "error" in body:
        detail = body.get("error", {}).get("message", "no details given")
        raise OpenRouterError(f"OpenRouter error {response.status_code}: {detail}")

    try:
        message = body["choices"][0]["message"]
        content = message.get("content")
        tool_calls = (message.get("tool_calls") or []) if tools else []
    except (KeyError, IndexError, TypeError, AttributeError):
        message, content, tool_calls = None, None, []
    if not content and not tool_calls:
        raise OpenRouterError("OpenRouter sent no reply text.")

    usage = body.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    reasoning = ""
    if isinstance(message, dict):
        for key in ("reasoning", "reasoning_content"):
            if isinstance(message.get(key), str):
                reasoning = message[key]
                break
    return Reply(
        reasoning=reasoning,
        text=content or "",
        message=message,
        tool_calls=tuple(tool_calls),
        seconds=seconds,
        output_tokens=number(usage.get("completion_tokens"), int),
        cost=number(usage.get("cost"), (int, float)),
    )


def list_models(transport=None):
    """Return OpenRouter's public model listing. No key is needed."""
    try:
        with httpx.Client(transport=transport, timeout=LIST_TIMEOUT_SECONDS) as client:
            response = client.get(MODELS_URL)
            response.raise_for_status()
        data = response.json()["data"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        raise OpenRouterError(f"Could not load the model list: {error}") from error
    if not isinstance(data, list):
        raise OpenRouterError("Could not load the model list: unexpected format.")
    return data
