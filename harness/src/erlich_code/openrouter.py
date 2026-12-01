"""Calls to OpenRouter's chat completions API."""

import httpx

URL = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT_SECONDS = 120
MODELS_URL = "https://openrouter.ai/api/v1/models"
LIST_TIMEOUT_SECONDS = 30


class OpenRouterError(Exception):
    """A model call that produced no reply, with the reason."""


def send(api_key, model, messages, transport=None):
    """Send the messages to the model and return the text of its reply."""
    try:
        with httpx.Client(transport=transport, timeout=TIMEOUT_SECONDS) as client:
            response = client.post(
                URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": model, "messages": messages},
            )
    except httpx.HTTPError as error:
        raise OpenRouterError(f"Could not reach OpenRouter: {error}") from error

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
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = None
    if not content:
        raise OpenRouterError("OpenRouter sent no reply text.")
    return content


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
