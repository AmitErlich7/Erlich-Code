import httpx
import pytest

from erlich_code import cli, ui


@pytest.fixture(autouse=True)
def fake_key(monkeypatch, tmp_path):
    """Replace any real key so tests can never spend course budget."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    # Without this, a real key would send test traces to Respan
    monkeypatch.delenv("RESPAN_API_KEY", raising=False)
    monkeypatch.setattr(cli, "ENV_FILE", tmp_path / "test.env")
    # Tests must never read or change the real saved default model
    # Each test starts with the model's thinking hidden and the hint not yet shown
    monkeypatch.setattr(ui, "thoughts_visible", False)
    monkeypatch.setattr(ui, "hint_shown", False)
    monkeypatch.setattr(cli, "CONFIG_FILE", tmp_path / "config" / "config.json")


class FakeOpenRouter(httpx.MockTransport):
    """Answers HTTP requests locally and remembers what was sent."""

    def __init__(self, status=200, body=None, text=None, error=None):
        self.requests = []
        if body is None:
            body = {"choices": [{"message": {"content": "```python\nfake reply\n```"}}]}

        def handle(request):
            self.requests.append(request)
            if error:
                raise error
            if text is not None:
                return httpx.Response(status, text=text)
            return httpx.Response(status, json=body)

        super().__init__(handle)


@pytest.fixture
def openrouter():
    return FakeOpenRouter


@pytest.fixture
def typed(monkeypatch):
    """Answer the program's prompts, in order, as if typed by the user."""

    def answer(*replies):
        remaining = iter(replies)
        # Once the replies run out, the user presses Enter, which quits
        monkeypatch.setattr("builtins.input", lambda prompt="": next(remaining, ""))

    return answer
