import httpx
import pytest

from erlich_code import ui
from erlich_code.openrouter import send
from test_agent import APPLY, DONE, READ, Session, asks, call, says


@pytest.fixture
def session(tmp_path, monkeypatch):
    return Session(tmp_path, monkeypatch)


def thinking_aloud(text, *calls, reasoning=None):
    """A reply that talks while it asks for tools."""
    message = asks(*calls)
    message["content"] = text
    if reasoning:
        message["reasoning"] = reasoning
    return message


READ_WITH_NOTE = thinking_aloud(
    "I will read main.py first.", call("c1", "read_file", path="main.py")
)
READ_WITH_REASONING = thinking_aloud(
    "", call("c1", "read_file", path="main.py"),
    reasoning="The user wants a two, so I must change the one.",
)


def test_the_model_thinking_aloud_is_hidden_by_default(session, capsys):
    session.run(READ_WITH_NOTE, APPLY, DONE)

    out = capsys.readouterr().out
    assert "I will read main.py first." not in out
    assert "Thinking hidden. Type /thinking to show it." in out


def test_the_answer_is_always_shown(session, capsys):
    session.run(READ_WITH_NOTE, APPLY, DONE)

    assert "a is now 2." in capsys.readouterr().out


def test_the_hint_appears_only_once_per_session(session, capsys):
    session.run(READ_WITH_NOTE, READ_WITH_NOTE, READ_WITH_NOTE, DONE)

    assert capsys.readouterr().out.count("Thinking hidden.") == 1


def test_no_hint_when_the_model_said_nothing_besides_its_tool_calls(session, capsys):
    session.run(READ, APPLY, DONE)

    assert "Thinking hidden" not in capsys.readouterr().out


def test_reasoning_from_the_provider_is_hidden_by_default_too(session, capsys):
    session.run(READ_WITH_REASONING, APPLY, DONE)

    out = capsys.readouterr().out
    assert "so I must change the one" not in out
    assert "Thinking hidden." in out


def test_the_thinking_command_shows_it_from_then_on(session, capsys):
    session.run(
        READ_WITH_NOTE, DONE, READ_WITH_REASONING, DONE,
        requests=("/thinking", "first", "second"),
    )

    out = capsys.readouterr().out
    assert "Thinking is shown" in out
    assert "Note: I will read main.py first." in out
    assert "Thinking: The user wants a two, so I must change the one." in out
    assert "Thinking hidden." not in out


def test_the_command_toggles_back_to_hidden(session, capsys):
    session.run(
        READ_WITH_NOTE, DONE,
        requests=("/thinking", "/thinking", "go"),
    )

    out = capsys.readouterr().out
    assert out.index("Thinking is shown") < out.index("Thinking is hidden")
    assert "Note: I will read main.py first." not in out


def test_the_command_is_in_the_menu():
    from erlich_code.cli import COMMANDS

    assert "/thinking" in COMMANDS


def reply_with(message):
    def handle(request):
        return httpx.Response(200, json={"choices": [{"message": message}]})

    return send("key", "m/x", [], transport=httpx.MockTransport(handle))


def test_reasoning_is_read_from_either_field_providers_use():
    assert reply_with({"content": "hi", "reasoning": "step 1"}).reasoning == "step 1"
    assert reply_with({"content": "hi", "reasoning_content": "step 2"}).reasoning == "step 2"
    assert reply_with({"content": "hi"}).reasoning == ""
    assert reply_with({"content": "hi", "reasoning": ["not text"]}).reasoning == ""


def test_toggling_reports_the_new_state():
    assert ui.toggle_thoughts() is True
    assert ui.toggle_thoughts() is False
