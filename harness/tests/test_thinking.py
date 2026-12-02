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


EXPLORE = asks(
    call("a", "list_files"),
    call("b", "search_text", text="print"),
    call("c", "read_lines", path="main.py", start="1", end="2"),
    call("d", "read_file", path="main.py"),
)
ARROW = ui.glyph("↳", "->")


def test_what_the_tools_found_is_summarised_in_one_line_each(session, capsys):
    session.run(EXPLORE, DONE)

    out = capsys.readouterr().out
    assert f"Tool: list_files()\n  {ARROW} 1 file\n" in out
    assert f"  {ARROW} 1 match\n" in out
    assert f"  {ARROW} main.py lines 1-2 of 2\n" in out
    assert f"  {ARROW} 2 lines\n" in out
    # Not the contents themselves
    assert "main.py (2 lines)" not in out
    assert "main.py:2: print(a)" not in out
    assert "1: a = 1" not in out


def test_the_thinking_command_also_shows_the_full_tool_output(session, capsys):
    session.run(EXPLORE, DONE, requests=("/thinking", "look around"))

    out = capsys.readouterr().out
    assert "main.py (2 lines)" in out
    assert "main.py:2: print(a)" in out
    assert "1: a = 1" in out
    assert ARROW not in out


def test_errors_and_declined_changes_are_always_shown_in_full(session, capsys):
    bad = asks(call("e", "read_file", path="nothing.py"))

    session.run(bad, READ, APPLY, DONE, answers=["n"])

    out = capsys.readouterr().out
    assert "Error: There is no file called nothing.py." in out
    assert "The user declined the change to main.py." in out


def test_the_diff_and_the_test_results_are_not_hidden(session, capsys):
    session.run(READ, APPLY, DONE)

    out = capsys.readouterr().out
    assert "-a = 1\n+a = 2\n" in out
    assert "Test command:" in out and "Tests: 1 passed" in out


def test_summaries_for_empty_results():
    from erlich_code.agent import summarize

    assert summarize("search_text", "No matches for 'x'.") == "no matches"
    assert summarize("search_text", "a.py:1: x\n... and 5 more.") == "1 match"
    assert summarize("list_files", "The workspace has no files yet.") == "no files"
    assert summarize("semantic_search", "a:1-2 f\nb:3-4 g") == "2 results"
    assert summarize("something_new", "first line\nsecond") == "first line"
