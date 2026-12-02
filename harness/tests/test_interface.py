import asyncio
import json

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from erlich_code import cli, ui

# A fixed set, so these tests describe the menu and not the current commands
COMMANDS = {
    "/model": "switch model",
    "/default": "go back to the default model",
    "/image-generate": "make an image from a description",
    "/help": "show these commands",
}


def offered(text):
    completer = ui.CommandCompleter(COMMANDS)
    found = completer.get_completions(Document(text), CompleteEvent())
    return [completion.text for completion in found]


def test_the_menu_offers_commands_as_soon_as_a_slash_is_typed():
    assert offered("/") == list(COMMANDS)
    assert offered("/i") == ["/image-generate"]
    assert offered("/m") == ["/model"]
    assert offered("/IM") == ["/image-generate"]
    assert offered("/image-generate a kite") == []
    assert offered("write a splitter") == []


def test_the_menu_shows_what_each_command_does():
    completer = ui.CommandCompleter(COMMANDS)

    found = list(completer.get_completions(Document("/image"), CompleteEvent()))

    assert "image" in found[0].display_meta_text


def test_without_a_terminal_the_screen_is_plain_text(tmp_path, typed, capsys, openrouter):
    typed("")

    cli.main(["--workspace", str(tmp_path), "--model", "vendor/m"], transport=openrouter())

    out = capsys.readouterr().out
    assert "=== Erlich Code ===" in out
    assert "\x1b[" not in out


def test_symbols_fall_back_to_ascii_on_a_terminal_that_cannot_show_them(monkeypatch):
    class Narrow:
        encoding = "cp1252"

    monkeypatch.setattr(ui.sys, "stdout", Narrow())
    assert ui.glyph("❯", ">") == ">"
    assert ui.glyph("é", "e") == "é"

    class Wide:
        encoding = "utf-8"

    monkeypatch.setattr(ui.sys, "stdout", Wide())
    assert ui.glyph("❯", ">") == "❯"


def type_into_menu(*keys):
    """Type these keys one at a time, pausing as a person would so the menu can
    open, into the real input line. Return the line that was sent."""

    async def typing(pipe):
        session = ui.build_session(COMMANDS, pipe, DummyOutput())
        sent = asyncio.create_task(session.prompt_async("> "))
        for key in keys:
            await asyncio.sleep(0.15)
            pipe.send_text(key)
        return await asyncio.wait_for(sent, 5)

    with create_pipe_input() as pipe:
        return asyncio.run(typing(pipe))


def test_tab_completes_a_command_and_enter_accepts_it_before_running_it():
    # /im, Tab fills in /image-generate, the first Enter accepts, the second sends
    assert type_into_menu("/", "i", "m", "\t", "\r", "\r") == "/image-generate"


def test_tab_cycles_through_the_matches():
    # "/" matches every command; the second Tab moves to the next one
    assert type_into_menu("/", "\t", "\t", "\r", "\r") == list(COMMANDS)[1]


def test_enter_sends_plain_text_straight_away():
    assert type_into_menu("write a splitter", "\r") == "write a splitter"


def test_the_menu_keeps_room_below_the_line_even_at_the_bottom_of_the_screen():
    with create_pipe_input() as pipe:
        session = ui.build_session(COMMANDS, pipe, DummyOutput())

        assert session.reserve_space_for_menu >= 6
