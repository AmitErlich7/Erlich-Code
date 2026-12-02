import asyncio

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from erlich_code import cli, ui
from test_agent import APPLY, CHANGED, DONE, ORIGINAL, READ, Session, asks, call


@pytest.fixture
def session(tmp_path, monkeypatch):
    return Session(tmp_path, monkeypatch)


# The second request of some tests changes the file again, from 2 to 3
DIFF_TWO_TO_THREE = (
    "--- a/main.py\n+++ b/main.py\n@@ -1,2 +1,2 @@\n-a = 2\n+a = 3\n print(a)\n"
)
APPLY_AGAIN = asks(call("c9", "apply_diff", path="main.py", diff=DIFF_TWO_TO_THREE))


def asked(session):
    return [p for p in session.prompts if p.startswith("Apply")]


def test_by_default_every_change_is_asked_about(session, capsys):
    session.run(READ, APPLY, DONE)

    assert len(asked(session)) == 1
    assert "Auto mode" not in capsys.readouterr().out


def test_the_auto_command_applies_changes_without_asking(session, capsys):
    session.run(READ, APPLY, DONE, requests=("/auto", "make a two"))

    assert asked(session) == []
    assert session.target.read_bytes() == CHANGED
    out = capsys.readouterr().out
    assert "Auto mode is on: changes are applied without asking." in out
    assert "-a = 1\n+a = 2\n" in out  # the diff is still shown


def test_the_auto_command_switches_back_to_asking(session, capsys):
    session.run(READ, APPLY, DONE, requests=("/auto", "/auto", "make a two"))

    assert len(asked(session)) == 1
    assert "Auto mode is off: you approve each change." in capsys.readouterr().out


def test_the_mode_can_change_between_two_requests(session):
    session.run(
        READ, APPLY, DONE, READ, APPLY_AGAIN, DONE,
        requests=("/auto", "first", "/auto", "second"),
    )

    # The first change went through unasked, and the second was asked about
    assert len(asked(session)) == 1


def test_the_auto_flag_starts_in_auto_mode_and_the_command_leaves_it(session):
    session.run(READ, APPLY, DONE, READ, APPLY_AGAIN, DONE,
                extra=["--auto"], requests=("first", "/auto", "second"))

    assert len(asked(session)) == 1  # only the second request was asked about


def test_a_change_made_in_auto_mode_can_be_undone(session, capsys):
    session.run(READ, APPLY, DONE, requests=("/auto", "make a two", "/undo"))

    assert session.target.read_bytes() == ORIGINAL
    assert "Undid make a two: restored main.py." in capsys.readouterr().out


def test_the_approver_looks_at_the_mode_each_time_it_is_used():
    mode = {"auto": False}
    answers = iter(["n"])
    approve = cli.approver(lambda: mode["auto"])

    import builtins
    original = builtins.input
    builtins.input = lambda prompt="": next(answers)
    try:
        assert approve("a.py", "--- a\n+++ b\n") is False  # asked, and declined
        mode["auto"] = True
        assert approve("a.py", "--- a\n+++ b\n") is True  # not asked at all
    finally:
        builtins.input = original


def test_the_command_is_in_the_menu():
    assert "/auto" in cli.COMMANDS


def test_the_status_line_shows_the_mode_and_shift_tab_changes_it(
    tmp_path, typed, openrouter, monkeypatch
):
    seen = {}

    def read_request(commands, status, models=None, toggle=None):
        seen["status"], seen["toggle"] = status, toggle
        return ""

    monkeypatch.setattr(ui, "read_request", read_request)
    cli.main(["--workspace", str(tmp_path), "--model", "vendor/m"], transport=openrouter())

    assert "ask before changes" in seen["status"]()
    assert "shift+tab" in seen["status"]()
    seen["toggle"]()
    assert "auto mode on" in seen["status"]()
    seen["toggle"]()
    assert "ask before changes" in seen["status"]()


SHIFT_TAB = "\x1b[Z"


def type_keys(toggle, *keys):
    """Type these keys one at a time into the real input line."""
    from erlich_code.cli import COMMANDS

    async def typing(pipe):
        prompt = ui.build_session(COMMANDS, pipe, DummyOutput(), toggle=toggle)
        sent = asyncio.create_task(prompt.prompt_async("> "))
        for key in keys:
            await asyncio.sleep(0.15)
            pipe.send_text(key)
        return await asyncio.wait_for(sent, 5)

    with create_pipe_input() as pipe:
        return asyncio.run(typing(pipe))


def test_shift_tab_in_the_input_line_switches_the_mode_without_typing_anything():
    toggled = []

    line = type_keys(lambda: toggled.append(1), SHIFT_TAB, "hello", "\r")

    assert toggled == [1]
    assert line == "hello"


def test_each_shift_tab_switches_once():
    toggled = []

    type_keys(lambda: toggled.append(1), SHIFT_TAB, SHIFT_TAB, SHIFT_TAB, "x", "\r")

    assert len(toggled) == 3


def test_shift_tab_steps_back_through_an_open_menu_instead_of_switching():
    toggled = []

    line = type_keys(
        lambda: toggled.append(1), "/", "\t", "\t", SHIFT_TAB, "\r", "\r"
    )

    assert toggled == []
    assert line == list(cli.COMMANDS)[0]  # Tab, Tab, then one step back


def test_shift_tab_without_a_handler_does_nothing_and_does_not_fail():
    assert type_keys(None, SHIFT_TAB, "ok", "\r") == "ok"
