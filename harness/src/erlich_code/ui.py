"""The terminal look, in the style of Claude Code: a title panel, a ruled input
line with a live command menu and a status line, a spinner while the model
works, and coloured diffs.

Everything falls back to plain text when the input or output is not a terminal
(a pipe, a log file, the tests), so scripts and tests see the same lines as before.
"""

import sys
from contextlib import contextmanager

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion, ThreadedCompleter
from prompt_toolkit.filters import completion_is_selected, has_completions
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from erlich_code import sounds
from erlich_code.picker import search_models

ACCENT = "#d97757"
SUGGESTIONS = 8  # model names offered while typing /model
STYLE = Style.from_dict(
    {
        "prompt": f"{ACCENT} bold",
        "bottom-toolbar": "noreverse #888888",
        "completion-menu": "bg:default #888888",
        "completion-menu.completion": "bg:default #888888",
        "completion-menu.completion.current": f"bg:default {ACCENT} bold",
        "completion-menu.meta.completion": "bg:default #666666",
        "completion-menu.meta.completion.current": "bg:default #aaaaaa",
    }
)


def glyph(symbol, fallback):
    """The symbol, or plain ASCII when this terminal's encoding cannot show it."""
    try:
        symbol.encode(sys.stdout.encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        return fallback
    return symbol


def interactive():
    """True when a person is at a terminal, not a pipe or a test."""
    return sys.stdin.isatty() and sys.stdout.isatty()


class CommandCompleter(Completer):
    """Offers the slash commands as soon as a line starts with a slash."""

    def __init__(self, commands, models=None):
        self.commands = commands
        self.models = models  # called to get the models, which may take a moment

    def get_completions(self, document, complete_event):
        typed = document.text_before_cursor
        if self.models and typed.lower().startswith("/model "):
            name = typed[len("/model ") :].lstrip()
            for model in search_models(self.models(), name, SUGGESTIONS):
                yield Completion(
                    model.id, start_position=-len(name), display_meta=model.price_label
                )
            return
        if not typed.startswith("/") or " " in typed:
            return
        for name, meaning in self.commands.items():
            if name.startswith(typed.lower()):
                yield Completion(name, start_position=-len(typed), display_meta=meaning)


def show_title(name):
    if interactive():
        Console().print(Text(f"{glyph('✻', '*')} {name}", style=f"bold {ACCENT}"))
    else:
        print(f"=== {name} ===")


def show_session(model, workspace, file, is_default):
    """The model, workspace and file this session works with."""
    suffix = " (default)" if is_default else ""
    if not interactive():
        print(f"Model: {model}{suffix}")
        print(f"Workspace: {workspace}")
        print(f"File: {file}")
        return
    body = Text()
    body.append("Model      ", style="dim")
    body.append(f"{model}{suffix}\n")
    body.append("Workspace  ", style="dim")
    body.append(f"{workspace}\n")
    body.append("File       ", style="dim")
    body.append(str(file))
    Console().print(Panel(body, border_style=ACCENT, expand=False, padding=(0, 2)))


def command_keys(toggle=None):
    """Tab fills in the command; Enter on a highlighted command accepts it
    instead of sending the line, so a second Enter runs it. Shift+Tab steps
    back through the menu, or, with no menu open, calls toggle() to switch
    between asking before each change and applying changes automatically."""
    keys = KeyBindings()

    @keys.add("tab")
    def next_match(event):
        buffer = event.current_buffer
        if buffer.complete_state:
            buffer.complete_next()
        else:
            buffer.start_completion(select_first=True)

    @keys.add("s-tab")
    def previous_match_or_toggle(event):
        if event.current_buffer.complete_state:
            event.current_buffer.complete_previous()
        elif toggle is not None:
            toggle()
            event.app.invalidate()  # redraw the status line with the new mode

    @keys.add("enter", filter=has_completions & completion_is_selected)
    def accept_match(event):
        event.current_buffer.complete_state = None

    return keys


def build_session(commands, input=None, output=None, models=None, toggle=None):
    """The input line. input and output are for tests; None means the terminal."""
    return PromptSession(
        # Threaded, so loading the model list never freezes the typing
        completer=ThreadedCompleter(CommandCompleter(commands, models)),
        complete_while_typing=True,
        key_bindings=command_keys(toggle),
        style=STYLE,
        # Room below the line for the menu, even when it sits at the screen's bottom
        reserve_space_for_menu=8,
        input=input,
        output=output,
    )


_session = None


def read_request(commands, status, models=None, toggle=None):
    """Ask for the next request. Raises KeyboardInterrupt or EOFError as input() does.

    In a terminal the line sits between two rules, typing a slash opens a live
    menu of commands, and a status line under it shows status()."""
    global _session
    if not interactive():
        return input("Request: ")
    if _session is None:
        _session = build_session(commands, models=models, toggle=toggle)
    console = Console()
    console.rule(style="dim")
    return _session.prompt(
        [("class:prompt", glyph("❯", ">") + " ")],
        bottom_toolbar=lambda: f" {status()}  {glyph('·', '-')}  / for commands",
    )


@contextmanager
def thinking(label):
    """A spinner while something slow runs. Silent when not in a terminal."""
    if not interactive():
        yield
        return
    with Console().status(
        f"[{ACCENT}]{label}[/]", spinner=glyph("⠋", "") and "dots" or "line"
    ):
        yield


@contextmanager
def waiting_for_answer():
    """Drums from the moment a request is fired until it is answered, at most
    five seconds. Once, for the whole request, not for each model call."""
    if interactive():
        sounds.start_waiting()
    try:
        yield
    finally:
        sounds.stop()  # the drums only; a trumpet that has begun plays on


def silence_drums():
    """Quiet, for example while the user decides on a change."""
    sounds.stop()


thoughts_visible = False  # the model's thinking is hidden until asked for
hint_shown = False


def toggle_thoughts():
    """Show or hide the model's thinking. Return whether it is now shown."""
    global thoughts_visible
    thoughts_visible = not thoughts_visible
    return thoughts_visible


def show_thoughts(reasoning, narration):
    """What the model thought or said on the way, when the user asked to see it.
    When it is hidden, one hint says how to show it."""
    global hint_shown
    if not (reasoning or narration):
        return
    if not thoughts_visible:
        if not hint_shown:
            hint_shown = True
            note = "Thinking hidden. Type /thinking to show it."
            if interactive():
                Console().print(Text(note, style="dim italic"))
            else:
                print(note)
        return
    for kind, text in (("Thinking", reasoning), ("Note", narration)):
        if not text:
            continue
        if interactive():
            console = Console()
            console.print(Text(f"{glyph('✻', '*')} {kind}", style=f"dim {ACCENT}"))
            console.print(Text(text, style="dim italic"))
        else:
            print(f"{kind}: {text}")


def celebrate():
    """The trumpet fanfare, when there is a person to hear it."""
    if interactive():
        sounds.win()


def show_diff(diff):
    """Print a diff, with additions in green and removals in red in a terminal."""
    if not interactive():
        print(diff, end="" if diff.endswith(chr(10)) else chr(10))
        return
    console = Console()
    for line in diff.splitlines():
        if line.startswith(("+++", "---")):
            style = "bold"
        elif line.startswith("+"):
            style = "green"
        elif line.startswith("-"):
            style = "red"
        elif line.startswith("@@"):
            style = "cyan"
        else:
            style = ""
        console.print(Text(line, style=style))
