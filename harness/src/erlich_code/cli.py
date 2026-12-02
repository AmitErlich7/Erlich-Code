"""Command-line entry point for Erlich Code."""

import argparse
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

from erlich_code.agent import run_agent
from erlich_code.bakeoff import BakeoffError, different_families, run_bakeoff
from erlich_code.compare import compare
from erlich_code.config import load_default_model, save_default_model
from erlich_code.images import IMAGE_MODEL, MAX_PROMPT_CHARS, generate_image, save_image
from erlich_code.index import CodeIndex, OllamaEmbedder
from erlich_code.lookup import QuestionsError, run_lookup
from erlich_code import sounds, ui
from erlich_code.files import extract_code, is_plain_python_name, write_file
from erlich_code.openrouter import OpenRouterError, list_models, send
from erlich_code.picker import (
    MODEL_ID,
    ModelCatalog,
    ask,
    by_number,
    parse_models,
    pick_model,
    search_models,
)
from erlich_code.prompts import as_text, build_messages
from erlich_code.runner import run_tests
from erlich_code.tools import ToolError, Tools, project_files
from erlich_code.tracing import Trace
from erlich_code.undo import UndoLog

NAME = "Erlich Code"
DEFAULT_MODEL = "~deepseek/deepseek-v4-flash-latest"
KEY_VARIABLE = "OPENROUTER_API_KEY"
TRACE_KEY_VARIABLE = "RESPAN_API_KEY"
EXIT_WORDS = {"exit", "quit"}
DEFAULT_MAX_CALLS = 8
DEFAULT_TEST_TIMEOUT = 30
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
CONFIG_FILE = Path.home() / ".config" / "erlich-code" / "config.json"
COMMANDS = {
    "/model": "switch model: type part of a name, or nothing to browse",
    "/default": "go back to the default model",
    "/assert-default": "keep the current model as the default for next sessions",
    "/auto": "apply changes without asking, or ask again (Shift+Tab)",
    "/undo": "undo the last request's changes (/undo list shows them)",
    "/thinking": "show or hide the model's thinking and the full tool output",
    "/sound": "turn the drums and trumpet on or off",
    "/image-generate": "make an image from a description, then return to this model",
    "/help": "show these commands",
}


def read_api_key(variable=KEY_VARIABLE):
    """Return the key from the environment, or else from the harness .env file."""
    key = os.environ.get(variable, "").strip()
    if key:
        return key
    # dotenv_values does not export the key, so child processes never inherit it
    values = dotenv_values(ENV_FILE, encoding="utf-8-sig")
    return (values.get(variable) or "").strip()


def positive_int(text):
    value = int(text) if text.isdecimal() else 0
    if value < 1:
        raise argparse.ArgumentTypeError("must be a whole number, 1 or more")
    return value


def build_parser():
    parser = argparse.ArgumentParser(
        prog="erlich-code",
        description=f"{NAME}: a terminal coding assistant.",
        epilog=f"Set {KEY_VARIABLE} in your environment or in {ENV_FILE}.",
    )
    parser.add_argument(
        "--model",
        help=(
            "OpenRouter model ID. Without it, the default is used: the one kept "
            f"with /assert-default, else {DEFAULT_MODEL}."
        ),
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Project folder to work in (default: the current folder).",
    )
    parser.add_argument(
        "--file",
        default="main.py",
        help="File to create in an empty workspace (default: main.py).",
    )
    parser.add_argument(
        "--whole-file",
        action="store_true",
        help="Change files by replacing them whole instead of using tools.",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help=(
            "Start in auto mode: apply the model's diffs without asking. They "
            "are still shown. Shift+Tab or /auto switches the mode."
        ),
    )
    parser.add_argument(
        "--max-calls",
        type=positive_int,
        default=DEFAULT_MAX_CALLS,
        help=f"Most model calls per request (default: {DEFAULT_MAX_CALLS}).",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="No drums while waiting and no trumpet when a model answers.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run the workspace's tests in an isolated container, then exit.",
    )
    parser.add_argument(
        "--test-timeout",
        type=positive_int,
        default=DEFAULT_TEST_TIMEOUT,
        help=f"Seconds a test run may take (default: {DEFAULT_TEST_TIMEOUT}).",
    )
    parser.add_argument(
        "--lookup",
        metavar="QUESTIONS_FILE",
        help=(
            "Compare grep with search by meaning on the questions in this JSON "
            "file, print both results and each method's hits, then exit."
        ),
    )
    parser.add_argument(
        "--question",
        type=positive_int,
        help="With --lookup: ask only this question number, for example after an edit.",
    )
    parser.add_argument(
        "--compare",
        metavar="TEST_FILE",
        help=(
            "Make one change both as a whole file and as a diff, on copies, and "
            "compare. TEST_FILE is a Python script, outside the workspace, that "
            "takes the program's path and exits 0 when the change works."
        ),
    )
    parser.add_argument(
        "--bakeoff",
        metavar="ACCEPTANCE_TEST",
        help=(
            "Give one request to two models from different families, each on "
            "its own clean copy of the workspace, then check both with this "
            "Python script, which takes the program's path and exits 0 when it "
            "passes. It must be outside the workspace. Prints one row per model."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        metavar="NAME",
        help="With --bakeoff: the two models, by ID or part of a name. Asked for if missing.",
    )
    parser.add_argument(
        "--request",
        help="With --bakeoff: the request to give both models. Asked for if missing.",
    )
    parser.add_argument(
        "--revision",
        default="HEAD",
        help="With --bakeoff: the Git revision every model starts from (default: HEAD).",
    )
    parser.add_argument(
        "--output",
        default="bakeoff-runs",
        help="With --bakeoff: where each model's saved version goes (default: bakeoff-runs).",
    )
    return parser


def choose_models(names, catalog, count=2):
    """Resolve each name to a tool-capable model. A model that is not offered, or
    that lacks tool support, is explained and the user picks another."""
    chosen = []
    pending = list(names or [])
    while len(chosen) < count:
        name = pending.pop(0) if pending else ask(f"Model {len(chosen) + 1} (part of a name): ").strip()
        if not name:
            return None
        model = find_model(name, catalog)
        if not model:
            print(f"{name!r} cannot be used: it is not offered, or it has no tool support.")
            continue
        if model in chosen:
            print(f"{model} is already chosen. Pick a different model.")
            continue
        if different_families([*chosen, model]):
            print(f"{model} is from the same family as {chosen[0]}. Pick another family.")
            continue
        chosen.append(model)
    return chosen


def choose_model(transport=None):
    """Let the user pick from the live list, or type an ID if it is unavailable."""
    try:
        models = parse_models(list_models(transport))
        if not models:
            raise OpenRouterError("The model list holds no usable models.")
    except OpenRouterError as error:
        print(error, file=sys.stderr)
        return input("OpenRouter model ID: ")
    return pick_model(models)


def find_model(name, catalog):
    """The model ID the user means by this name, or "" after saying why not."""
    models = catalog.get()
    if not models:
        if MODEL_ID.fullmatch(name):
            print(f"{catalog.error} Using {name} as typed.", file=sys.stderr)
            return name
        print(f"{catalog.error} Type the full model ID.", file=sys.stderr)
        return ""
    if name in {model.id for model in models}:
        return name

    found = search_models(models, name)
    if not found:
        print(
            f"No model that supports tools matches {name!r}. "
            "Try part of a name, such as deepseek or gemini flash."
        )
        return ""
    if len(found) == 1:
        print(f"Found {found[0].id}")
        return found[0].id

    print(f"Models matching {name!r}:")
    for number, model in enumerate(found, 1):
        print(f"{number:4}. {model.id}  {model.price_label}")
    chosen = by_number(ask("Model number (Enter to cancel): "), found)
    return chosen.id if chosen else ""


def make_image(description, model, api_key, workspace, transport=None, history=None):
    """Switch to the image model, make and save one image, then switch back."""
    if not description:
        print("Usage: /image-generate <what the image should show>")
        return
    if len(description) > MAX_PROMPT_CHARS:
        print(f"The description is too long (over {MAX_PROMPT_CHARS} characters).")
        return
    print(f"Model: {IMAGE_MODEL} (image generation)")
    if history is not None:
        history.begin(f"/image-generate {description}")
    try:
        with ui.waiting_for_answer(), ui.thinking("Generating the image..."):
            picture = generate_image(api_key, IMAGE_MODEL, description, transport)
        path = save_image(workspace, description, picture)
        if history is not None:
            history.record(path, None, picture.data)
    except OpenRouterError as error:
        print(error, file=sys.stderr)
    except OSError as error:
        print(f"Could not save the image: {error}", file=sys.stderr)
    else:
        cost = "unavailable" if picture.cost is None else f"${picture.cost:.6f}"
        print(f"Saved {path} ({len(picture.data)} bytes, {picture.seconds:.1f} s, cost {cost})")
        if picture.note:
            print(picture.note)
        ui.celebrate()
    finally:
        print(f"Model: {model} (back to the model you were using)")


def auto_message(auto):
    if auto:
        return "Auto mode is on: changes are applied without asking. /undo reverts them."
    return "Auto mode is off: you approve each change."


def run_command(
    text, model, default, transport=None, api_key=None, workspace=None, catalog=None,
    history=None, args=None,
):
    """Carry out a slash command. Return the model and default to use next."""
    command, _, argument = text.partition(" ")
    command, argument = command.lower(), argument.strip()

    if command == "/model":
        if argument:
            chosen = find_model(argument, catalog or ModelCatalog(transport))
        else:
            chosen = choose_model(transport).strip()
        if not chosen:
            print(f"Model unchanged: {model}")
        elif not MODEL_ID.fullmatch(chosen):
            print(f"Not a model ID like vendor/model: {chosen!r}", file=sys.stderr)
        else:
            model = chosen
            print(f"Model: {model}")
    elif command == "/default":
        model = default
        print(f"Model: {model} (default)")
    elif command == "/assert-default":
        try:
            save_default_model(CONFIG_FILE, model)
        except OSError as error:
            print(f"Could not save the default model: {error}", file=sys.stderr)
        else:
            default = model
            print(f"Default model for next sessions: {model}")
    elif command == "/thinking":
        shown = ui.toggle_thoughts()
        print("Thinking is " + ("shown" if shown else "hidden"))
    elif command == "/sound":
        sounds.set_enabled(not sounds.enabled)
        print("Sound is " + ("on" if sounds.enabled else "off"))
        if sounds.last_error:
            print(f"The last sound did not play: {sounds.last_error}")
    elif command == "/image-generate":
        make_image(argument, model, api_key, workspace, transport, history)
    elif command == "/auto" and args is not None:
        args.auto = not args.auto
        print(auto_message(args.auto))
    elif command == "/undo":
        if history is None:
            print("Nothing to undo.")
        elif argument.lower() == "list":
            print(chr(10).join(history.describe()) or "Nothing to undo.")
        elif argument:
            print("Usage: /undo or /undo list")
        else:
            print(history.undo(workspace)[1])
    elif command == "/help":
        for name, meaning in COMMANDS.items():
            print(f"  {name}  {meaning}")
    else:
        print(f"Unknown command {command}. Type /help to see the commands.")
    return model, default


def handle_request(
    api_key, model, target, request, args, transport=None, history=None
):
    """Change an existing file with tools, or write a whole file."""
    # The model finds its own files, so any existing Python project uses tools
    in_project = target.exists() or any(
        name.endswith(".py") for name in project_files(target.parent)
    )
    if in_project and not args.whole_file:
        tools = Tools(
            target.parent,
            approver(lambda: args.auto),
            lambda: run_tests(target.parent, args.test_timeout),
            CodeIndex(target.parent, OllamaEmbedder()),
            history,
        )
        trace = Trace(model, request)
        run_agent(
            api_key,
            model,
            request,
            tools,
            args.max_calls,
            trace,
            transport,
        )
        send_trace(trace, api_key, transport)
        return

    current = None
    if target.exists():
        try:
            current = as_text(target.read_bytes())
        except (OSError, UnicodeDecodeError) as error:
            print(f"Could not read {target}: {error}", file=sys.stderr)
            return

    before = target.read_bytes() if target.exists() else None
    messages = build_messages(target.name, current, request, use_diff=False)
    try:
        with ui.thinking(f"Calling {model}..."):
            reply = send(api_key, model, messages, transport=transport)
    except OpenRouterError as error:
        print(error, file=sys.stderr)
        return

    print(f"Model call: {reply.summary()}")
    ui.celebrate()
    saved = save_reply(target, reply.text)
    if saved and history is not None:
        history.record(target.name, before, target.read_bytes())
    if saved and (target.parent / "tests").is_dir():
        report = run_tests(target.parent, args.test_timeout)
        print(report.text())
        print(report.verdict())


def send_trace(trace, api_key, transport=None):
    """Send the trace with Respan's own key. A failure never stops the run."""
    trace_key = read_api_key(TRACE_KEY_VARIABLE)
    if not trace_key:
        print(f"Tracing is off: {TRACE_KEY_VARIABLE} is not set.")
        return
    problem = trace.send(trace_key, secrets=[api_key], transport=transport)
    if problem:
        print(f"Trace not sent: {problem}", file=sys.stderr)
    else:
        print(f"Trace sent to Respan: {trace.id}")


def save_reply(target, reply):
    """Write the whole file from the reply."""
    code = extract_code(reply)
    if code is None:
        print(reply)
        print(
            "No file written: the reply needs exactly one complete code block.",
            file=sys.stderr,
        )
        return False

    try:
        write_file(target, code)
    except OSError as error:
        print(f"No file written: {error}", file=sys.stderr)
        return False

    print(f"Wrote {target} ({len(code.splitlines())} lines)")
    return True


def approver(is_auto):
    """The approval step: show the diff and, unless auto mode is on, ask the user.
    is_auto is asked each time, so switching the mode takes effect at once."""

    def approve(path, diff):
        ui.silence_drums()
        ui.show_diff(diff)
        if is_auto():
            return True
        try:
            answer = input(f"Apply this change to {path}? [y/N] ")
        except (KeyboardInterrupt, EOFError):
            print()
            return False
        return answer.strip().lower() in {"y", "yes"}

    return approve


def comparison_problem(workspace, target, check):
    """Why a comparison cannot start, or None."""
    if not target.is_file():
        return f"--compare needs an existing file to change: {target}"
    if not check.is_file():
        return f"Test file not found: {check}"
    if workspace in check.parents:
        return "The test file must be outside the workspace."
    return None


def run_comparison(api_key, model, target, check, transport=None):
    try:
        original = target.read_bytes()
        as_text(original)
    except (OSError, UnicodeDecodeError) as error:
        print(f"Could not read {target}: {error}", file=sys.stderr)
        return 2
    request = input("Change to request: ").strip()
    if not request:
        print("No change requested.", file=sys.stderr)
        return 2
    compare(api_key, model, target, original, request, check, transport)
    return 0


def run_model_comparison(args, api_key, workspace, catalog, transport=None):
    models = choose_models(args.models, catalog)
    request = (args.request or ask("Request for both models: ")).strip()
    if not models or not request:
        print("No models or no request given.", file=sys.stderr)
        return 2
    try:
        run_bakeoff(
            api_key, models, request, workspace, args.revision,
            Path(args.bakeoff).resolve(), Path(args.output).resolve(),
            args.max_calls, args.test_timeout,
            send_trace=lambda trace: send_trace(trace, api_key, transport),
            transport=transport,
        )  # fmt: skip
    except BakeoffError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def main(argv=None, transport=None):
    args = build_parser().parse_args(argv)

    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        print(f"Workspace is not a folder: {workspace}", file=sys.stderr)
        return 2
    if args.lookup:
        try:
            run_lookup(workspace, args.lookup, OllamaEmbedder(), args.question)
        except (QuestionsError, ToolError) as error:
            print(error, file=sys.stderr)
            return 1
        return 0
    if args.test:
        report = run_tests(workspace, args.test_timeout)
        print(report.text())
        return 0 if report.status == "passed" else 1
    if not is_plain_python_name(args.file):
        print(f"--file must be a plain .py file name: {args.file}", file=sys.stderr)
        return 2
    target = workspace / args.file
    check = Path(args.compare).resolve() if args.compare else None
    if check:
        problem = comparison_problem(workspace, target, check)
        if problem:
            print(problem, file=sys.stderr)
            return 2

    sounds.set_enabled(not args.mute)
    ui.show_title(NAME)
    # The default is the one kept with /assert-default, else the built-in one.
    # The picker opens only when asked for, with /model.
    default = load_default_model(CONFIG_FILE) or DEFAULT_MODEL
    model = (args.model if args.model is not None else default).strip()
    if not model:
        print("No model chosen.", file=sys.stderr)
        return 2

    ui.show_session(model, workspace, args.file, model == default)

    api_key = read_api_key()
    if not api_key:
        print(f"{KEY_VARIABLE} is not set.", file=sys.stderr)
        return 2

    if check:
        return run_comparison(api_key, model, target, check, transport)

    catalog = ModelCatalog(transport)
    if args.bakeoff:
        return run_model_comparison(args, api_key, workspace, catalog, transport)
    history = UndoLog()

    def status():
        dot = ui.glyph("·", "-")
        mode = "auto mode on" if args.auto else "ask before changes"
        return f"{model}  {dot}  {workspace.name}  {dot}  {mode} (shift+tab)"

    def toggle_auto():
        args.auto = not args.auto

    print("Type a request, or /help for commands. To quit, type exit or press Enter.")
    while True:
        try:
            request = ui.read_request(COMMANDS, status, catalog.get, toggle_auto).strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not request or request.lower() in EXIT_WORDS:
            break
        if request.startswith("/"):
            model, default = run_command(
                request, model, default, transport, api_key, workspace, catalog,
                history, args,
            )
            continue
        history.begin(request)
        with ui.waiting_for_answer():
            handle_request(api_key, model, target, request, args, transport, history)
    return 0
