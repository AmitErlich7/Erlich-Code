"""Command-line entry point for Erlich Code."""

import argparse
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

from erlich_code.compare import compare
from erlich_code.files import (
    extract_code,
    extract_diff,
    is_plain_python_name,
    write_file,
)
from erlich_code.openrouter import OpenRouterError, list_models, send
from erlich_code.patch import PatchError, apply_patch, patched
from erlich_code.picker import parse_models, pick_model
from erlich_code.prompts import as_text, build_messages

NAME = "Erlich Code"
KEY_VARIABLE = "OPENROUTER_API_KEY"
EXIT_WORDS = {"exit", "quit"}
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def read_api_key():
    """Return the key from the environment, or else from the harness .env file."""
    key = os.environ.get(KEY_VARIABLE, "").strip()
    if key:
        return key
    # dotenv_values does not export the key, so child processes never inherit it
    values = dotenv_values(ENV_FILE, encoding="utf-8-sig")
    return (values.get(KEY_VARIABLE) or "").strip()


def build_parser():
    parser = argparse.ArgumentParser(
        prog="erlich",
        description=f"{NAME}: a terminal coding assistant.",
        epilog=f"Set {KEY_VARIABLE} in your environment or in {ENV_FILE}.",
    )
    parser.add_argument(
        "--model",
        help="OpenRouter model ID. You pick from a list if omitted.",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Project folder to work in (default: the current folder).",
    )
    parser.add_argument(
        "--file",
        default="main.py",
        help="File in the workspace to create or change (default: main.py).",
    )
    parser.add_argument(
        "--whole-file",
        action="store_true",
        help="Change files by replacing them whole instead of applying a diff.",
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
    return parser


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


def handle_request(api_key, model, target, request, whole_file, transport=None):
    """Create or change the file as requested, or report why not."""
    original = current = None
    if target.exists():
        try:
            original = target.read_bytes()
            current = as_text(original)
        except (OSError, UnicodeDecodeError) as error:
            print(f"Could not read {target}: {error}", file=sys.stderr)
            return

    # A new file has nothing to diff against, so it always arrives whole
    use_diff = original is not None and not whole_file
    messages = build_messages(target.name, current, request, use_diff)
    try:
        reply = send(api_key, model, messages, transport=transport)
    except OpenRouterError as error:
        print(error, file=sys.stderr)
        return

    print(f"Model call: {reply.summary()}")
    if use_diff:
        apply_reply(target, original, reply.text)
    else:
        save_reply(target, reply.text)


def save_reply(target, reply):
    """Write the whole file from the reply."""
    code = extract_code(reply)
    if code is None:
        print(reply)
        print(
            "No file written: the reply needs exactly one complete code block.",
            file=sys.stderr,
        )
        return

    try:
        write_file(target, code)
    except OSError as error:
        print(f"No file written: {error}", file=sys.stderr)
        return

    print(f"Wrote {target} ({len(code.splitlines())} lines)")


def apply_reply(target, original, reply):
    """Preview the diff from the reply and apply it if the user approves."""
    diff = extract_diff(reply)
    if diff is None:
        print(reply)
        print("Not applied: the reply holds no single diff.", file=sys.stderr)
        return

    print(diff, end="")
    try:
        # Try it on a copy first, so a bad patch is never offered for approval
        patched(target.name, original, diff)
        if not approved(f"Apply this change to {target.name}? [y/N] "):
            print("Not applied. The file is unchanged.")
            return
        apply_patch(target, original, diff)
    except (PatchError, OSError) as error:
        print(f"{error}\nThe file was left as it was.", file=sys.stderr)
        return

    print(f"Applied the change to {target}")


def approved(question):
    try:
        return input(question).strip().lower() in {"y", "yes"}
    except (KeyboardInterrupt, EOFError):
        print()
        return False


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


def main(argv=None, transport=None):
    args = build_parser().parse_args(argv)

    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        print(f"Workspace is not a folder: {workspace}", file=sys.stderr)
        return 2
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

    print(f"=== {NAME} ===")
    chosen = args.model if args.model is not None else choose_model(transport)
    model = chosen.strip()
    if not model:
        print("No model chosen.", file=sys.stderr)
        return 2

    print(f"Model: {model}")
    print(f"Workspace: {workspace}")
    print(f"File: {args.file}")

    api_key = read_api_key()
    if not api_key:
        print(f"{KEY_VARIABLE} is not set.", file=sys.stderr)
        return 2

    if check:
        return run_comparison(api_key, model, target, check, transport)

    print("Type a request. To quit, type exit or press Enter on an empty line.")
    while True:
        try:
            request = input("Request: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not request or request.lower() in EXIT_WORDS:
            break
        handle_request(api_key, model, target, request, args.whole_file, transport)
    return 0
