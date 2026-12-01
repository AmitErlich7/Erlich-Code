"""Command-line entry point for Erlich Code."""

import argparse
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

from erlich_code.files import (
    extract_code,
    extract_diff,
    fenced,
    is_plain_python_name,
    write_file,
)
from erlich_code.openrouter import OpenRouterError, list_models, send
from erlich_code.patch import PatchError, apply_patch, patched
from erlich_code.picker import parse_models, pick_model

NAME = "Erlich Code"
KEY_VARIABLE = "OPENROUTER_API_KEY"
EXIT_WORDS = {"exit", "quit"}
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
INSTRUCTIONS = (
    "You write one Python source file named {name}. Reply with the entire file "
    "inside a single fenced code block. Unless asked otherwise, use only the "
    "standard library."
)
DIFF_INSTRUCTIONS = (
    "You change one Python source file named {name}. Reply with only a unified "
    "diff of your change, inside a single fenced code block. Start with "
    "'--- a/{name}' and '+++ b/{name}'. Give each hunk an @@ header with correct "
    "line numbers and counts, and 3 unchanged lines before and after the change "
    "where the file has them. Every unchanged line, including a blank one, "
    "starts with a space."
)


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
    original = None
    content = request
    if target.exists():
        try:
            original = target.read_bytes()
            current = original.decode("utf-8-sig").replace("\r\n", "\n")
        except (OSError, UnicodeDecodeError) as error:
            print(f"Could not read {target}: {error}", file=sys.stderr)
            return
        wanted = (
            "Return the entire updated file."
            if whole_file
            else "Return only a unified diff."
        )
        content = (
            f"Current {target.name}:\n{fenced(current)}\n\n"
            f"Change request: {request}\n{wanted}"
        )

    # A new file has nothing to diff against, so it always arrives whole
    use_diff = original is not None and not whole_file
    instructions = DIFF_INSTRUCTIONS if use_diff else INSTRUCTIONS
    messages = [
        {"role": "system", "content": instructions.format(name=target.name)},
        {"role": "user", "content": content},
    ]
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
