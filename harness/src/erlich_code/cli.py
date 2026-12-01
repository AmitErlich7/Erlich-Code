"""Command-line entry point for Erlich Code."""

import argparse
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

from erlich_code.files import extract_code, is_plain_python_name, write_new_file
from erlich_code.openrouter import OpenRouterError, send

NAME = "Erlich Code"
KEY_VARIABLE = "OPENROUTER_API_KEY"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
INSTRUCTIONS = (
    "You write one Python source file named {name}. Reply with the entire file "
    "inside a single fenced code block. Unless asked otherwise, use only the "
    "standard library."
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
        help="OpenRouter model ID. You are asked for one if omitted.",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Project folder to work in (default: the current folder).",
    )
    parser.add_argument(
        "--file",
        default="main.py",
        help="Name of the file to create in the workspace (default: main.py).",
    )
    return parser


def main(argv=None, transport=None):
    args = build_parser().parse_args(argv)

    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        print(f"Workspace is not a folder: {workspace}", file=sys.stderr)
        return 2

    # Check the target before spending a model call on it
    if not is_plain_python_name(args.file):
        print(f"--file must be a plain .py file name: {args.file}", file=sys.stderr)
        return 2
    target = workspace / args.file
    if target.exists():
        print(f"{target} already exists. It was left unchanged.", file=sys.stderr)
        return 2

    print(f"=== {NAME} ===")
    model = (args.model or input("OpenRouter model ID: ")).strip()
    if not model:
        print("No model chosen.", file=sys.stderr)
        return 2

    print(f"Model: {model}")
    print(f"Workspace: {workspace}")

    api_key = read_api_key()
    if not api_key:
        print(f"{KEY_VARIABLE} is not set.", file=sys.stderr)
        return 2

    request = input("Request: ").strip()
    if not request:
        print("No request typed.", file=sys.stderr)
        return 2

    messages = [
        {"role": "system", "content": INSTRUCTIONS.format(name=args.file)},
        {"role": "user", "content": request},
    ]
    try:
        reply = send(api_key, model, messages, transport=transport)
    except OpenRouterError as error:
        print(error, file=sys.stderr)
        return 1

    code = extract_code(reply)
    if code is None:
        print(reply)
        print(
            "No file written: the reply needs exactly one complete code block.",
            file=sys.stderr,
        )
        return 1

    try:
        write_new_file(target, code)
    except OSError as error:
        print(f"No file written: {error}", file=sys.stderr)
        return 1

    print(f"Wrote {target} ({len(code.splitlines())} lines)")
    return 0
