"""Command-line entry point for Erlich Code."""

import argparse
import sys
from pathlib import Path

NAME = "Erlich Code"


def build_parser():
    parser = argparse.ArgumentParser(
        prog="erlich",
        description=f"{NAME}: a terminal coding assistant.",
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
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        print(f"Workspace is not a folder: {workspace}", file=sys.stderr)
        return 2

    print(f"=== {NAME} ===")
    model = (args.model or input("OpenRouter model ID: ")).strip()
    if not model:
        print("No model chosen.", file=sys.stderr)
        return 2

    print(f"Model: {model}")
    print(f"Workspace: {workspace}")
    return 0
