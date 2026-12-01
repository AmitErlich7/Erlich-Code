"""Making one change twice, as a whole file and as a diff, and measuring both."""

import difflib
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from erlich_code.files import extract_code, extract_diff
from erlich_code.openrouter import OpenRouterError, send
from erlich_code.patch import PatchError, patched
from erlich_code.prompts import as_text, build_messages

ATTEMPTS = 2  # the first call and one retry
CHECK_TIMEOUT_SECONDS = 30


@dataclass
class Edit:
    """How one way of editing went. None means a measurement is unavailable."""

    mode: str
    program: Path
    applied: bool
    attempts: int
    tokens: int | None
    cost: float | None
    seconds: float
    test: str = "failed edit"


def new_content(name, original, reply, use_diff):
    """The file's bytes after this reply, or PatchError saying why not."""
    if use_diff:
        diff = extract_diff(reply)
        if diff is None:
            raise PatchError("The reply holds no single diff.")
        return patched(name, original, diff)
    code = extract_code(reply)
    if code is None:
        raise PatchError("The reply needs exactly one complete code block.")
    return code.encode("utf-8")


def total(values):
    """Add the values up, unless any of them is missing."""
    return None if None in values else sum(values)


def make_edit(api_key, model, program, original, request, use_diff, transport):
    """Ask for the change, retrying once, and apply it to the copy."""
    mode = "diff" if use_diff else "whole file"
    messages = build_messages(program.name, as_text(original), request, use_diff)
    tokens, costs = [], []
    applied = False
    started = perf_counter()

    for attempt in range(1, ATTEMPTS + 1):
        label = f"{mode}, attempt {attempt}"
        try:
            reply = send(api_key, model, messages, transport=transport)
        except OpenRouterError as error:
            print(f"{label}: {error}")
            tokens.append(None)
            costs.append(None)
            continue
        tokens.append(reply.output_tokens)
        costs.append(reply.cost)
        print(f"{label}: {reply.summary()}")
        # Keep what the model sent, so a rejected edit can be examined
        saved = program.parent / f"reply-{attempt}.txt"
        saved.write_text(reply.text, encoding="utf-8", newline="")

        try:
            content = new_content(program.name, original, reply.text, use_diff)
            program.write_bytes(content)
        except (PatchError, OSError) as error:
            print(f"{label} not applied: {error}")
            feedback = f"That could not be used: {error}\nReply again."
            messages = messages + [
                {"role": "assistant", "content": reply.text},
                {"role": "user", "content": feedback},
            ]
            continue
        applied = True
        break

    seconds = perf_counter() - started
    return Edit(mode, program, applied, attempt, total(tokens), total(costs), seconds)


def run_check(check, program):
    """Run the user's test with the program's path. Exit status 0 means passed."""
    keys = {"OPENROUTER_API_KEY", "RESPAN_API_KEY"}
    environment = {k: v for k, v in os.environ.items() if k not in keys}
    try:
        done = subprocess.run(
            [sys.executable, "-B", str(check), str(program)],
            cwd=program.parent,
            env=environment,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=CHECK_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return "timed out"
    if done.returncode == 0:
        return "passed"
    print((done.stdout + done.stderr).strip())
    return "FAILED"


def review_and_test(edit, original, check):
    """Show what changed and test it only if the user agrees to run it."""
    name = edit.program.name
    print(f"\n--- {edit.mode}: {edit.program}")
    changes = difflib.unified_diff(
        as_text(original).splitlines(keepends=True),
        as_text(edit.program.read_bytes()).splitlines(keepends=True),
        f"a/{name}",
        f"b/{name}",
    )
    print("".join(changes), end="")
    try:
        question = "Run your test on this model-written code, unisolated? [y/N] "
        answer = input(question).strip().lower()
    except (KeyboardInterrupt, EOFError):
        print()
        answer = ""
    edit.test = run_check(check, edit.program) if answer in {"y", "yes"} else "not run"


def print_table(model, edits):
    print(f"\nComparison for {model}")
    layout = "{:<10} | {:<7} | {:<11} | {:<8} | {:<13} | {:<8} | {}"
    headings = ("mode", "edit", "test", "attempts", "output tokens", "time", "cost")
    print(layout.format(*headings))
    for edit in edits:
        print(
            layout.format(
                edit.mode,
                "applied" if edit.applied else "FAILED",
                edit.test,
                edit.attempts,
                "unavailable" if edit.tokens is None else edit.tokens,
                f"{edit.seconds:.1f} s",
                "unavailable" if edit.cost is None else f"${edit.cost:.6f}",
            )
        )


def compare(api_key, model, target, original, request, check, transport=None):
    """Make the change both ways on identical copies. The target is not touched."""
    folder = Path(tempfile.mkdtemp(prefix="erlich-compare-"))
    edits = []
    for directory, use_diff in (("whole-file", False), ("diff", True)):
        program = folder / directory / target.name
        program.parent.mkdir()
        program.write_bytes(original)
        edits.append(
            make_edit(api_key, model, program, original, request, use_diff, transport)
        )

    for edit in edits:
        if edit.applied:
            review_and_test(edit, original, check)

    print_table(model, edits)
    print(f"Both versions are kept in {folder}")
