"""Turning a model reply into a source file."""

import re

OPENING_FENCE = re.compile(r" {0,3}(`{3,})[^`]*$")
CLOSING_FENCE = re.compile(r" {0,3}(`{3,})\s*$")
FILE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*\.py")


def is_plain_python_name(name):
    """True for a bare .py file name: no folders, drive or leading dot."""
    return FILE_NAME.fullmatch(name) is not None


def extract_code(reply):
    """Return the code from the reply's only complete code block, or None."""
    blocks = []
    fence = None
    for line in reply.replace("\r\n", "\n").split("\n"):
        if fence is None:
            opening = OPENING_FENCE.match(line)
            if opening:
                fence, body = opening.group(1), []
            continue
        closing = CLOSING_FENCE.match(line)
        if closing and len(closing.group(1)) >= len(fence):
            blocks.append("\n".join(body))
            fence = None
        else:
            body.append(line)

    # An unclosed fence usually means the reply was cut off
    if fence is not None or len(blocks) != 1 or not blocks[0].strip():
        return None
    return blocks[0] + "\n"


def fenced(code):
    """Wrap code in a fence longer than any run of backticks inside it."""
    longest = max((len(run) for run in re.findall(r"`+", code)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{code.rstrip(chr(10))}\n{fence}"


def write_file(path, code):
    """Create or replace the file with the code."""
    path.write_text(code, encoding="utf-8", newline="\n")


def extract_diff(reply):
    """Return the diff from a reply, fenced or bare, or None."""
    block = extract_code(reply)
    if block is not None:
        return block
    if reply.startswith(("--- ", "diff --git ")):
        return reply.rstrip("\n") + "\n"
    return None
