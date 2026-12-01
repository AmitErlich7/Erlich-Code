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


def write_new_file(path, code):
    """Create the file, failing rather than replacing an existing one."""
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(code)
