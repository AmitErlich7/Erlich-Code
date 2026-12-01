"""What the model is told for each way of changing a file."""

from erlich_code.files import fenced

WHOLE_INSTRUCTIONS = (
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


def as_text(content):
    """The file as the model sees it: no BOM and plain newlines."""
    return content.decode("utf-8-sig").replace("\r\n", "\n")


def build_messages(name, current, request, use_diff):
    """Messages for creating (current is None) or changing the file."""
    content = request
    if current is not None:
        wanted = (
            "Return only a unified diff."
            if use_diff
            else "Return the entire updated file."
        )
        content = (
            f"Current {name}:\n{fenced(current)}\n\n"
            f"Change request: {request}\n{wanted}"
        )
    instructions = DIFF_INSTRUCTIONS if use_diff else WHOLE_INSTRUCTIONS
    return [
        {"role": "system", "content": instructions.format(name=name)},
        {"role": "user", "content": content},
    ]
