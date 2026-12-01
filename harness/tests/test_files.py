import pytest

from erlich_code.files import extract_code


@pytest.mark.parametrize(
    "reply",
    [
        "```python\nprint(1)\n\nprint(2)\n```",
        "Here you go:\n\n```py\nprint(1)\n\nprint(2)\n```\nEnjoy.",
        "```\r\nprint(1)\r\n\r\nprint(2)\r\n```\r\n",
    ],
)
def test_returns_the_code_inside_the_block(reply):
    assert extract_code(reply) == "print(1)\n\nprint(2)\n"


def test_keeps_shorter_backtick_lines_inside_a_longer_fence():
    reply = '````python\ndoc = """\n```\n"""\n````'

    assert extract_code(reply) == 'doc = """\n```\n"""\n'


@pytest.mark.parametrize(
    "reply",
    [
        "I cannot help with that.",
        "```python\nprint('cut off')",
        "```python\na = 1\n```\n```python\nb = 2\n```",
        "```python\n\n```",
    ],
)
def test_refuses_a_reply_without_exactly_one_complete_block(reply):
    assert extract_code(reply) is None
