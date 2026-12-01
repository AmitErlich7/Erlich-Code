import pytest

from erlich_code.patch import PatchError, apply_patch

ORIGINAL = b"def add(a, b):\n    return a - b\n\n\ndef double(a):\n    return a + a\n"
FIXED = ORIGINAL.replace(b"a - b", b"a + b")

# Written line by line: the last one is a blank context line, a single space
GOOD_DIFF = (
    "--- a/calc.py\n"
    "+++ b/calc.py\n"
    "@@ -1,3 +1,3 @@\n"
    " def add(a, b):\n"
    "-    return a - b\n"
    "+    return a + b\n"
    " \n"
)

# The first hunk fits the file, the second does not
HALF_BAD_DIFF = GOOD_DIFF + """@@ -5,2 +5,2 @@
 def double(a):
-    return a * 2
+    return 2 * a
"""

CREATE_OTHER = """--- /dev/null
+++ b/other.py
@@ -0,0 +1 @@
+print("extra")
"""


@pytest.fixture
def target(tmp_path):
    path = tmp_path / "calc.py"
    path.write_bytes(ORIGINAL)
    return path


def contents(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def assert_refused(target, diff, reason, original=ORIGINAL):
    before = contents(target.parent)
    with pytest.raises(PatchError, match=reason):
        apply_patch(target, original, diff)
    assert contents(target.parent) == before


def test_applies_a_diff_that_fits(target):
    apply_patch(target, ORIGINAL, GOOD_DIFF)

    assert contents(target.parent) == {"calc.py": FIXED}


def test_accepts_a_diff_without_a_final_newline(target):
    apply_patch(target, ORIGINAL, GOOD_DIFF.rstrip("\n"))

    assert target.read_bytes() == FIXED


def test_refuses_when_the_file_changed_since_it_was_read(target):
    target.write_bytes(ORIGINAL + b"# edited by the user\n")

    assert_refused(target, GOOD_DIFF, "changed since")


def test_refuses_when_the_file_was_removed_since_it_was_read(target):
    target.unlink()

    assert_refused(target, GOOD_DIFF, "Could not read")


def test_applies_nothing_when_one_hunk_does_not_fit(target):
    assert_refused(target, HALF_BAD_DIFF, "does not apply")


@pytest.mark.parametrize("diff", ["", "just change the minus to a plus\n"])
def test_refuses_text_that_is_not_a_diff(target, diff):
    assert_refused(target, diff, "does not apply")


@pytest.mark.parametrize(
    "diff",
    [
        CREATE_OTHER,
        GOOD_DIFF + CREATE_OTHER,
        GOOD_DIFF.replace("calc.py", "../calc.py"),
        "--- a/calc.py\n+++ /dev/null\n@@ -1,6 +0,0 @@\n"
        + "".join(f"-{line}\n" for line in ORIGINAL.decode().splitlines()),
        "diff --git a/calc.py b/new.py\nsimilarity index 100%\n"
        "rename from calc.py\nrename to new.py\n",
    ],
    ids=["new-file", "edit-plus-new-file", "outside", "delete", "rename"],
)
def test_refuses_anything_but_an_edit_of_that_file(target, diff):
    assert_refused(target, diff, "does not apply|only edit calc.py")


def test_keeps_windows_line_endings_and_bom(target):
    windows = b"\xef\xbb\xbf" + ORIGINAL.replace(b"\n", b"\r\n")
    target.write_bytes(windows)

    apply_patch(target, windows, GOOD_DIFF)

    assert target.read_bytes() == windows.replace(b"a - b", b"a + b")
