"""Applying a unified diff to one file, completely or not at all."""

import os
import subprocess
import tempfile
from pathlib import Path

BOM = b"\xef\xbb\xbf"


class PatchError(Exception):
    """A diff that was not applied, with the reason."""


def apply_patch(target, original, diff, name=None):
    """Apply the diff to target, which must still hold the bytes in original.

    name is the file's path inside the project, as the diff spells it.
    """
    try:
        current = target.read_bytes()
    except OSError as error:
        raise PatchError(f"Could not read {target.name}: {error}") from error
    if current != original:
        raise PatchError(f"{target.name} changed since it was read.")

    target.write_bytes(patched(name or target.name, original, diff))


def patched(name, original, diff):
    """Return the file's new bytes, working only on a temporary copy."""
    # The model sees plain "\n" text, so match that and restore the style after
    bom = BOM if original.startswith(BOM) else b""
    windows = b"\r\n" in original
    text = original[len(bom) :].replace(b"\r\n", b"\n")
    diff = diff.replace("\r\n", "\n")
    if not diff.endswith("\n"):
        diff += "\n"

    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(text)
        run_git_apply(folder, diff)

        # Anything but a changed copy means the diff did more than edit the file
        entries = [
            path.relative_to(folder).as_posix()
            for path in Path(folder).rglob("*")
            if not path.is_dir()
        ]
        if entries != [name] or copy.is_symlink() or not copy.is_file():
            raise PatchError(f"The diff may only edit {name}.")
        result = copy.read_bytes()

    if result == text:
        raise PatchError(f"The diff does not apply: it changes nothing in {name}.")
    if windows:
        result = result.replace(b"\n", b"\r\n")
    return bom + result


def run_git_apply(folder, diff):
    """Run git apply in the folder. It applies every hunk or none."""
    command = [
        "git",
        "-c",
        "core.autocrlf=false",
        "apply",
        "--whitespace=nowarn",
        "-",
    ]
    # Stop git from treating the temporary folder as part of an outer repository
    environment = dict(os.environ, GIT_CEILING_DIRECTORIES=str(Path(folder).parent))
    try:
        done = subprocess.run(
            command,
            cwd=folder,
            env=environment,
            input=diff.encode("utf-8"),
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PatchError(f"Could not run git apply: {error}") from error
    if done.returncode != 0:
        reason = done.stderr.decode("utf-8", errors="replace").strip()
        raise PatchError(f"The diff does not apply:\n{reason}")
