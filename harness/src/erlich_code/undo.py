"""Remembering what each request changed, so that /undo can put it back."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Change:
    path: str  # inside the workspace, with forward slashes
    before: bytes | None  # None: the file did not exist
    after: bytes


@dataclass
class Group:
    """Everything one request or command changed."""

    label: str
    changes: list = field(default_factory=list)

    def paths(self):
        return list(dict.fromkeys(change.path for change in self.changes))


class UndoLog:
    """The changes of this session, newest last, grouped by request."""

    def __init__(self):
        self.groups = []
        self.label = ""
        self.current = None  # the group of the request now running

    def begin(self, label):
        """A new request starts. It only appears in the log once it changes a file."""
        self.label = " ".join(label.split())[:60]
        self.current = None

    def record(self, path, before, after):
        """A file was written. before is None if it was created."""
        if self.current is None:
            self.current = Group(self.label)
            self.groups.append(self.current)
        self.current.changes.append(Change(path, before, after))

    def describe(self):
        """One line for each group, newest first."""
        lines = []
        for number, group in enumerate(reversed(self.groups), 1):
            files = ", ".join(group.paths())
            count = len(group.changes)
            edits = f"{count} change" + ("s" if count != 1 else "")
            lines.append(f"{number:4}. {group.label or '(no description)'} - {files} ({edits})")
        return lines

    def undo(self, workspace):
        """Put back what the latest group changed. Return (done, message).

        Nothing is touched unless every file is still exactly as the request
        left it, so work done by hand since then is never overwritten."""
        if not self.groups:
            return False, "Nothing to undo."
        group = self.groups[-1]
        workspace = Path(workspace).resolve()

        # Per file: how it was before the first change, and how the last left it
        first, last = {}, {}
        for change in group.changes:
            first.setdefault(change.path, change.before)
            last[change.path] = change.after

        targets = {}
        for path in first:
            target = (workspace / path).resolve()
            if workspace not in target.parents:
                return False, f"Cannot undo: {path} is outside the workspace."
            targets[path] = target
        for path, target in targets.items():
            try:
                current = target.read_bytes() if target.exists() else None
            except OSError as error:
                return False, f"Cannot undo: could not read {path}: {error}"
            if current != last[path]:
                return False, (
                    f"Cannot undo: {path} was changed after this request. "
                    "Nothing was restored."
                )

        restored, removed = [], []
        try:
            for path, target in targets.items():
                if first[path] is None:
                    target.unlink()
                    removed.append(path)
                    if target.parent != workspace:
                        try:
                            target.parent.rmdir()  # only if it is now empty
                        except OSError:
                            pass
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name(target.name + ".undo")
                    temporary.write_bytes(first[path])
                    os.replace(temporary, target)
                    restored.append(path)
        except OSError as error:
            return False, f"Could not finish undoing: {error}"

        self.groups.pop()
        if group is self.current:
            self.current = None
        parts = []
        if restored:
            parts.append("restored " + ", ".join(restored))
        if removed:
            parts.append("removed " + ", ".join(removed))
        return True, f"Undid {group.label or 'the last change'}: " + " and ".join(parts) + "."
