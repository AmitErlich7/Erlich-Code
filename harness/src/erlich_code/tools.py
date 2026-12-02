"""The tools a model may call. Every request is checked before it runs."""

import json
import os
from pathlib import Path, PurePosixPath

from erlich_code.patch import PatchError, apply_patch, patched
from erlich_code.prompts import as_text

MAX_BYTES = 200_000
MAX_LISTED = 500
MAX_HITS = 100
MAX_LINES = 400
# Never listed, searched or read: caches, dependencies, Git data and secrets
SKIPPED_FOLDERS = {"__pycache__", "node_modules", "venv", "build", "dist"}
SKIPPED_SUFFIXES = {".pyc", ".pyo", ".pem", ".key"}


def is_skipped(parts):
    """True if a path inside the workspace is hidden, generated or a dependency."""
    return any(
        part.startswith(".") or part in SKIPPED_FOLDERS or part.endswith(".egg-info")
        for part in parts
    ) or PurePosixPath(parts[-1]).suffix in SKIPPED_SUFFIXES


def project_files(workspace):
    """Every file the tools may show, as sorted paths with forward slashes."""
    found = []
    for folder, names, files in os.walk(workspace):
        relative = Path(folder).relative_to(workspace)
        base = relative.parts
        # Links could lead out of the workspace, so they are never followed
        names[:] = sorted(
            name
            for name in names
            if not is_skipped((*base, name)) and not os.path.islink(os.path.join(folder, name))
        )
        for name in files:
            parts = (*base, name)
            if not is_skipped(parts) and not os.path.islink(os.path.join(folder, name)):
                found.append("/".join(parts))
    return sorted(found)


def definition(name, description, **parameters):
    """A tool in the format OpenRouter expects. All parameters are strings."""
    properties = {
        key: {"type": "string", "description": text} for key, text in parameters.items()
    }
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(parameters),
            },
        },
    }


PATH_HELP = "File path inside the workspace, for example main.py or app/util.py"
DEFINITIONS = [
    definition("read_file", "Return the contents of a file.", path=PATH_HELP),
    definition(
        "apply_diff",
        "Change a file you have read by applying a unified diff. The whole diff "
        "applies or nothing does.",
        path=PATH_HELP,
        diff="Unified diff with '--- a/<path>' and '+++ b/<path>' headers",
    ),
    definition(
        "run_tests",
        "Run the project's full unit test suite and return the results. It "
        "also runs by itself after every applied diff.",
    ),
    definition(
        "list_files",
        "List the project's files, one path per line, with their line counts.",
    ),
    definition(
        "read_lines",
        "Return some lines of a file, each with its line number.",
        path=PATH_HELP,
        start="First line to return, counting from 1",
        end="Last line to return",
    ),
    definition(
        "search_text",
        "Search every file for text, ignoring case. Each hit is returned as "
        "path:line: the matching line.",
        text="The exact text to look for, not a pattern",
    ),
    definition(
        "semantic_search",
        "Find code by meaning. Describe what the code does in plain English. "
        "Returns the three best matching functions or blocks as "
        "path:first-last with their first line. Read them with read_lines.",
        query="What the code does, in plain English",
    ),
]


class ToolError(Exception):
    """Why a tool request was not carried out. The model is told."""


class Tools:
    """Runs tool requests against one workspace folder."""

    def __init__(self, workspace, approve, test_runner, index=None, history=None):
        self.workspace = workspace.resolve()
        self.approve = approve  # called with (path, diff), returns True or False
        self.seen = {}  # each file's bytes as the model last saw them
        self.test_runner = test_runner  # called with nothing, returns a Report
        self.report = None  # the latest test run
        self.index = index  # finds code by meaning, or None if it is off
        self.history = history  # remembers each edit for /undo, or None

    def run(self, name, arguments):
        """Carry out one request and return the text to send back."""
        handlers = {
            "read_file": self.read_file,
            "apply_diff": self.apply_diff,
            "run_tests": self.run_tests,
            "list_files": self.list_files,
            "read_lines": self.read_lines,
            "search_text": self.search_text,
            "semantic_search": self.semantic_search,
        }
        try:
            if name not in handlers:
                raise ToolError(f"There is no tool called {name!r}.")
            return handlers[name](**self.checked(name, arguments))
        except (ToolError, PatchError, OSError, UnicodeDecodeError) as error:
            return f"Error: {error}"

    def checked(self, name, arguments):
        """The arguments the tool declares, once they are all present strings."""
        try:
            # Some models send nothing at all to a tool without arguments
            values = json.loads(arguments or "{}")
        except (TypeError, ValueError) as error:
            raise ToolError(f"The arguments are not valid JSON: {error}") from error
        if not isinstance(values, dict):
            raise ToolError("The arguments must be a JSON object.")

        for tool in DEFINITIONS:
            if tool["function"]["name"] == name:
                required = tool["function"]["parameters"]["required"]
        for key in required:
            if not isinstance(values.get(key), str):
                raise ToolError(f"The argument {key!r} must be given as a string.")
        return {key: values[key] for key in required}

    def resolve(self, path):
        """The file for this path, only if it sits inside the workspace."""
        # No drive letters, no Windows stream names, no climbing out with ..
        parts = path.split("/")
        plain = path and not set(path) & set("\\:\0") and not path.startswith("/")
        if not plain or {"", ".", ".."} & set(parts) or is_skipped(parts):
            raise ToolError(f"Not an allowed file path in the workspace: {path!r}")
        file = (self.workspace / path).resolve()
        if self.workspace not in file.parents:  # a link pointing elsewhere
            raise ToolError(f"{path} leads outside the workspace.")
        if is_skipped(file.relative_to(self.workspace).parts):
            raise ToolError(f"Not an allowed file path in the workspace: {path!r}")
        if not file.is_file():
            raise ToolError(f"There is no file called {path}.")
        return file

    def name_of(self, file):
        return file.relative_to(self.workspace).as_posix()

    def text_of(self, path):
        """The path's text with plain newlines, and the file it came from."""
        file = self.resolve(path)
        if file.stat().st_size > MAX_BYTES:
            raise ToolError(f"{path} is too large to read.")
        return as_text(file.read_bytes()), file

    def read_file(self, path):
        file = self.resolve(path)
        if file.stat().st_size > MAX_BYTES:
            raise ToolError(f"{path} is too large to read.")
        content = file.read_bytes()
        text = as_text(content)
        self.seen[file] = content
        return text

    def apply_diff(self, path, diff):
        file = self.resolve(path)
        original = self.seen.get(file)
        if original is None:
            raise ToolError(f"Read {path} first, then send the diff.")
        if file.read_bytes() != original:
            raise ToolError(f"{path} changed since it was read. Read it again.")

        # Try it on a copy first, so only a diff that applies is offered
        name = self.name_of(file)
        patched(name, original, diff)
        if not self.approve(path, diff):
            return f"The user declined the change to {path}. It is unchanged."
        apply_patch(file, original, diff, name)
        self.seen[file] = file.read_bytes()
        if self.history is not None:
            self.history.record(name, original, self.seen[file])
        # Every edit is checked by the whole suite before it can count
        return f"Applied the diff to {path}.\n{self.run_tests()}"

    def run_tests(self):
        self.report = self.test_runner()
        return self.report.for_model()

    def list_files(self):
        lines = []
        for path in project_files(self.workspace)[:MAX_LISTED]:
            try:
                count = len(as_text((self.workspace / path).read_bytes()).splitlines())
                lines.append(f"{path} ({count} lines)")
            except (OSError, UnicodeDecodeError):
                lines.append(f"{path} (not text)")
        return "\n".join(lines) or "The workspace has no files yet."

    def read_lines(self, path, start, end):
        first, last = whole_number(start, "start"), whole_number(end, "end")
        if first < 1 or last < first:
            raise ToolError("Give start and end as line numbers, with start at least 1.")
        lines = self.text_of(path)[0].splitlines()
        if first > len(lines):
            raise ToolError(f"{path} has only {len(lines)} lines.")
        last = min(last, first + MAX_LINES - 1, len(lines))
        shown = [f"{number}: {lines[number - 1]}" for number in range(first, last + 1)]
        return f"{path} lines {first}-{last} of {len(lines)}:\n" + "\n".join(shown)

    def search_text(self, text):
        if not text.strip():
            raise ToolError("Give some text to search for.")
        needle = text.lower()
        hits = []
        for path in project_files(self.workspace):
            try:
                lines = self.text_of(path)[0].splitlines()
            except (ToolError, OSError, UnicodeDecodeError):
                continue  # too large or not text
            for number, line in enumerate(lines, 1):
                if needle in line.lower():
                    hits.append(f"{path}:{number}: {line.strip()}")
        if not hits:
            return f"No matches for {text!r}."
        more = len(hits) - MAX_HITS
        note = f"\n... and {more} more. Search for something more specific." if more > 0 else ""
        return "\n".join(hits[:MAX_HITS]) + note

    def semantic_search(self, query):
        if self.index is None:
            raise ToolError("Search by meaning is not available. Use search_text.")
        if not query.strip():
            raise ToolError("Describe the code you are looking for.")
        hits = self.index.search(query)
        if not hits:
            return "The index holds no Python code yet."
        return NL.join(
            f"{path}:{start}-{end} {head} (score {score:.2f})"
            for path, start, end, _, head, score in hits
        )


NL = chr(10)


def whole_number(value, name):
    if not value.strip().isdecimal():
        raise ToolError(f"The argument {name!r} must be a whole number.")
    return int(value)
