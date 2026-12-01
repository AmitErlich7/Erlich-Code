"""The tools a model may call. Every request is checked before it runs."""

import json

from erlich_code.patch import PatchError, apply_patch, patched
from erlich_code.prompts import as_text

MAX_BYTES = 200_000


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


PATH_HELP = "File name inside the workspace, for example main.py"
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
]


class ToolError(Exception):
    """Why a tool request was not carried out. The model is told."""


class Tools:
    """Runs tool requests against one workspace folder."""

    def __init__(self, workspace, approve, test_runner):
        self.workspace = workspace.resolve()
        self.approve = approve  # called with (path, diff), returns True or False
        self.seen = {}  # each file's bytes as the model last saw them
        self.test_runner = test_runner  # called with nothing, returns a Report
        self.report = None  # the latest test run

    def run(self, name, arguments):
        """Carry out one request and return the text to send back."""
        handlers = {
            "read_file": self.read_file,
            "apply_diff": self.apply_diff,
            "run_tests": self.run_tests,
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
        """The file for this path, only if it sits directly in the workspace."""
        # No folders yet, no hidden files such as .env, no Windows stream names
        plain = path and not path.startswith(".") and not set(path) & set("/\\:\0")
        if not plain:
            raise ToolError(f"Not an allowed file name in the workspace: {path!r}")
        file = (self.workspace / path).resolve()
        if file.parent != self.workspace:  # a link pointing elsewhere
            raise ToolError(f"{path} leads outside the workspace.")
        if not file.is_file():
            raise ToolError(f"There is no file called {path}.")
        return file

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
        patched(file.name, original, diff)
        if not self.approve(path, diff):
            return f"The user declined the change to {path}. It is unchanged."
        apply_patch(file, original, diff)
        self.seen[file] = file.read_bytes()
        # Every edit is checked by the whole suite before it can count
        return f"Applied the diff to {path}.\n{self.run_tests()}"

    def run_tests(self):
        self.report = self.test_runner()
        return self.report.for_model()
