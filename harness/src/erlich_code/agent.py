"""The tool loop: call the model, run what it asks for, send back the results."""

import json
import sys
from dataclasses import dataclass
from time import perf_counter

from erlich_code import ui
from erlich_code.openrouter import OpenRouterError, send
from erlich_code.tools import DEFINITIONS
from erlich_code.tracing import now

INSTRUCTIONS = (
    "You are a coding assistant working in a project folder. You are not told "
    "which files to change, so find them: use list_files to see the project, "
    "search_text to find code by its text, semantic_search to find code by what "
    "it does, read_lines for part of a file and read_file for the whole file. Use apply_diff to change a file you have "
    "read, one file at a time, and run_tests to run the test suite; it also "
    "runs after every applied diff. If tests fail, fix the program. You cannot "
    "change the tests. In a diff, start with '--- a/<path>' and '+++ b/<path>' "
    "using the file's path from list_files, give correct @@ line numbers and "
    "counts, keep 3 unchanged lines around each change, and start every "
    "unchanged line with a space. When the work is done, reply with a short "
    "summary and no tool call. Do not claim success while tests fail."
)


@dataclass
class Run:
    """How one request went. None means the model did not report it."""

    calls: int
    changes: int
    reason: str
    seconds: float
    output_tokens: int | None
    cost: float | None
    verified: bool  # the model finished and the last test run passed


def total(values):
    """Add the values up, unless any of them is missing."""
    return None if None in values else sum(values)


def parse_call(call):
    """The (id, name, arguments) of a tool call, or None if it is unusable."""
    try:
        call_id = call["id"]
        name = call["function"]["name"]
        arguments = call["function"].get("arguments") or ""
    except (KeyError, TypeError, AttributeError):
        return None
    if not isinstance(call_id, str) or not isinstance(name, str):
        return None
    return call_id, name, arguments


def describe(name, arguments):
    """One line saying what the model asked for."""
    try:
        values = json.loads(arguments)
        # A diff is shown separately, so only its path is named here
        shown = ", ".join(str(v) for k, v in values.items() if k != "diff")
    except (TypeError, ValueError, AttributeError):
        shown = "?"
    return f"Tool: {name}({shown})"


def summarize(name, result):
    """What a tool found, in a few words, for the default compact display."""
    lines = result.splitlines()
    if name == "list_files":
        if result.startswith("The workspace has no files"):
            return "no files"
        return f"{len(lines)} file" + ("" if len(lines) == 1 else "s")
    if name == "search_text":
        if result.startswith("No matches"):
            return "no matches"
        hits = [line for line in lines if not line.startswith("...")]
        return f"{len(hits)} match" + ("" if len(hits) == 1 else "es")
    if name == "semantic_search":
        return f"{len(lines)} result" + ("" if len(lines) == 1 else "s")
    if name == "read_file":
        return f"{len(lines)} line" + ("" if len(lines) == 1 else "s")
    if name == "read_lines" and lines:
        return lines[0].rstrip(":")
    return (lines[0] if lines else "done")[:80]


def converse(api_key, model, messages, tools, max_calls, trace, transport):
    """Run the loop. Return (calls made, changes applied, why it stopped,
    each call's output tokens, each call's cost)."""
    calls = changes = 0
    tokens, costs = [], []
    while calls < max_calls:
        calls += 1
        started = now()
        try:
            with ui.thinking(f"Calling {model}..."):
                reply = send(
                    api_key, model, messages, transport=transport, tools=DEFINITIONS
                )
        except OpenRouterError as error:
            trace.model_call(started, messages, error=error)
            print(error, file=sys.stderr)
            tokens.append(None)
            costs.append(None)
            return calls, changes, "a model call failed", tokens, costs
        tokens.append(reply.output_tokens)
        costs.append(reply.cost)
        span = trace.model_call(started, messages, reply=reply)
        print(f"Model call {calls}: {reply.summary()}")
        # Text beside tool calls is the model thinking aloud; text without them
        # is its answer, which is always shown
        ui.show_thoughts(
            reply.reasoning.strip(), reply.text.strip() if reply.tool_calls else ""
        )
        if reply.text and not reply.tool_calls:
            print(reply.text)

        if not reply.tool_calls:
            return calls, changes, "the model finished", tokens, costs
        requested = [parse_call(call) for call in reply.tool_calls]
        if None in requested:
            return calls, changes, "the model sent an unusable tool call", tokens, costs

        # The model's request goes back first, then one result for each call ID
        messages.append(reply.message)
        for call_id, name, arguments in requested:
            print(describe(name, arguments))
            started = now()
            previous = tools.report
            result = tools.run(name, arguments)
            trace.tool_call(started, span, call_id, name, arguments, result)
            if result.startswith("Applied"):
                changes += 1
            if tools.report is not previous:
                if result.startswith("Applied"):
                    print(result.splitlines()[0])
                print(tools.report.text())
                print(
                    f"Sent to the model: exit status {tools.report.exit_code} "
                    "and the test output."
                )
            elif result.startswith("Error:") or name == "apply_diff" or ui.thoughts_visible:
                # Errors and declined changes always show; everything a tool
                # returned shows once the user asks for the details
                print(result)
            else:
                print(f"  {ui.glyph('↳', '->')} {summarize(name, result)}")
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": result}
            )

    return calls, changes, "reached the call limit", tokens, costs


def run_agent(api_key, model, request, tools, max_calls, trace, transport=None):
    """Carry out one request with the tools, report how it went and return a Run."""
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": request},
    ]
    print(f"Call limit: {max_calls}")
    started = perf_counter()
    calls, changes, reason, tokens, costs = converse(
        api_key, model, messages, tools, max_calls, trace, transport
    )
    seconds = perf_counter() - started
    summary = f"Model calls: {calls} of {max_calls}. Changes applied: {changes}."
    ending = f"{summary} Stopped: {reason}."
    succeeded = reason == "the model finished"
    print(summary)
    print(f"Stopped: {reason}.")
    if changes:
        # The harness decides success from the last test run, not the model
        verdict = tools.report.verdict()
        print(verdict)
        ending = f"{ending} {verdict}"
        succeeded = succeeded and tools.report.status == "passed"
    if reason == "the model finished":
        ui.celebrate()  # the answer has arrived; the verdict above says how it went
    trace.finish(ending, ok=succeeded)
    return Run(
        calls, changes, reason, seconds, total(tokens), total(costs), succeeded
    )
