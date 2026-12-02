"""Running one request on several models from the same starting files."""

import io
import re
import shutil
import subprocess
import tarfile
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from erlich_code import ui
from erlich_code.agent import run_agent
from erlich_code.index import CodeIndex, OllamaEmbedder
from erlich_code.runner import IMAGE, ISOLATION, left_out, run_tests
from erlich_code.tools import Tools
from erlich_code.tracing import Trace

# docker's own exit codes: it failed before the check could start
DOCKER_FAILURES = {125, 126, 127}
CHECK_PATH = "/check/acceptance.py"


class BakeoffError(Exception):
    """The comparison cannot start, with the reason."""


@dataclass
class Row:
    """One model's results. None means a measurement is unavailable."""

    model: str
    visible: str = "not run"
    acceptance: str = "not run"
    calls: int = 0
    max_calls: int = 0
    seconds: float | None = None
    tokens: int | None = None
    cost: float | None = None
    stopped: str = ""
    folder: Path | None = None


def vendor(model_id):
    """The family a model belongs to: the part before the slash, without a ~."""
    return model_id.split("/")[0].lstrip("~").lower()


def different_families(models):
    """Why these models do not come from different families, or None."""
    if len({vendor(model) for model in models}) < len(models):
        return "The models must come from different families (different vendors)."
    return None


def git(workspace, *arguments):
    try:
        done = subprocess.run(
            ["git", "-C", str(workspace), *arguments],
            capture_output=True, timeout=60,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BakeoffError(f"git could not run: {error}") from error
    if done.returncode != 0:
        detail = done.stderr.decode("utf-8", "replace").strip()
        raise BakeoffError(f"git {arguments[0]} failed: {detail}")
    return done.stdout


def revision_name(workspace, revision):
    """The short commit ID of the revision the copies start from."""
    return git(workspace, "rev-parse", "--short", revision).decode().strip()


def copy_revision(workspace, revision, destination):
    """Put a clean copy of the workspace, as committed in this revision, here.
    Nothing from the working folder comes along: no edits, no ignored files."""
    prefix = git(workspace, "rev-parse", "--show-prefix").decode().strip()
    # From the top of the repository: inside a folder, git archive would also
    # narrow the tree to that folder's path a second time
    top = git(workspace, "rev-parse", "--show-toplevel").decode().strip()
    archive = git(top, "archive", "--format=tar", f"{revision}:{prefix}")
    destination.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(destination, filter="data")


def folder_name(model):
    return re.sub(r"[^A-Za-z0-9.-]+", "-", model).strip("-") or "model"


def visible_result(report):
    """The visible unit test result in a few words."""
    if report.status == "unverified":
        return f"unverified: {report.reason}"[:80]
    return f"{report.status} ({report.passed}/{report.ran})"


def run_acceptance(folder, script, timeout):
    """Run the acceptance test on a saved version, in the same kind of locked-down
    container as the visible tests. Return (status, detail)."""
    name = f"erlich-check-{uuid.uuid4().hex[:12]}"
    with tempfile.TemporaryDirectory() as scratch:
        copy = Path(scratch) / "project"
        try:
            shutil.copytree(folder, copy, ignore=left_out)
        except (OSError, shutil.Error) as error:
            return "could not run", f"could not copy the project: {error}"
        command = [
            "docker", "run", "--rm", "--name", name, *ISOLATION,
            "--mount", f"type=bind,source={copy},target=/work,readonly",
            "--mount", f"type=bind,source={script},target={CHECK_PATH},readonly",
            "--workdir", "/work",
            IMAGE, "python", "-B", CHECK_PATH, "/work/splitter.py",
        ]  # fmt: skip
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=timeout,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True, timeout=30)
            return "could not run", f"timed out after {timeout} s"
        except OSError as error:
            return "could not run", str(error)

    detail = (done.stdout.strip() or done.stderr.strip()).splitlines()
    detail = detail[-1] if detail else ""
    if done.returncode == 0:
        return "passed", ""
    if done.returncode in DOCKER_FAILURES:
        return "could not run", detail or f"docker exit status {done.returncode}"
    return "failed", detail or f"exit status {done.returncode}"


def run_model(
    api_key, model, folder, request, script, max_calls, timeout, send_trace,
    transport=None,
):
    """Give one model the request on its own copy, then check what it delivered."""
    row = Row(model, max_calls=max_calls, folder=folder)
    trace = Trace(model, request)

    def approve(path, diff):
        ui.show_diff(diff)  # the same automatic edits for every model
        return True

    tools = Tools(
        folder,
        approve,
        lambda: run_tests(folder, timeout),
        CodeIndex(folder, OllamaEmbedder()),
    )
    started = perf_counter()
    try:
        run = run_agent(api_key, model, request, tools, max_calls, trace, transport)
    except Exception as error:  # noqa: BLE001 - one model's crash must not end the rest
        row.seconds = perf_counter() - started
        row.stopped = f"crashed: {type(error).__name__}: {error}"
        print(row.stopped)
    else:
        row.calls, row.stopped = run.calls, run.reason
        row.seconds, row.tokens, row.cost = run.seconds, run.output_tokens, run.cost
    if send_trace:
        send_trace(trace)

    # Both checks run after the model has stopped, on the saved version
    row.visible = visible_result(run_tests(folder, timeout))
    status, detail = run_acceptance(folder, script, timeout)
    row.acceptance = f"{status}: {detail}" if detail else status
    return row


def money(value):
    return "unavailable" if value is None else f"${value:.4f}"


def table(rows):
    """One row per model, as text."""
    heads = ["Model", "Visible tests", "Acceptance", "Calls", "Time", "Out tokens", "Cost"]
    body = [
        [
            row.model,
            row.visible,
            row.acceptance,
            f"{row.calls}/{row.max_calls}",
            "unavailable" if row.seconds is None else f"{row.seconds:.1f} s",
            "unavailable" if row.tokens is None else str(row.tokens),
            money(row.cost),
        ]
        for row in rows
    ]
    widths = [max(len(line[i]) for line in [heads, *body]) for i in range(len(heads))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip()
             for line in [heads, ["-" * w for w in widths], *body]]  # fmt: skip
    lines.append("")
    lines += [f"{row.model} stopped because {row.stopped or 'unknown'}." for row in rows]
    return "\n".join(lines)


def run_bakeoff(
    api_key, models, request, workspace, revision, script, output, max_calls,
    timeout, send_trace=None, transport=None,
):
    """Run the request on each model from a clean copy of the same revision, save
    each result under output, then check them all. Return the rows."""
    if not script.is_file():
        raise BakeoffError(f"Acceptance test not found: {script}")
    if workspace.resolve() in script.resolve().parents:
        raise BakeoffError("The acceptance test must be outside the workspace.")
    problem = different_families(models)
    if problem:
        raise BakeoffError(problem)
    commit = revision_name(workspace, revision)
    print(f"Starting every model from {commit} ({revision}) of {workspace.name}/")
    print(f"Request: {request}")
    print(f"Call limit: {max_calls}. Acceptance test: {script.name} (kept outside the workspace)")

    rows = []
    for model in models:
        folder = output / commit / folder_name(model)
        if folder.exists():
            raise BakeoffError(f"{folder} already exists. Choose another --output.")
        copy_revision(workspace, revision, folder)
        print(f"\n=== {model} ===")
        rows.append(
            run_model(
                api_key, model, folder, request, script, max_calls, timeout,
                send_trace, transport,
            )
        )
    print("\n" + table(rows))
    print("\nSaved versions:")
    for row in rows:
        print(f"  {row.model}: {row.folder}")
    return rows
