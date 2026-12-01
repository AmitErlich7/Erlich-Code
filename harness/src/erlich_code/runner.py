"""Running the project's tests in a throwaway, locked-down container."""

import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

IMAGE = "python:3.12-slim"
TEST_COMMAND = ["python", "-B", "-m", "unittest", "discover", "-s", "tests", "-v"]
ISOLATION = [
    "--pull", "never",
    "--network", "none",
    "--read-only",
    "--tmpfs", "/tmp",
    "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges",
    "--pids-limit", "128",
    "--memory", "256m",
    "--cpus", "1",
    "--user", "65534:65534",
]  # fmt: skip
# docker's own exit codes: it failed before the tests could start
DOCKER_FAILURES = {125, 126, 127}


@dataclass
class Report:
    """What one test run showed. Status is passed, failed or unverified."""

    status: str
    timeout: int
    reason: str = ""
    exit_code: int | None = None
    ran: int = 0
    passed: int = 0
    failed: int = 0
    failures: list = field(default_factory=list)  # (test name, error message)
    output: str = ""

    def for_model(self):
        """The report plus what the model needs to repair a failure."""
        parts = [self.text(), f"Exit status: {self.exit_code}"]
        if self.output:
            parts.append(f"Test output:\n{self.output}")
        return "\n".join(parts)

    def verdict(self):
        """Whether an edit that preceded this run can be called a success."""
        if self.status == "passed":
            return f"Edit verified: all {self.passed} tests passed."
        if self.status == "failed":
            return f"Edit NOT successful: {self.failed} test(s) failing."
        return f"Edit unverified: {self.reason}."

    def text(self):
        lines = [
            f"Test command: {' '.join(TEST_COMMAND)}",
            f"Isolation: Docker {IMAGE}, no network, no keys, read-only copy",
            f"Timeout: {self.timeout} s",
        ]
        if self.status == "unverified":
            lines.append(f"Result: UNVERIFIED, {self.reason}")
            return "\n".join(lines)
        lines.append(
            f"Tests: {self.passed} passed, {self.failed} failed ({self.ran} run)"
        )
        lines += [f"FAILED {name}: {message}" for name, message in self.failures]
        lines.append(f"Result: {self.status.upper()}")
        return "\n".join(lines)


def left_out(folder, names):
    """Hidden files, caches and links never go into the container."""
    return {
        name
        for name in names
        if name.startswith(".")
        or name == "__pycache__"
        or Path(folder, name).is_symlink()
    }


def error_message(block):
    """The exception line from one failure's traceback."""
    lines = [line for line in block.strip().splitlines() if line.strip()]
    for line in reversed(lines):
        if re.match(r"[A-Za-z_][\w.]*(Error|Exception|Failure|Exit|Interrupt)\b", line):
            return line.strip()
    return lines[-1].strip() if lines else "no message"


def failures_in(output):
    found = []
    # Each failure sits between a line of "=" and the next separator
    for block in re.split(r"^={20,}$", output, flags=re.MULTILINE)[1:]:
        heading = re.match(r"\s*(?:ERROR|FAIL): (\S+)(?: \(([^)]*)\))?", block)
        if not heading:
            continue
        name = heading.group(2) or heading.group(1)
        body = re.split(r"^-{20,}$", block, flags=re.MULTILINE)
        found.append((name, error_message(body[1] if len(body) > 1 else block)))
    return found


def read_result(exit_code, output, timeout):
    """Turn unittest's output and exit status into a Report."""
    summaries = re.findall(r"^Ran (\d+) tests? in ", output, flags=re.MULTILINE)
    report = Report(
        "unverified", timeout, exit_code=exit_code, output=output[-8000:]
    )
    if exit_code in DOCKER_FAILURES or not summaries:
        detail = output.strip()[-500:] or f"exit status {exit_code}"
        report.reason = f"the test command could not run: {detail}"
        return report

    def count(label):
        found = re.findall(rf"{label}=(\d+)", output.rsplit("Ran ", 1)[1])
        return int(found[-1]) if found else 0

    report.ran = int(summaries[-1])
    report.failed = (
        count("failures") + count("errors") + count("unexpected successes")
    )
    skipped = count("skipped")
    report.passed = max(report.ran - report.failed - skipped, 0)
    report.failures = failures_in(output)

    if report.failed:
        report.status = "failed"
    elif report.ran == 0 or report.ran == skipped:
        report.reason = "no tests ran"
    elif exit_code == 0:
        report.status = "passed"
    else:
        report.reason = f"the test run ended with exit status {exit_code}"
    return report


def run_tests(workspace, timeout):
    """Run the tests on a copy of the workspace in a new container."""
    name = f"erlich-test-{uuid.uuid4().hex[:12]}"
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "project"
        try:
            shutil.copytree(workspace, copy, ignore=left_out)
        except (OSError, shutil.Error) as error:
            return Report("unverified", timeout, f"could not copy the project: {error}")

        command = [
            "docker", "run", "--rm", "--name", name, *ISOLATION,
            "--mount", f"type=bind,source={copy},target=/work,readonly",
            "--workdir", "/work",
            IMAGE, *TEST_COMMAND,
        ]  # fmt: skip
        try:
            done = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            # Ending the docker client leaves the container running
            subprocess.run(["docker", "kill", name], capture_output=True, timeout=30)
            return Report("unverified", timeout, f"the tests timed out after {timeout} s")
        except OSError as error:
            return Report(
                "unverified", timeout, f"the test command could not run: {error}"
            )

    return read_result(done.returncode, done.stderr + done.stdout, timeout)
