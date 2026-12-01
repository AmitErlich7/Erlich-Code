import shutil
import subprocess

import pytest

from erlich_code import runner
from erlich_code.cli import main

PASSING = """test_a (test_x.T.test_a) ... ok

----------------------------------------------------------------------
Ran 3 tests in 0.010s

OK
"""

FAILING = """test_a (test_x.T.test_a) ... FAIL

======================================================================
ERROR: test_b (test_x.T.test_b)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/work/tests/test_x.py", line 9, in test_b
    int("x")
ValueError: invalid literal for int() with base 10: 'x'

======================================================================
FAIL: test_a (test_x.T.test_a)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/work/tests/test_x.py", line 5, in test_a
    self.assertEqual(1, 2)
AssertionError: 1 != 2

----------------------------------------------------------------------
Ran 5 tests in 0.020s

FAILED (failures=1, errors=1, skipped=1)
"""


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "ws"
    (folder / "tests").mkdir(parents=True)
    (folder / "main.py").write_text("X = 1\n", encoding="utf-8")
    (folder / ".env").write_text("SECRET=1\n", encoding="utf-8")
    return folder


class FakeDocker:
    def __init__(self, monkeypatch):
        self.commands = []
        self.mounted = []
        self.code, self.output, self.error = 0, PASSING, None
        monkeypatch.setattr(runner.subprocess, "run", self.run, raising=False)

    def run(self, command, **options):
        self.commands.append(command)
        if command[1] != "run":
            return subprocess.CompletedProcess(command, 0, "", "")
        mount = command[command.index("--mount") + 1]
        source = dict(p.split("=", 1) for p in mount.split(",") if "=" in p)["source"]
        folder = runner.Path(source)
        self.mounted = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))
        if self.error:
            raise self.error
        return subprocess.CompletedProcess(command, self.code, "", self.output)


@pytest.fixture
def docker(monkeypatch):
    return FakeDocker(monkeypatch)


def test_runs_in_a_locked_down_throwaway_container(workspace, docker):
    runner.run_tests(workspace, 30)

    command = docker.commands[0]
    text = " ".join(command)
    assert command[:3] == ["docker", "run", "--rm"]
    for option in ("--network none", "--read-only", "--cap-drop ALL", "--pull never"):
        assert option in text
    assert "readonly" in command[command.index("--mount") + 1]
    assert "-e OPENROUTER" not in text and "--env-file" not in text
    assert command[-6:] == ["-m", "unittest", "discover", "-s", "tests", "-v"]


def test_gives_the_container_a_copy_without_hidden_files(workspace, docker):
    (workspace / "__pycache__").mkdir()

    runner.run_tests(workspace, 30)

    assert docker.mounted == ["main.py", "tests"]
    assert str(workspace) not in " ".join(docker.commands[0])


def test_reports_a_passing_run(workspace, docker):
    report = runner.run_tests(workspace, 30)

    assert (report.status, report.passed, report.failed) == ("passed", 3, 0)
    assert report.exit_code == 0


def test_reports_each_failing_test_with_its_error(workspace, docker):
    docker.code, docker.output = 1, FAILING

    report = runner.run_tests(workspace, 30)

    assert (report.status, report.passed, report.failed) == ("failed", 2, 2)
    assert report.failures == [
        ("test_x.T.test_b", "ValueError: invalid literal for int() with base 10: 'x'"),
        ("test_x.T.test_a", "AssertionError: 1 != 2"),
    ]


@pytest.mark.parametrize(
    "code, output, reason",
    [
        (5, "Ran 0 tests in 0.000s\n\nNO TESTS RAN\n", "no tests ran"),
        (0, "Ran 0 tests in 0.000s\n\nOK\n", "no tests ran"),
        (0, "Ran 2 tests in 0.1s\n\nOK (skipped=2)\n", "no tests ran"),
        (0, "", "could not run"),
        (125, "docker: Error response from daemon: No such image\n", "No such image"),
        (1, "failed to connect to the docker API\n", "connect to the docker API"),
    ],
)
def test_leaves_the_result_unverified(workspace, docker, code, output, reason):
    docker.code, docker.output = code, output

    report = runner.run_tests(workspace, 30)

    assert report.status == "unverified"
    assert reason in report.reason


def test_stops_the_container_when_the_tests_time_out(workspace, docker):
    docker.error = subprocess.TimeoutExpired("docker", 7)

    report = runner.run_tests(workspace, 7)

    run, kill = docker.commands
    assert report.status == "unverified"
    assert "timed out after 7 s" in report.reason
    assert kill == ["docker", "kill", run[run.index("--name") + 1]]


def test_explains_when_docker_is_not_installed(workspace, docker):
    docker.error = FileNotFoundError("docker")

    assert "could not run" in runner.run_tests(workspace, 30).reason


def test_command_prints_the_report_without_a_model_or_key(
    workspace, docker, capsys, monkeypatch
):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    docker.code, docker.output = 1, FAILING

    code = main(["--workspace", str(workspace), "--test", "--test-timeout", "12"])

    out = capsys.readouterr().out
    assert code == 1
    assert "python -B -m unittest discover -s tests -v" in out
    assert "Timeout: 12 s" in out
    assert "2 passed, 2 failed (5 run)" in out
    assert "test_x.T.test_a: AssertionError: 1 != 2" in out
    assert "Result: FAILED" in out


def docker_ready():
    if not shutil.which("docker"):
        return False
    probe = ["docker", "image", "inspect", runner.IMAGE] if hasattr(runner, "IMAGE") else None
    return bool(probe) and subprocess.run(probe, capture_output=True).returncode == 0


PROBE = """
import os, socket, unittest


class Isolation(unittest.TestCase):
    def test_no_network(self):
        with self.assertRaises(OSError):
            socket.create_connection(("1.1.1.1", 53), timeout=2)

    def test_no_keys(self):
        self.assertFalse([name for name in os.environ if "API_KEY" in name])

    def test_cannot_write_the_project(self):
        with self.assertRaises(OSError):
            open("main.py", "w")

    def test_cannot_see_hidden_files(self):
        self.assertFalse(os.path.exists(".env"))
"""


@pytest.mark.skipif(not docker_ready(), reason="needs Docker and the test image")
def test_real_container_is_isolated(workspace):
    (workspace / "tests" / "test_probe.py").write_text(PROBE, encoding="utf-8")

    report = runner.run_tests(workspace, 60)

    assert (report.status, report.passed) == ("passed", 4), report.output
