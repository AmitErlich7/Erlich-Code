import pytest

from erlich_code import cli
from erlich_code.undo import UndoLog
from test_agent import APPLY, CHANGED, DONE, ORIGINAL, READ, Session
from test_images import Server


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "ws"
    folder.mkdir()
    return folder


def write(workspace, path, data):
    file = workspace / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    return file


# The log on its own


def test_with_no_changes_there_is_nothing_to_undo(workspace):
    log = UndoLog()
    log.begin("a request that changed nothing")

    assert log.undo(workspace) == (False, "Nothing to undo.")
    assert log.describe() == []


def test_undo_puts_back_the_exact_bytes_of_an_edited_file(workspace):
    before = b"a = 1\r\nprint(a)\r\n"  # Windows line endings must survive
    after = b"a = 2\r\nprint(a)\r\n"
    file = write(workspace, "main.py", after)
    log = UndoLog()
    log.begin("make a two")
    log.record("main.py", before, after)

    done, message = log.undo(workspace)

    assert done and file.read_bytes() == before
    assert message == "Undid make a two: restored main.py."
    assert log.groups == []


def test_several_edits_of_one_file_are_all_undone_together(workspace):
    file = write(workspace, "main.py", b"3")
    log = UndoLog()
    log.begin("count up")
    log.record("main.py", b"1", b"2")
    log.record("main.py", b"2", b"3")

    assert log.undo(workspace)[0]
    assert file.read_bytes() == b"1"


def test_a_file_the_request_created_is_removed_with_its_empty_folder(workspace):
    write(workspace, "new/inner/made.py", b"x = 1\n")
    log = UndoLog()
    log.begin("add a file")
    log.record("new/inner/made.py", None, b"x = 1\n")

    done, message = log.undo(workspace)

    assert done and "removed new/inner/made.py" in message
    assert not (workspace / "new" / "inner" / "made.py").exists()
    assert not (workspace / "new" / "inner").exists()
    assert workspace.is_dir()  # the workspace itself is never removed


def test_a_folder_that_still_holds_other_files_is_kept(workspace):
    write(workspace, "assets/mine.png", b"mine")
    write(workspace, "assets/made.png", b"made")
    log = UndoLog()
    log.begin("make an image")
    log.record("assets/made.png", None, b"made")

    log.undo(workspace)

    assert (workspace / "assets" / "mine.png").read_bytes() == b"mine"


def test_the_only_file_in_the_workspace_can_be_undone_without_losing_the_folder(
    workspace,
):
    write(workspace, "main.py", b"x")
    log = UndoLog()
    log.begin("create it")
    log.record("main.py", None, b"x")

    log.undo(workspace)

    assert workspace.is_dir() and list(workspace.iterdir()) == []


def test_work_done_by_hand_since_the_request_is_never_overwritten(workspace):
    first = write(workspace, "a.py", b"changed by the request")
    second = write(workspace, "b.py", b"edited by hand afterwards")
    log = UndoLog()
    log.begin("two files")
    log.record("a.py", b"old a", b"changed by the request")
    log.record("b.py", b"old b", b"changed by the request")

    done, message = log.undo(workspace)

    assert not done and "b.py was changed after this request" in message
    # Nothing at all was restored, not even the file that was still untouched
    assert first.read_bytes() == b"changed by the request"
    assert second.read_bytes() == b"edited by hand afterwards"
    assert len(log.groups) == 1


def test_a_missing_file_counts_as_changed(workspace):
    log = UndoLog()
    log.begin("edit")
    log.record("gone.py", b"old", b"new")

    done, message = log.undo(workspace)

    assert not done and "gone.py was changed" in message


def test_a_recorded_path_outside_the_workspace_is_refused(workspace, tmp_path):
    outside = write(tmp_path, "outside.txt", b"new")
    log = UndoLog()
    log.begin("sneaky")
    log.record("../outside.txt", b"old", b"new")

    done, message = log.undo(workspace)

    assert not done and "outside the workspace" in message
    assert outside.read_bytes() == b"new"


def test_requests_are_undone_newest_first_one_at_a_time(workspace):
    file = write(workspace, "main.py", b"3")
    log = UndoLog()
    log.begin("first")
    log.record("main.py", b"1", b"2")
    log.begin("second")
    log.record("main.py", b"2", b"3")

    assert log.describe() == [
        "   1. second - main.py (1 change)",
        "   2. first - main.py (1 change)",
    ]
    log.undo(workspace)
    assert file.read_bytes() == b"2"
    log.undo(workspace)
    assert file.read_bytes() == b"1"
    assert log.undo(workspace) == (False, "Nothing to undo.")


def test_a_long_request_is_shortened_in_the_list():
    log = UndoLog()
    log.begin("word " * 40)
    log.record("a.py", b"1", b"2")

    assert len(log.groups[0].label) <= 60


# In the real program


@pytest.fixture
def session(tmp_path, monkeypatch):
    return Session(tmp_path, monkeypatch)


def test_undo_reverts_the_edit_the_model_made(session, capsys):
    session.run(READ, APPLY, DONE, requests=("make a two", "/undo"))

    assert session.target.read_bytes() == ORIGINAL
    assert "Undid make a two: restored main.py." in capsys.readouterr().out


def test_a_declined_edit_leaves_nothing_to_undo(session, capsys):
    session.run(READ, APPLY, DONE, answers=["n"], requests=("make a two", "/undo"))

    assert session.target.read_bytes() == ORIGINAL
    assert "Nothing to undo." in capsys.readouterr().out


def test_undo_does_not_touch_a_file_edited_by_hand_afterwards(session, capsys):
    def requests():
        yield "make a two"
        # The user edits the file between the request and the undo
        session.target.write_bytes(b"my own work\n")
        yield "/undo"

    session.run(READ, APPLY, DONE, requests=requests())

    assert session.target.read_bytes() == b"my own work\n"
    assert "main.py was changed after this request" in capsys.readouterr().out


def test_undo_list_shows_what_can_be_undone(session, capsys):
    session.run(READ, APPLY, DONE, requests=("make a two", "/undo list"))

    out = capsys.readouterr().out
    assert "1. make a two - main.py (1 change)" in out
    assert session.target.read_bytes() == CHANGED


def test_undo_with_an_unknown_argument_changes_nothing(session, capsys):
    session.run(READ, APPLY, DONE, requests=("make a two", "/undo everything"))

    assert "Usage: /undo or /undo list" in capsys.readouterr().out
    assert session.target.read_bytes() == CHANGED


def test_the_command_is_in_the_menu():
    assert "/undo" in cli.COMMANDS


def test_a_whole_file_answer_can_be_undone(tmp_path, typed, openrouter, capsys):
    (tmp_path / "main.py").write_bytes(b"print('mine')\n")
    typed("rewrite it", "/undo")

    cli.main(
        ["--workspace", str(tmp_path), "--model", "vendor/m", "--whole-file"],
        transport=openrouter(),
    )

    assert (tmp_path / "main.py").read_bytes() == b"print('mine')\n"


def test_a_whole_file_created_in_an_empty_workspace_is_removed_on_undo(
    tmp_path, typed, openrouter
):
    typed("write it", "/undo")

    cli.main(["--workspace", str(tmp_path), "--model", "vendor/m"], transport=openrouter())

    assert tmp_path.is_dir() and not (tmp_path / "main.py").exists()


def test_an_image_can_be_undone_and_its_folder_goes_with_it(tmp_path, typed, capsys):
    typed("/image-generate a red kite", "/undo")
    server = Server()

    cli.main(["--workspace", str(tmp_path), "--model", "vendor/m"], transport=server)

    out = capsys.readouterr().out
    assert out.index("Saved assets/a-red-kite.png") < out.index(
        "Undid /image-generate a red kite: removed assets/a-red-kite.png."
    )
    assert not (tmp_path / "assets").exists()
