import json

import pytest

from erlich_code import cli
from erlich_code.index import CodeIndex, is_test_file
from erlich_code.lookup import QuestionsError, grep_hits, load_questions, run_lookup
from test_index import FakeEmbedder

LEDGER = '''def read_payments(path):
    """Read what each payer paid from the csv file."""
    return {}
'''
SETTLE = '''def settle(paid):
    """Work out which person owes which other person."""
    return []
'''
REPORT = '''def no_expenses():
    return ["No expense"]


def summary(total):
    return [f"Total: {total}"]
'''
TESTS = "def test_read_payments():\n    assert read_payments('x') == {}\n"


def question(text, path, function, grep, embedding, kind="exact name"):
    return {
        "kind": kind,
        "question": text,
        "answer": {"path": path, "function": function},
        "grep": grep,
        "embedding": embedding,
    }


QUESTIONS = [
    question("Where is read_payments?", "ledger.py", "read_payments",
             ["def read_payments"], "read payments csv payer"),
    question("Who owes whom?", "settle.py", "settle",
             ["owes"], "which person owes which other person", "plain English"),
]


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "demo"
    (folder / "tests").mkdir(parents=True)
    (folder / "ledger.py").write_text(LEDGER, encoding="utf-8")
    (folder / "settle.py").write_text(SETTLE, encoding="utf-8")
    (folder / "report.py").write_text(REPORT, encoding="utf-8")
    (folder / "tests" / "test_ledger.py").write_text(TESTS, encoding="utf-8")
    return folder


@pytest.fixture
def questions_file(tmp_path):
    file = tmp_path / "questions.json"
    file.write_text(json.dumps({"questions": QUESTIONS}), encoding="utf-8")
    return file


@pytest.mark.parametrize(
    "path, expected",
    [
        ("tests/test_a.py", True),
        ("pkg/test/helpers.py", True),
        ("test_a.py", True),
        ("a_test.py", True),
        ("pkg/conftest.py", True),
        ("ledger.py", False),
        ("latest.py", False),
        ("contest/winner.py", False),
    ],
)
def test_recognises_test_files(path, expected):
    assert is_test_file(path) is expected


def test_the_index_leaves_tests_out(workspace):
    index = CodeIndex(workspace, FakeEmbedder())
    index.refresh()

    assert sorted(index.files) == ["ledger.py", "report.py", "settle.py"]


def test_grep_leads_to_the_function_holding_the_text_not_the_test(workspace):
    hits = grep_hits(workspace, ["read_payments"])

    assert hits == [("ledger.py", 1, 3, "read_payments")]


def test_grep_puts_functions_with_more_of_the_terms_first(workspace):
    (workspace / "both.py").write_text(
        "def one():\n    return 'total'\n\n\ndef two():\n    return 'total owes'\n",
        encoding="utf-8",
    )

    hits = grep_hits(workspace, ["total", "owes"])

    assert [name for _, _, _, name in hits] == ["two", "one", "summary"]


def test_grep_ignores_case_and_returns_at_most_three(workspace):
    (workspace / "many.py").write_text(
        "".join(f"def f{n}():\n    return 'PAYER'\n\n\n" for n in range(6)),
        encoding="utf-8",
    )

    assert len(grep_hits(workspace, ["payer"])) == 3


def test_prints_both_queries_the_results_and_each_methods_score(
    workspace, questions_file, capsys
):
    run_lookup(workspace, questions_file, FakeEmbedder())

    out = capsys.readouterr().out
    assert "Indexed 3 files" in out and "3 added, 0 changed, 0 removed" in out
    assert "Question 1 (exact name): Where is read_payments?" in out
    assert "Marked answer: ledger.py read_payments" in out
    assert "grep terms: def read_payments" in out
    assert "embedding query: read payments csv payer" in out
    assert "1. ledger.py:1-3 read_payments   <- marked answer" in out
    assert "  grep: 2 of 2 hits, lookup time " in out
    assert "  embedding: 2 of 2 hits, lookup time " in out


def test_a_miss_is_reported_as_a_miss(workspace, tmp_path, capsys):
    questions = [question("Where?", "report.py", "summary", ["settle"], "settle")]
    file = tmp_path / "one.json"
    file.write_text(json.dumps({"questions": questions}), encoding="utf-8")

    run_lookup(workspace, file, FakeEmbedder())

    assert "grep: MISS" in capsys.readouterr().out


def test_after_an_edit_the_index_refreshes_and_points_to_the_new_lines(
    workspace, questions_file, capsys
):
    embedder = FakeEmbedder()
    run_lookup(workspace, questions_file, embedder, only=1)
    capsys.readouterr()

    (workspace / "ledger.py").write_text("import csv\n\n\n" + LEDGER, encoding="utf-8")
    run_lookup(workspace, questions_file, embedder, only=1)

    out = capsys.readouterr().out
    assert "0 added, 1 changed, 0 removed" in out
    assert "1. ledger.py:4-6 read_payments   <- marked answer" in out
    assert "Question 2" not in out


def test_a_second_run_embeds_nothing_again(workspace, questions_file, capsys):
    embedder = FakeEmbedder()
    run_lookup(workspace, questions_file, embedder)
    capsys.readouterr()
    before = len(embedder.embedded)

    run_lookup(workspace, questions_file, embedder)

    assert "0 added, 0 changed, 0 removed" in capsys.readouterr().out
    # Only the two questions were embedded
    assert len(embedder.embedded) - before == 2


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "{}",
        '{"questions": []}',
        '{"questions": [{"question": "q"}]}',
        '{"questions": [{"question": "q", "embedding": "e", "grep": [],'
        ' "answer": {"path": "a.py", "function": "f"}}]}',
    ],
)
def test_rejects_a_questions_file_that_cannot_be_used(tmp_path, content):
    file = tmp_path / "bad.json"
    file.write_text(content, encoding="utf-8")

    with pytest.raises(QuestionsError):
        load_questions(file)


def test_rejects_a_question_number_that_does_not_exist(workspace, questions_file):
    with pytest.raises(QuestionsError, match="1 to 2"):
        run_lookup(workspace, questions_file, FakeEmbedder(), only=3)


def test_the_command_needs_no_model_choice_or_key(
    workspace, questions_file, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "OllamaEmbedder", FakeEmbedder)

    code = cli.main(["--workspace", str(workspace), "--lookup", str(questions_file)])

    assert code == 0
    assert "Question 2 (plain English): Who owes whom?" in capsys.readouterr().out


def test_the_command_reports_a_bad_questions_file(workspace, tmp_path, capsys):
    code = cli.main(
        ["--workspace", str(workspace), "--lookup", str(tmp_path / "missing.json")]
    )

    assert code == 1
    assert "Could not read the questions" in capsys.readouterr().err
