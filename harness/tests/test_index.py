import json
import math
import re
import zlib

import httpx
import pytest

from erlich_code.index import CodeIndex, OllamaEmbedder, chunks_of
from erlich_code.runner import Report
from erlich_code.tools import DEFINITIONS, ToolError, Tools

DIMENSIONS = 64

LEDGER = '''"""Reading payments."""


def read_payments(path):
    """Return what each payer paid."""
    return {}


class Book:
    def add_payment(self, payer, amount):
        self.total = amount
'''
REPORT = '''def summary(total):
    return [f"Total: {total}"]
'''


class FakeEmbedder:
    """Turns words into a fixed-size vector, so texts sharing words are close.
    It remembers how many texts it was asked to embed."""

    name = "fake-words"

    def __init__(self):
        self.embedded = []

    def embed_query(self, text):
        return self.embed([text])[0]

    def embed_documents(self, documents):
        return self.embed([text for _, text in documents])

    def embed(self, texts):
        self.embedded += texts
        vectors = []
        for text in texts:
            vector = [0.0] * DIMENSIONS
            for word in re.findall(r"[a-z]+", text.lower()):
                vector[zlib.crc32(word.encode()) % DIMENSIONS] += 1.0
            length = math.sqrt(sum(x * x for x in vector)) or 1.0
            vectors.append([x / length for x in vector])
        return vectors


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "ws"
    (folder / "pkg").mkdir(parents=True)
    (folder / "pkg" / "ledger.py").write_text(LEDGER, encoding="utf-8")
    (folder / "report.py").write_text(REPORT, encoding="utf-8")
    (folder / "notes.txt").write_text("payer amount total\n", encoding="utf-8")
    (folder / ".hidden.py").write_text("def payer(): pass\n", encoding="utf-8")
    return folder


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def index(workspace, embedder):
    return CodeIndex(workspace, embedder)


def test_splits_python_into_functions_methods_and_nothing_else():
    names = [(name, first, last) for name, first, last in chunks_of(LEDGER)]

    assert names == [
        ("read_payments", 4, 6),
        ("Book.add_payment", 10, 11),
    ]


def test_cuts_code_without_functions_into_blocks():
    text = "\n".join(f"x{n} = {n}" for n in range(70)) + "\n"

    assert chunks_of(text) == [
        ("lines 1-30", 1, 30),
        ("lines 31-60", 31, 60),
        ("lines 61-70", 61, 70),
    ]


def test_code_that_does_not_parse_still_gets_blocks():
    assert chunks_of("def broken(:\n    pass\n") == [("lines 1-2", 1, 2)]


def test_finds_the_function_that_matches_the_question(index):
    hits = index.search("add payment to the book for a payer", count=3)

    path, start, end, name, head, score = hits[0]
    assert (path, start, end, name) == ("pkg/ledger.py", 10, 11, "Book.add_payment")
    assert head == "def add_payment(self, payer, amount):"
    assert score > hits[-1][5]


def test_returns_each_function_once_with_at_most_the_count_asked_for(index):
    assert len(index.search("payer", count=2)) == 2
    assert len({hit[:4] for hit in index.search("payer", count=9)}) == 3


def test_indexes_only_visible_python_files(index):
    index.refresh()

    assert sorted(index.files) == ["pkg/ledger.py", "report.py"]


def test_the_cache_is_reused_so_nothing_is_embedded_again(workspace, embedder):
    CodeIndex(workspace, embedder).refresh()
    before = len(embedder.embedded)

    second = CodeIndex(workspace, embedder)
    second.refresh()

    assert (workspace / ".erlich" / "index.json").is_file()
    assert second.last_update == (0, 0, 0)
    assert len(embedder.embedded) == before


def test_an_edit_re_embeds_only_that_file_and_points_to_the_new_lines(
    workspace, embedder, index
):
    assert index.search("summary of the total")[0][:3] == ("report.py", 1, 2)
    before = len(embedder.embedded)

    (workspace / "report.py").write_text(
        "import sys\n\n\n" + REPORT + "\n\ndef other():\n    return 1\n",
        encoding="utf-8",
    )
    hits = index.search("summary of the total")

    assert index.last_update == (0, 1, 0)
    assert hits[0][:3] == ("report.py", 4, 5)
    # Two functions in the edited file plus the question, nothing else
    assert len(embedder.embedded) - before == 3


def test_a_new_file_is_found_and_a_deleted_file_is_forgotten(workspace, index):
    index.refresh()
    (workspace / "money.py").write_text(
        "def convert_currency(amount):\n    return amount\n", encoding="utf-8"
    )
    (workspace / "report.py").unlink()

    hits = index.search("convert currency")

    assert index.last_update == (1, 0, 1)
    assert hits[0][0] == "money.py"
    assert "report.py" not in index.files
    saved = json.loads((workspace / ".erlich" / "index.json").read_text("utf-8"))
    assert sorted(saved["files"]) == ["money.py", "pkg/ledger.py"]


def test_a_cache_from_another_model_is_not_trusted(workspace, embedder):
    CodeIndex(workspace, embedder).refresh()
    other = FakeEmbedder()
    other.name = "another-model"

    fresh = CodeIndex(workspace, other)
    fresh.refresh()

    assert fresh.last_update == (2, 0, 0)


def test_a_damaged_cache_is_rebuilt(workspace, embedder):
    CodeIndex(workspace, embedder).refresh()
    (workspace / ".erlich" / "index.json").write_text("{not json", encoding="utf-8")

    fresh = CodeIndex(workspace, embedder)
    fresh.refresh()

    assert fresh.last_update == (2, 0, 0)


def test_the_cache_is_hidden_from_the_models_other_tools(workspace, index):
    index.refresh()
    tools = Tools(workspace, lambda path, diff: True, lambda: Report("passed", 30))

    listing = tools.run("list_files", "{}")
    read = tools.run("read_file", json.dumps({"path": ".erlich/index.json"}))

    assert ".erlich" not in listing
    assert read.startswith("Error:")


def ask(tools, query):
    return tools.run("semantic_search", json.dumps({"query": query}))


def test_the_model_can_search_by_meaning_and_gets_paths_and_line_ranges(
    workspace, index
):
    tools = Tools(workspace, lambda p, d: True, lambda: Report("passed", 30), index)

    lines = ask(tools, "add payment to the book").splitlines()

    assert len(lines) == 3
    assert lines[0].startswith("pkg/ledger.py:10-11 def add_payment(self, payer")
    assert re.search(r"\(score -?\d\.\d\d\)$", lines[0])


def test_semantic_search_is_offered_last_and_needs_a_question(workspace, index):
    tools = Tools(workspace, lambda p, d: True, lambda: Report("passed", 30), index)

    assert DEFINITIONS[-1]["function"]["name"] == "semantic_search"
    assert ask(tools, "  ").startswith("Error:")
    assert tools.run("semantic_search", "{}").startswith("Error:")


def test_without_an_index_the_tool_says_so(workspace):
    tools = Tools(workspace, lambda p, d: True, lambda: Report("passed", 30))

    assert "not available" in ask(tools, "payments")


def test_an_empty_project_has_nothing_to_find(tmp_path, embedder):
    tools = Tools(
        tmp_path, lambda p, d: True, lambda: Report("passed", 30),
        CodeIndex(tmp_path, embedder),
    )

    assert ask(tools, "anything") == "The index holds no Python code yet."


def ollama(handler):
    return OllamaEmbedder(httpx.MockTransport(handler))


def test_documents_and_questions_use_the_models_own_wording():
    sent = []

    def handle(request):
        sent.append(json.loads(request.content))
        count = len(sent[-1]["input"])
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * count})

    embedder = ollama(handle)
    embedder.embed_documents([("pkg/f.py f", "def f(): pass")])
    embedder.embed_query("what does f do")

    assert sent[0] == {
        "model": "embeddinggemma-2:270m",
        "input": ["title: pkg/f.py f | text: def f(): pass"],
    }
    assert sent[1]["input"] == ["task: code retrieval | query: what does f do"]


def test_many_texts_are_sent_in_batches_and_keep_their_order():
    sizes = []

    def handle(request):
        texts = json.loads(request.content)["input"]
        sizes.append(len(texts))
        return httpx.Response(200, json={"embeddings": [[float(len(t))] for t in texts]})

    vectors = ollama(handle).embed_documents([("t", "x" * n) for n in range(1, 40)])

    assert sizes == [16, 16, 7]
    assert [v[0] for v in vectors] == [float(n + len("title: t | text: ")) for n in range(1, 40)]


def test_a_missing_model_tells_you_how_to_get_it():
    def handle(request):
        return httpx.Response(404, json={"error": 'model "embeddinggemma" not found'})

    with pytest.raises(ToolError, match="ollama pull embeddinggemma-2:270m"):
        ollama(handle).embed_documents([("t", "x")])


def test_an_unreachable_ollama_is_reported_to_the_model_as_a_tool_error(workspace):
    def handle(request):
        raise httpx.ConnectError("refused")

    tools = Tools(
        workspace, lambda p, d: True, lambda: Report("passed", 30),
        CodeIndex(workspace, ollama(handle)),
    )

    result = ask(tools, "payments")

    assert result.startswith("Error: Ollama is not answering")
    assert "search_text" in result
