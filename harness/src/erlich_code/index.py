"""Finding code by meaning: a cached index of functions and code blocks."""

import ast
import hashlib
import json
import os
from pathlib import Path

import httpx

from erlich_code.prompts import as_text
from erlich_code.tools import MAX_BYTES, ToolError, project_files

MODEL = "embeddinggemma-2:270m"  # the text-only EmbeddingGemma 2
OLLAMA_URL = "http://127.0.0.1:11434/api/embed"
BATCH = 16  # texts sent to the model in one request
TIMEOUT_SECONDS = 120
CACHE_FOLDER = ".erlich"  # hidden, so the model's other tools never show it
CACHE_FILE = "index.json"
BLOCK_LINES = 30  # size of the blocks used for code that has no functions
MAX_CHUNK_CHARS = 2000  # what the embedding model reads of one chunk
RESULTS = 3


class OllamaEmbedder:
    """Embeds text with EmbeddingGemma 2 running in Ollama on this computer.
    Nothing leaves the machine."""

    name = MODEL

    def __init__(self, transport=None):
        self.transport = transport

    def embed_documents(self, documents):
        """Vectors for (title, code) pairs, using the model's document wording."""
        return self.request([f"title: {title} | text: {text}" for title, text in documents])

    def embed_query(self, text):
        """The vector for a question, using the model's search wording."""
        return self.request([f"task: code retrieval | query: {text}"])[0]

    def request(self, inputs):
        vectors = []
        for start in range(0, len(inputs), BATCH):
            batch = inputs[start : start + BATCH]
            try:
                with httpx.Client(transport=self.transport, timeout=TIMEOUT_SECONDS) as client:
                    response = client.post(OLLAMA_URL, json={"model": MODEL, "input": batch})
                body = response.json()
            except (httpx.HTTPError, ValueError) as error:
                raise ToolError(
                    f"Ollama is not answering at {OLLAMA_URL}: {error}. "
                    "Start Ollama, or use search_text."
                ) from error
            found = body.get("embeddings") if isinstance(body, dict) else None
            if not response.is_success or not found or len(found) != len(batch):
                reason = body.get("error") if isinstance(body, dict) else None
                raise ToolError(
                    f"Ollama could not embed the text: {reason or response.status_code}. "
                    f"If the model is missing, run: ollama pull {MODEL}"
                )
            vectors += [[float(x) for x in vector] for vector in found]
        return vectors


def is_test_file(path):
    """True for test code, which is left out so it cannot crowd out the program."""
    parts = path.split("/")
    name = parts[-1]
    return (
        bool({"test", "tests"} & set(parts[:-1]))
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def chunks_of(text):
    """Split source into (name, first line, last line) for each function or
    method. Code with no functions is cut into plain blocks of lines."""
    lines = text.splitlines()
    found = []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        tree = None

    def visit(parent, prefix):
        for node in ast.iter_child_nodes(parent):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                found.append((prefix + node.name, first, node.end_lineno))
            elif isinstance(node, ast.ClassDef):
                visit(node, f"{prefix}{node.name}.")

    if tree is not None:
        visit(tree, "")
    if not found:
        for start in range(1, len(lines) + 1, BLOCK_LINES):
            end = min(start + BLOCK_LINES - 1, len(lines))
            found.append((f"lines {start}-{end}", start, end))
    return found


def signature(lines, first):
    """The line that names the chunk, shown with each result."""
    for line in lines[first - 1 :]:
        if line.strip() and not line.strip().startswith("@"):
            return line.strip()
    return ""


class CodeIndex:
    """Embeds each Python function or block and finds the ones nearest a question."""

    def __init__(self, workspace, embedder, cache=None):
        self.workspace = Path(workspace).resolve()
        self.embedder = embedder
        self.cache = cache or self.workspace / CACHE_FOLDER / CACHE_FILE
        self.files = self.load()  # path -> {"hash": ..., "chunks": [...]}
        self.last_update = (0, 0, 0)  # files added, changed, removed

    def load(self):
        try:
            data = json.loads(self.cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        # Vectors from another model cannot be compared with this one's
        if not isinstance(data, dict) or data.get("model") != self.embedder.name:
            return {}
        files = data.get("files")
        return files if isinstance(files, dict) else {}

    def save(self):
        try:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            payload = {"model": self.embedder.name, "files": self.files}
            temporary = self.cache.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(temporary, self.cache)
        except OSError:
            pass  # the index still works from memory, it is only not kept

    def refresh(self):
        """Bring the index in line with the files: embed what is new or edited,
        forget what is gone. Return (added, changed, removed) file counts."""
        current = {}
        for path in project_files(self.workspace):
            file = self.workspace / path
            if file.suffix != ".py" or is_test_file(path) or file.stat().st_size > MAX_BYTES:
                continue
            try:
                current[path] = file.read_bytes()
            except OSError:
                continue

        added = changed = 0
        for path, content in current.items():
            digest = hashlib.sha256(content).hexdigest()
            known = self.files.get(path)
            if known and known["hash"] == digest:
                continue
            try:
                self.files[path] = self.embed_file(path, content, digest)
            except UnicodeDecodeError:
                continue
            if known:
                changed += 1
            else:
                added += 1
        gone = [path for path in self.files if path not in current]
        for path in gone:
            del self.files[path]

        self.last_update = (added, changed, len(gone))
        if any(self.last_update):
            self.save()
        return self.last_update

    def embed_file(self, path, content, digest):
        text = as_text(content)
        lines = text.splitlines()
        spans = chunks_of(text)
        texts = [
            "\n".join(lines[first - 1 : last])[:MAX_CHUNK_CHARS]
            for _, first, last in spans
        ]
        # The file's path is the title the model reads with each piece of code
        documents = [(f"{path} {name}", text) for (name, _, _), text in zip(spans, texts)]
        vectors = self.embedder.embed_documents(documents) if documents else []
        return {
            "hash": digest,
            "chunks": [
                {
                    "name": name,
                    "start": first,
                    "end": last,
                    "head": signature(lines, first),
                    "vector": [round(x, 5) for x in vector],
                }
                for (name, first, last), vector in zip(spans, vectors)
            ],
        }

    def search(self, query, count=RESULTS):
        """The chunks closest in meaning to the query, best first, as
        (path, start, end, name, head, score)."""
        self.refresh()
        wanted = self.embedder.embed_query(query)
        scored = []
        for path, entry in self.files.items():
            for chunk in entry["chunks"]:
                score = sum(a * b for a, b in zip(wanted, chunk["vector"]))
                scored.append(
                    (path, chunk["start"], chunk["end"], chunk["name"], chunk["head"], score)
                )
        scored.sort(key=lambda hit: (-hit[5], hit[0], hit[1]))
        return scored[:count]
