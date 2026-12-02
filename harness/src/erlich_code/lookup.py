"""Comparing grep with search by meaning on questions about a project."""

import json
import time
from pathlib import Path

from erlich_code.index import RESULTS, CodeIndex, chunks_of, is_test_file
from erlich_code.prompts import as_text
from erlich_code.tools import MAX_BYTES, project_files


class QuestionsError(Exception):
    """The questions file cannot be used."""


def load_questions(path):
    """The questions in the file. Each has a marked answer, grep terms and a
    wording for the embedding search."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        questions = data["questions"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise QuestionsError(f"Could not read the questions in {path}: {error}") from error
    if not isinstance(questions, list) or not questions:
        raise QuestionsError("The questions file holds no questions.")
    for number, item in enumerate(questions, 1):
        try:
            ok = (
                isinstance(item["question"], str)
                and isinstance(item["embedding"], str)
                and isinstance(item["answer"]["path"], str)
                and isinstance(item["answer"]["function"], str)
                and isinstance(item["grep"], list)
                and item["grep"]
                and all(isinstance(term, str) and term for term in item["grep"])
            )
        except (KeyError, TypeError):
            ok = False
        if not ok:
            raise QuestionsError(
                f"Question {number} needs question, answer (path, function), "
                "grep (a list of terms) and embedding."
            )
    return questions


def grep_hits(workspace, terms, count=RESULTS):
    """What grep -i for these terms would lead to, as functions or blocks.

    Searches the same files as the embedding index. Functions that contain more
    of the terms come first, then file order. Returns (path, start, end, name)."""
    found = []
    for path in project_files(workspace):
        file = workspace / path
        if file.suffix != ".py" or is_test_file(path) or file.stat().st_size > MAX_BYTES:
            continue
        try:
            text = as_text(file.read_bytes())
        except (OSError, UnicodeDecodeError):
            continue
        lines = text.splitlines()
        for name, first, last in chunks_of(text):
            body = chr(10).join(lines[first - 1 : last]).lower()
            matched = sum(term.lower() in body for term in terms)
            if matched:
                found.append((-matched, path, first, last, name))
    found.sort()
    return [(path, first, last, name) for _, path, first, last, name in found[:count]]


def show(hits, answer):
    for number, (path, first, last, name) in enumerate(hits, 1):
        mark = "   <- marked answer" if (path, name) == answer else ""
        print(f"      {number}. {path}:{first}-{last} {name}{mark}")
    if not hits:
        print("      (nothing found)")


def run_lookup(workspace, questions_file, embedder, only=None):
    """Print both searches for each question and the score of each method."""
    questions = load_questions(questions_file)
    if only is not None and not 1 <= only <= len(questions):
        raise QuestionsError(f"--question must be from 1 to {len(questions)}.")

    index = CodeIndex(workspace, embedder)
    started = time.perf_counter()
    added, changed, removed = index.refresh()
    indexing = time.perf_counter() - started
    print(
        f"Indexed {len(index.files)} files in {indexing:.2f} s with {embedder.name}: "
        f"{added} added, {changed} changed, {removed} removed."
    )

    scores = {"grep": [0, 0.0], "embedding": [0, 0.0]}
    asked = 0
    for number, item in enumerate(questions, 1):
        if only is not None and number != only:
            continue
        asked += 1
        answer = (item["answer"]["path"], item["answer"]["function"])
        print(f"\nQuestion {number} ({item.get('kind', 'question')}): {item['question']}")
        print(f"  Marked answer: {answer[0]} {answer[1]}")

        started = time.perf_counter()
        grep = grep_hits(workspace, item["grep"])
        grep_time = time.perf_counter() - started
        print(f"  grep terms: {', '.join(item['grep'])}")
        show(grep, answer)

        started = time.perf_counter()
        meaning = [hit[:4] for hit in index.search(item["embedding"])]
        embedding_time = time.perf_counter() - started
        print(f"  embedding query: {item['embedding']}")
        show(meaning, answer)

        for method, hits, seconds in [
            ("grep", grep, grep_time),
            ("embedding", meaning, embedding_time),
        ]:
            hit = any((path, name) == answer for path, _, _, name in hits)
            scores[method][0] += hit
            scores[method][1] += seconds
        print(
            f"  grep: {'HIT' if any((p, n) == answer for p, _, _, n in grep) else 'MISS'}"
            f" in {grep_time * 1000:.1f} ms | embedding: "
            f"{'HIT' if any((p, n) == answer for p, _, _, n in meaning) else 'MISS'}"
            f" in {embedding_time * 1000:.1f} ms"
        )

    print("\nResults, counting a hit when a marked answer is among the first three:")
    for method, (hits, seconds) in scores.items():
        print(f"  {method}: {hits} of {asked} hits, lookup time {seconds * 1000:.1f} ms")
