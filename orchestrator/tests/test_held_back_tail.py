"""What a transcript run holds back for the next one is reported exactly (#202).

A run whose last chunks fail to embed stores nothing from there on, together with the whole long turn
they belong to. Indexer.held_back says how many chunks that is and from which transcript line. Here
the next run is always made too, and what it asks the embedder for has to be what was reported."""
from __future__ import annotations

import json
import random
import re
import sqlite3
import sys
from pathlib import Path

import pytest

pytest.importorskip("sqlite_vec")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hooks"))

from indexer import Indexer, chunk_transcript  # noqa: E402
from vectorstore import VectorStore  # noqa: E402

GOOD, FAILED = [0.1] * 768, [0.0] * 768


class Embedder:
    """Fails the texts that hold the word FAIL, and keeps what it was asked for."""

    def __init__(self):
        self.asked: list[str] = []

    def embed_batch(self, texts):
        self.asked = list(texts)
        return [FAILED if "FAIL" in t else GOOD for t in texts]


def turn(*parts: str) -> str:
    """One transcript line. Each part fills a chunk of its own."""
    return short("\n".join(p + " " + "x" * 1500 for p in parts))


def short(text: str) -> str:
    return json.dumps({"type": "user", "message": {"role": "user", "content": text}})


def run(store, path):
    e = Embedder()
    indexer = Indexer(store, e)
    indexer.index_transcript(path)
    return indexer.held_back, e.asked


def first_line(chunk_text: str) -> int:
    return int(re.search(r"turns (\d+)-", chunk_text)[1])


@pytest.fixture
def index(tmp_path):
    """Index `lines`, then run again. Returns what the first run reported, checked against the second."""
    store = VectorStore(tmp_path / "v.db")
    store.init_schema()
    path = tmp_path / "s1.jsonl"

    def check(lines: list[str]):
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        held, _ = run(store, path)
        _, retried = run(store, path)
        assert held == ((len(retried), first_line(retried[0])) if retried else None)
        return held

    yield check
    store.close()


def test_the_chunks_are_what_the_cases_below_say(tmp_path):
    text = "\n".join([turn("a"), turn("b", "c", "d"), turn("e")])
    assert [(c.start_line, c.end_line) for c in chunk_transcript(text, "s1.jsonl")] == [
        (1, 1), (2, 2), (2, 2), (2, 2), (3, 3)]


def test_nothing_is_held_back_when_everything_embeds(index):
    assert index([turn("a"), turn("b", "c")]) is None


def test_a_chunk_that_fails_before_a_good_one_is_dropped_not_held_back(index):
    assert index([turn("a"), turn("FAIL"), turn("b")]) is None


def test_a_long_last_turn_is_held_back_whole(index):
    assert index([turn("a"), turn("b", "c", "FAIL")]) == (3, 2)


def test_a_failed_chunk_before_the_held_turn_is_retried_too(index):
    """Lines of 1 and 3 chunks. Nothing is stored, so the next run starts at line 1, not 2."""
    assert index([turn("FAIL"), turn("b", "c", "FAIL")]) == (4, 1)


def test_a_dropped_chunk_of_a_turn_that_is_partly_stored_is_not_retried(index):
    """The next run starts after line 1, because its first chunk was stored."""
    assert index([turn("a", "FAIL"), turn("b", "c", "FAIL")]) == (3, 2)


def test_a_dropped_chunk_that_reaches_into_the_next_line_is_retried_from_there(index):
    """The failed chunk holds the end of line 1 and all of line 2. Only line 2 is chunked again."""
    long = short("a " + "x" * 1500 + "\nFAIL " + "x" * 900)
    assert index([long, short("line two"), turn("b", "c", "FAIL")]) == (4, 2)


def test_a_later_run_reports_the_same_tail_and_then_a_longer_one(index):
    lines = [turn("a"), turn("b", "c", "FAIL")]
    assert index(lines) == (3, 2)
    assert index(lines) == (3, 2)
    assert index([*lines, turn("FAIL")]) == (4, 2)
    assert index([*lines, turn("FAIL"), turn("d")]) is None


def test_a_rebuild_reports_from_the_first_line(index):
    index([turn("a")] * 5)
    assert index([turn("b", "FAIL")]) == (2, 1)


def test_the_report_of_an_earlier_transcript_is_not_repeated(tmp_path):
    store = VectorStore(tmp_path / "v.db")
    store.init_schema()
    indexer = Indexer(store, Embedder())
    bad = tmp_path / "bad.jsonl"
    bad.write_text(turn("FAIL") + "\n", encoding="utf-8")
    indexer.index_transcript(bad)
    assert indexer.held_back == (1, 1)
    indexer.index_transcript(tmp_path / "missing.jsonl")
    assert indexer.held_back is None
    store.close()


def test_lines_that_another_run_stored_meanwhile_are_not_reported(tmp_path):
    """Two runs overlap. The other one could embed what this one could not."""
    path = tmp_path / "s1.jsonl"
    path.write_text("\n".join([turn("a"), turn("b", "FAIL")]) + "\n", encoding="utf-8", newline="\n")

    class Up:
        def embed_batch(self, texts):
            return [GOOD] * len(texts)

    class Overlapped(Embedder):
        def embed_batch(self, texts):
            other = VectorStore(tmp_path / "v.db")
            Indexer(other, Up()).index_transcript(path)
            other.close()
            return super().embed_batch(texts)

    store = VectorStore(tmp_path / "v.db")
    store.init_schema()
    indexer = Indexer(store, Overlapped())
    indexer.index_transcript(path)
    assert indexer.held_back is None
    assert run(store, path)[1] == []
    store.close()


def test_the_report_is_what_the_next_run_retries_for_any_transcript(tmp_path):
    rng = random.Random(202)
    held_back = 0
    for i in range(40):
        lines = []
        for _ in range(rng.randint(1, 5)):
            parts = [rng.choice(["ok", "FAIL"]) for _ in range(rng.randint(1, 4))]
            lines.append(rng.choice([turn(*parts), short(parts[0]), "not json"]))
        store = VectorStore(tmp_path / f"{i}.db")
        store.init_schema()
        path = tmp_path / f"{i}.jsonl"
        path.write_text("\n".join(lines) + rng.choice(["", "\n"]), encoding="utf-8", newline="\n")
        for _ in range(2):
            held, _ = run(store, path)
            _, retried = run(store, path)
            assert held == ((len(retried), first_line(retried[0])) if retried else None), lines
            held_back += held is not None
            path.write_text("\n".join([*lines, turn("ok", "FAIL")]) + "\n", encoding="utf-8", newline="\n")
        store.close()
    assert held_back > 25


@pytest.mark.parametrize("lines_before", [0, 1])
@pytest.mark.parametrize("good_lines", [0, 1])
def test_a_store_that_is_locked_after_the_save_does_not_undo_it(tmp_path, monkeypatch, lines_before, good_lines):
    """Another process can keep vectors.db locked right after the save. The run did its work then, so it
    has to return what it saved and still report the rest."""
    store = VectorStore(tmp_path / "v.db")
    store.init_schema()
    path = tmp_path / "s1.jsonl"
    before = [turn("z")] * lines_before
    if before:
        path.write_text("\n".join(before), encoding="utf-8", newline="\n")
        run(store, path)
    path.write_text("\n".join([*before, *[turn("a")] * good_lines, turn("b", "c", "FAIL")]) + "\n", encoding="utf-8", newline="\n")
    look, reads = store.max_end_line_for_source, []

    def locked_after_the_first_read(source_path):
        reads.append(source_path)
        if len(reads) > 1:
            raise sqlite3.OperationalError("database is locked")
        return look(source_path)

    monkeypatch.setattr(store, "max_end_line_for_source", locked_after_the_first_read)
    indexer = Indexer(store, Embedder())
    assert indexer.index_transcript(path) == good_lines
    assert indexer.held_back == (3, 1 + lines_before + good_lines)
    store.close()
