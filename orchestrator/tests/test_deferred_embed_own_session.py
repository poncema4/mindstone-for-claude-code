"""The embed after a compaction takes the archive of the session that compacted, and pruning never
removes the chunks of a memory that still exists.

The deferred embed is run for real, detached child included, on stub engine modules: nothing here
reaches an embedding server."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hooks"))
import session_end as se  # noqa: E402
import session_start as ss  # noqa: E402

ONE = "11111111-aaaa-4aaa-8aaa-111111111111"
TWO = "22222222-bbbb-4bbb-8bbb-222222222222"


@pytest.fixture
def install(tmp_path, monkeypatch):
    """An install with stub engine modules; returns (transcripts folder, run a compaction)."""
    hooks, transcripts = tmp_path / "hooks", tmp_path / "transcripts"
    hooks.mkdir()
    transcripts.mkdir()
    (hooks / "embedder.py").write_text("class Embedder: pass\n", encoding="utf-8")
    (hooks / "vectorstore.py").write_text(
        "class VectorStore:\n    def __init__(self, db): pass\n    def init_schema(self): pass\n", encoding="utf-8")
    (hooks / "indexer.py").write_text(
        "from pathlib import Path\n"
        "class Indexer:\n    def __init__(self, *a, **k): pass\n"
        "    def index_transcript(self, path):\n"
        "        with open(Path(__file__).with_name('embedded'), 'a') as f: f.write(path.name + '\\n')\n"
        "        return 1\n", encoding="utf-8")
    monkeypatch.setattr(ss, "ORCHESTRATOR_DIR", tmp_path)
    monkeypatch.setattr(ss, "HOOK_FILE", hooks / "session_start.py")
    monkeypatch.setattr(ss, "TRANSCRIPTS_DIR", transcripts)
    monkeypatch.setattr(ss, "DB_PATH", tmp_path / "vectors.db")
    monkeypatch.setattr(ss, "IDENTITY_FILE", tmp_path / "IDENTITY.md")
    monkeypatch.setattr(ss, "HANDOFF_PATH", transcripts / ".handoff.md")
    popen = subprocess.Popen
    monkeypatch.setattr(ss.subprocess, "Popen", lambda *a, **k: popen(*a, **k).wait(60))

    def compact(**hook_input) -> tuple[list[str], str]:
        monkeypatch.setattr(sys, "argv", ["session_start.py"])
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"source": "compact", **hook_input})))
        ss.main()
        done, log = hooks / "embedded", transcripts / ".deferred-embed.log"
        return (done.read_text(encoding="utf-8").split() if done.exists() else [],
                log.read_text(encoding="utf-8") if log.exists() else "")

    return transcripts, compact


def _archive(folder: Path, name: str, age: int) -> None:
    (folder / name).write_text("{}\n", encoding="utf-8")
    os.utime(folder / name, (2_000_000_000 - age,) * 2)


def test_two_sessions_each_embed_their_own_archive(install):
    transcripts, compact = install
    _archive(transcripts, f"{ONE}.jsonl", 20)
    _archive(transcripts, f"{TWO}.jsonl", 10)
    _archive(transcripts, "recall_usage.jsonl", 0)
    compact(session_id=ONE)
    embedded, log = compact(session_id=TWO)
    assert embedded == [f"{ONE}.jsonl", f"{TWO}.jsonl"]
    _archive(transcripts, f"{ONE}.jsonl", 5)  # the other session is the newest now
    assert compact(session_id=TWO)[0][-1] == f"{TWO}.jsonl"
    assert f"{ONE}.jsonl (this session's archive, by session_id)" in log


def test_the_archive_is_looked_up_as_pre_compact_names_it(install):
    transcripts, compact = install
    _archive(transcripts, f"{ONE}.jsonl", 20)
    _archive(transcripts, f"{TWO}.jsonl", 10)
    embedded, log = compact(session_id=TWO, transcript_path=f"/projects/p/{ONE}.jsonl")
    assert embedded == [f"{ONE}.jsonl"] and "(this session's archive, by transcript_path)" in log
    (transcripts / f"{ONE}.jsonl").unlink()
    _archive(transcripts, "33333333-cccc-4ccc-8ccc-333333333333.jsonl", 0)
    embedded, log = compact(session_id=TWO, transcript_path=f"/projects/p/{ONE}.jsonl")
    assert embedded[-1] == f"{TWO}.jsonl" and "(this session's archive, by session_id)" in log


@pytest.mark.parametrize("hook_input, why", [
    ({"session_id": TWO}, f"session {TWO} has no archive"),
    ({}, "no usable session id"),
    ({"session_id": f"../{ONE}"}, "no usable session id"),
    ({"session_id": "recall_usage"}, "no usable session id"),
    ({"transcript_path": "/projects/p/recall_usage.jsonl"}, "no usable session id"),
    ({"transcript_path": f"/projects/p/{TWO}.jsonl"}, f"session {TWO} has no archive"),
    ({"transcript_path": 7, "session_id": None}, "no usable session id"),
])
def test_the_fallback_says_the_archive_is_not_this_sessions(install, hook_input, why):
    transcripts, compact = install
    _archive(transcripts, f"{ONE}.jsonl", 20)
    _archive(transcripts, "recall_usage.jsonl", 0)
    embedded, log = compact(**hook_input)
    assert embedded == [f"{ONE}.jsonl"]
    assert why in log and "this session's archive" not in log


def test_no_session_archive_embeds_nothing(install):
    transcripts, compact = install
    _archive(transcripts, "recall_usage.jsonl", 0)
    assert compact(session_id=ONE) == ([], "")


# ---------------------------------------------------------------- pruning

@pytest.fixture
def store(tmp_path, monkeypatch):
    """A memory folder with two indexed memories; returns (folder, checkpoint, stored paths)."""
    pytest.importorskip("sqlite_vec")
    import embedder
    from vectorstore import VectorStore

    class Stub:
        def __init__(self, *a, **k):
            self.stats = {"truncated": 0, "failed": 0}

        def embed_batch(self, texts):
            return [[1.0] + [0.0] * 767 for _ in texts]

    memory = tmp_path / "Memory"
    memory.mkdir()
    for name in ("feedback_a", "feedback_b"):
        (memory / f"{name}.md").write_text(f"---\nname: {name}\n---\n\n# {name}\n\nbody\n", encoding="utf-8")
    monkeypatch.setattr(embedder, "Embedder", Stub)
    monkeypatch.setattr(se, "MEMORY_DIR", memory)
    monkeypatch.setattr(se, "DB_PATH", tmp_path / "vectors.db")
    monkeypatch.setattr(se, "STATE_PATH", tmp_path / "state.json")

    def stored() -> set[str]:
        s = VectorStore(tmp_path / "vectors.db")
        try:
            return {r[0] for r in s._conn_or_init().execute("SELECT source_path FROM chunks")}
        finally:
            s.close()

    se.reindex_changed_memory()
    assert len(stored()) == 2
    return memory, se.reindex_changed_memory, stored


def test_a_deleted_memory_is_pruned_at_the_second_checkpoint(store):
    memory, checkpoint, stored = store
    (memory / "feedback_a.md").unlink()
    checkpoint()
    assert len(stored()) == 2
    checkpoint()
    assert stored() == {str(memory / "feedback_b.md")}


def test_a_memory_missing_at_one_checkpoint_keeps_its_chunks(store, tmp_path):
    memory, checkpoint, stored = store
    (memory / "feedback_a.md").rename(tmp_path / "away.md")
    checkpoint()
    assert len(stored()) == 2
    (tmp_path / "away.md").rename(memory / "feedback_a.md")
    checkpoint()
    checkpoint()
    assert len(stored()) == 2


@pytest.mark.parametrize("empty", ["emptied", "unreadable"])
def test_a_folder_that_reads_as_empty_prunes_nothing(store, tmp_path, monkeypatch, empty):
    memory, checkpoint, stored = store
    if empty == "emptied":
        for p in list(memory.glob("*.md")):
            p.rename(tmp_path / p.name)
    else:  # what pathlib's glob does with a folder it may not read
        real = Path.glob
        monkeypatch.setattr(Path, "glob", lambda self, pat: iter(()) if self == memory else real(self, pat))
    checkpoint()
    checkpoint()
    assert len(stored()) == 2


def test_an_unread_folder_does_not_count_as_the_first_time_missing(store, tmp_path):
    memory, checkpoint, stored = store
    for n in "ab":
        (memory / f"feedback_{n}.md").rename(tmp_path / f"{n}.md")
    checkpoint()
    (tmp_path / "a.md").rename(memory / "feedback_a.md")  # half restored
    checkpoint()
    assert len(stored()) == 2


@pytest.mark.parametrize("state", ["{", "", "null", "[]", "{}", '{"hit_scan_offsets": {}}', None])
def test_without_the_last_checkpoints_state_nothing_is_pruned(store, tmp_path, state):
    """The state is what tells a first miss from a second one."""
    memory, checkpoint, stored = store
    (memory / "feedback_a.md").unlink()
    if state is None:
        (tmp_path / "state.json").unlink()
    else:
        (tmp_path / "state.json").write_text(state, encoding="utf-8")
    assert checkpoint()[4] == []
    assert len(stored()) == 2
    checkpoint()
    assert stored() == {str(memory / "feedback_b.md")}


def test_a_failed_prune_is_reported_and_retried(store, monkeypatch):
    import sqlite3
    memory, checkpoint, stored = store
    (memory / "feedback_a.md").unlink()
    checkpoint()
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **k | {"timeout": 0.1}))
    writer = connect(se.DB_PATH)
    try:
        writer.execute("BEGIN IMMEDIATE")  # another session is writing
        errors = checkpoint()[4]
    finally:
        writer.close()
    assert any("deleted memories" in e and "locked" in e for e in errors)
    vec = {"chunks": 0, "truncated": 0, "failed": 0, "error": None}
    assert se.not_indexed(vec, 0, errors)  # so the verdict is not OK
    assert checkpoint()[4] == [] and stored() == {str(memory / "feedback_b.md")}


def test_a_file_that_cannot_be_checked_keeps_its_chunks(store, monkeypatch):
    memory, checkpoint, stored = store
    (memory / "feedback_a.md").unlink()

    def denied(path, *a, **k):
        raise PermissionError(13, "denied", str(path))
    monkeypatch.setattr(se.os, "lstat", denied)
    assert se.prune_deleted_memory_chunks(None, memory, stored(), {str(memory / "feedback_b.md")}) == 0


@pytest.mark.skipif(os.name != "nt", reason="paths ignore letter case and slash direction on Windows")
@pytest.mark.parametrize("spelling", [str.upper, lambda p: p.replace("\\", "/")])
def test_another_spelling_of_a_live_memory_is_not_pruned(store, spelling):
    memory, checkpoint, stored = store
    live = {str(p) for p in memory.glob("*.md")}
    # A store that raises if anything is deleted from it.
    assert se.prune_deleted_memory_chunks(None, memory, [spelling(p) for p in stored()], live) == 0


def test_a_linked_memory_folder_keeps_its_chunks(store, tmp_path, monkeypatch):
    memory, checkpoint, stored = store
    link = tmp_path / "link"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(memory), str(link))
    else:
        link.symlink_to(memory, target_is_directory=True)
    monkeypatch.setattr(se, "MEMORY_DIR", link)
    checkpoint()
    checkpoint()
    both = {str(d / f"feedback_{n}.md") for d in (memory, link) for n in "ab"}
    assert stored() == both
    memory.rename(tmp_path / "moved")  # the link's target is briefly gone
    checkpoint()
    assert stored() == both
