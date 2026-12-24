"""How far each transcript was scanned for memory use survives a checkpoint and a second session.

The offsets were kept in .memory-index-state.json. A checkpoint holds its copy of that file while it
embeds and then writes it back without them, so the next turn counted the whole transcript again."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[1] / "hooks"
sys.path.insert(0, str(HOOKS))
import oscompat  # noqa: E402
import session_end as se  # noqa: E402

DAMAGED = ["", "{", "null", "[]", "[1, 2]", "7", '{"one.jsonl": "12"}', '{"one.jsonl": null, "two.jsonl": -4}', "\xff"]


class Store:
    """Two sessions, `one` and `two`, on one install. Each cites the memory feedback_<name>_rule."""

    def __init__(self, root: Path):
        self.memory, self.transcripts = root / "memory", root / "transcripts"
        self.state, self.offsets = root / ".memory-index-state.json", root / ".hit-scan-offsets.json"
        self.db = root / "vectors.db"
        for d in (self.memory, self.transcripts):
            d.mkdir()
        for name in ("one", "two"):
            (self.memory / f"feedback_{name}_rule.md").write_text(
                f"---\nname: {name}\nhits: 0\n---\n\nbody\n", encoding="utf-8", newline="\n")

    def archive(self, name: str) -> Path:
        return self.transcripts / f"{name}.jsonl"

    def write(self, name: str, times: int = 1) -> None:
        record = json.dumps({"type": "assistant", "message": {"content": f"I used feedback_{name}_rule here"}})
        with self.archive(name).open("a", encoding="utf-8", newline="\n") as f:
            f.write((record + "\n") * times)

    def turn(self, name: str) -> list[str]:
        self.write(name)
        return se.auto_increment_hits(self.archive(name))

    def hits(self, name: str) -> int:
        text = (self.memory / f"feedback_{name}_rule.md").read_text(encoding="utf-8")
        return int(text.split("hits: ")[1].split("\n")[0])

    def saved(self) -> dict:
        return json.loads(self.offsets.read_text(encoding="utf-8"))


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = Store(tmp_path)
    monkeypatch.setattr(se, "MEMORY_DIR", s.memory)
    monkeypatch.setattr(se, "DB_PATH", s.db)
    monkeypatch.setattr(se, "STATE_PATH", s.state)
    monkeypatch.setattr(se, "HIT_OFFSETS_PATH", s.offsets, raising=False)
    return s


def _checkpoint(monkeypatch, during=lambda: None) -> None:
    """The memory reindex of a checkpoint, with `during` run while it embeds."""
    pytest.importorskip("sqlite_vec")
    import embedder

    class Stub:
        def __init__(self, *a, **k):
            self.stats = {"truncated": 0, "failed": 0}

        def embed_batch(self, texts):
            during()
            return [[1.0] + [0.0] * 767 for _ in texts]

    monkeypatch.setattr(embedder, "Embedder", Stub)
    se.reindex_changed_memory()


def test_turns_of_two_sessions_during_a_checkpoint_are_counted_once(store, monkeypatch):
    store.turn("one")
    store.turn("two")
    turns = iter(["one", "two"])
    _checkpoint(monkeypatch, during=lambda: [store.turn(n) for n in [next(turns, None)] if n])
    assert (store.hits("one"), store.hits("two")) == (2, 2)
    for name in ("one", "two"):  # nothing new was written
        assert se.auto_increment_hits(store.archive(name)) == []
    assert (store.hits("one"), store.hits("two")) == (2, 2)
    assert store.turn("one") == ["feedback_one_rule.md"]


WORKER = """
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import session_end as se
root, name, turns = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
se.MEMORY_DIR, se.STATE_PATH = root / "memory", root / ".memory-index-state.json"
se.HIT_OFFSETS_PATH = root / ".hit-scan-offsets.json"
archive = root / "transcripts" / f"{name}.jsonl"
(root / f"{name}.ready").touch()
while not (root / "go").exists():
    time.sleep(0.001)
for _ in range(turns):
    with archive.open("a", encoding="utf-8", newline="\\n") as f:
        f.write(json.dumps({"text": f"feedback_{name}_rule"}) + "\\n")
    se.auto_increment_hits(archive)
    se.auto_increment_hits(archive)  # nothing new: must count nothing
"""


def test_two_sessions_at_once_keep_each_others_offsets(store, tmp_path):
    turns = 60
    procs = [subprocess.Popen([sys.executable, "-c", WORKER, str(HOOKS), str(tmp_path), n, str(turns)],
                              stderr=subprocess.PIPE) for n in ("one", "two")]
    while not all((tmp_path / f"{n}.ready").exists() for n in ("one", "two")):
        assert all(p.poll() is None for p in procs)
    (tmp_path / "go").touch()
    errors = [p.communicate(timeout=120)[1].decode("utf-8", "replace") for p in procs]
    assert (store.hits("one"), store.hits("two")) == (turns, turns), errors
    assert store.saved() == {f"{n}.jsonl": store.archive(n).stat().st_size for n in ("one", "two")}


def test_the_old_offsets_are_taken_over_once(store):
    store.write("one", 3)
    store.write("two", 3)
    sizes = {f"{n}.jsonl": store.archive(n).stat().st_size for n in ("one", "two")}
    store.state.write_text(json.dumps({"hit_scan_offsets": sizes, "a.md": "hash"}), encoding="utf-8")
    assert se.auto_increment_hits(store.archive("one")) == []
    assert store.saved() == sizes
    store.state.write_text(json.dumps({"hit_scan_offsets": {"one.jsonl": 0, "two.jsonl": 0}}), encoding="utf-8")
    assert se.auto_increment_hits(store.archive("two")) == []
    assert store.turn("two") == ["feedback_two_rule.md"]


def test_a_checkpoint_before_the_first_turn_keeps_the_old_offsets(store, monkeypatch):
    store.write("one", 3)
    old = {"one.jsonl": store.archive("one").stat().st_size}
    store.state.write_text(json.dumps({"hit_scan_offsets": old}), encoding="utf-8")
    _checkpoint(monkeypatch)
    assert store.turn("one") == ["feedback_one_rule.md"]
    _checkpoint(monkeypatch)
    assert "hit_scan_offsets" not in json.loads(store.state.read_text(encoding="utf-8"))


@pytest.mark.parametrize("state", ["{}", "null", "[]", "{", '{"hit_scan_offsets": null}', '{"hit_scan_offsets": []}'])
def test_an_upgrade_whose_old_offsets_are_lost_recounts_nothing(store, capsys, state):
    store.write("one", 3)
    store.write("two", 3)
    store.state.write_text(state, encoding="utf-8")
    assert se.auto_increment_hits(store.archive("one")) == []
    assert "already counted" in capsys.readouterr().err
    assert store.turn("one") == ["feedback_one_rule.md"]
    assert store.turn("two") == ["feedback_two_rule.md"]
    assert (store.hits("one"), store.hits("two")) == (1, 1)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("content", DAMAGED)
def test_a_damaged_file_says_so_and_recounts_nothing(store, capsys, content):
    store.write("one", 3)
    store.write("two", 3)
    store.offsets.write_text(content, encoding="latin-1")
    assert se.auto_increment_hits(store.archive("one")) == []
    assert "is damaged" in capsys.readouterr().err
    assert store.turn("one") == ["feedback_one_rule.md"]
    assert store.turn("two") == ["feedback_two_rule.md"]
    assert (store.hits("one"), store.hits("two")) == (1, 1)


def test_a_damaged_entry_leaves_the_other_sessions_offset(store):
    store.turn("two")
    store.write("two")  # not scanned yet
    store.offsets.write_text(json.dumps(store.saved() | {"one.jsonl": "x"}), encoding="utf-8")
    store.write("one")
    assert se.auto_increment_hits(store.archive("one")) == []
    assert se.auto_increment_hits(store.archive("two")) == ["feedback_two_rule.md"]


def test_a_new_install_counts_its_first_turn(store, capsys):
    assert store.turn("one") == ["feedback_one_rule.md"]
    assert capsys.readouterr().err == ""


def test_an_offset_goes_back_only_when_the_transcript_got_shorter(store):
    store.write("one", 5)
    se.auto_increment_hits(store.archive("one"))
    store.archive("one").write_text("", encoding="utf-8")
    assert store.turn("one") == ["feedback_one_rule.md"]
    assert store.saved() == {"one.jsonl": store.archive("one").stat().st_size}


def test_a_copy_in_progress_is_not_a_shorter_transcript(store):
    import threading
    store.write("one", 5)
    se.auto_increment_hits(store.archive("one"))
    full = store.archive("one").read_bytes()
    credited = []
    with open(store.transcripts / "one.jsonl.lock", "a", encoding="utf-8") as lk:  # as transcript_mirror does
        oscompat.lock(lk.fileno())
        store.archive("one").write_bytes(full[:len(full) // 5])
        scan = threading.Thread(target=lambda: credited.extend(se.auto_increment_hits(store.archive("one"))))
        scan.start()
        scan.join(0.5)
        store.archive("one").write_bytes(full)
    scan.join(30)
    assert credited == [] and store.hits("one") == 1


def test_offsets_that_cannot_be_saved_count_nothing_and_lose_nothing(store, monkeypatch, capsys):
    store.turn("one")
    replace = Path.replace

    def denied(self, target):
        raise PermissionError(13, "denied", str(target))
    monkeypatch.setattr(Path, "replace", denied)
    assert store.turn("one") == []
    assert "not counted this turn" in capsys.readouterr().err
    monkeypatch.setattr(Path, "replace", replace)
    assert se.auto_increment_hits(store.archive("one")) == ["feedback_one_rule.md"]
    assert store.hits("one") == 2


@pytest.fixture
def audit():
    sys.path.insert(0, str(HOOKS.parent / "runbooks"))
    import hit_counter_audit
    return hit_counter_audit


def test_the_audits_self_test_passes_and_leaves_the_real_file_alone(audit):
    before = se.HIT_OFFSETS_PATH.exists()
    assert audit._self_test() == 0
    assert se.HIT_OFFSETS_PATH.exists() == before


def test_seeding_keeps_the_other_offsets(store, tmp_path, monkeypatch, audit):
    one, two = "11111111-aaaa-4aaa-8aaa-111111111111", "22222222-bbbb-4bbb-8bbb-222222222222"
    store.write(one)
    store.write(two)
    store.offsets.write_text(json.dumps({"other.jsonl": 5}), encoding="utf-8")
    monkeypatch.setattr(audit, "ORCHESTRATOR_DIR", tmp_path)
    assert audit._seed_watermarks() == 0
    assert store.saved() == {"other.jsonl": 5} | {f"{s}.jsonl": store.archive(s).stat().st_size for s in (one, two)}
