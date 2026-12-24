"""VectorStore.search with source_types: the types constrain the KNN itself.

Memory is a tiny share of a store that is mostly transcript chunks. Filtering after the KNN
rescanned the index with a growing k, and missed memories further away than sqlite-vec's
largest k (4096). Rows are checked against a brute-force ranking of the stored vectors.
Needs sqlite_vec; skipped where it isn't installed.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hooks"))
pytest.importorskip("sqlite_vec")

from vectorstore import EMBEDDING_DIMS, MAX_KNN_K, Chunk, VectorStore  # noqa: E402

TRANSCRIPTS = MAX_KNN_K + 104
MEMORIES = 40


def vec(angle: float) -> list[float]:
    return [math.cos(angle), math.sin(angle)] + [0.0] * (EMBEDDING_DIMS - 2)


QUERY = vec(0.0)  # a chunk's angle is its rank: the smaller, the nearer


@pytest.fixture(scope="module")
def rows():
    """(source_type, name, angle), shuffled. Every transcript is nearer than every memory."""
    out = [("transcript", f"t{i}", 0.1 + i * 2e-4) for i in range(TRANSCRIPTS)]
    out += [("memory", f"m{i}", 1.2 + i * 1e-3) for i in range(MEMORIES)]
    out += [("identity", f"i{i}", 1.4 + i * 1e-3) for i in range(3)]
    random.Random(7).shuffle(out)
    return out


@pytest.fixture(scope="module")
def store(rows, tmp_path_factory):
    s = VectorStore(tmp_path_factory.mktemp("store") / "v.db")
    s.init_schema()
    s.upsert([Chunk(t, name, 1, 1, f"text {name}") for t, name, _ in rows], [vec(a) for *_, a in rows])
    yield s
    s.close()


def nearest(rows, types, k):
    """The brute-force answer."""
    return [name for t, name, a in sorted(rows, key=lambda r: math.dist(vec(r[2])[:2], QUERY[:2]))
            if not types or t in types][:k]


def names(results):
    return [r["source_path"] for r in results]


def knn_statements(store, **kw):
    """(results, how many KNN statements the search ran)."""
    seen: list[str] = []
    conn = store._conn_or_init()
    conn.set_trace_callback(seen.append)
    try:
        out = store.search(QUERY, **kw)
    finally:
        conn.set_trace_callback(None)
    return out, sum("embedding MATCH" in s for s in seen)


@pytest.mark.parametrize("types", [["memory"], ["identity", "memory"], ["transcript"], None])
def test_rows_and_order_match_brute_force(store, rows, types):
    out = store.search(QUERY, k=12, source_types=types)
    assert names(out) == nearest(rows, types, 12)
    assert len(out) == 12
    assert store.last_search_stats["exhausted"] is False
    assert store.last_search_stats["knn_capped"] is False


def test_a_rare_type_takes_one_knn(store):
    out, knns = knn_statements(store, k=4, source_types=["memory"])
    assert len(out) == 4
    assert knns == 1
    assert store.last_search_stats["escalations"] == 0


def test_fewer_rows_of_the_type_than_requested(store, rows):
    out, knns = knn_statements(store, k=10, source_types=["identity"])
    assert names(out) == nearest(rows, ["identity"], 10) == ["i0", "i1", "i2"]
    assert knns == 1
    stats = store.last_search_stats
    assert (stats["returned"], stats["exhausted"], stats["knn_capped"]) == (3, True, False)


def test_a_type_with_no_rows(store):
    out, knns = knn_statements(store, k=5, source_types=["nothing"])
    assert out == []
    assert knns == 1
    stats = store.last_search_stats
    assert (stats["returned"], stats["exhausted"], stats["knn_capped"]) == (0, True, False)


def test_k_above_the_knn_limit(store, rows):
    k = MAX_KNN_K + 50
    out = store.search(QUERY, k=k, source_types=["transcript"])
    assert names(out) == nearest(rows, ["transcript"], MAX_KNN_K)
    assert store.last_search_stats["knn_capped"] is True  # more exist than one KNN may return
    assert names(store.search(QUERY, k=k, source_types=["memory"])) == nearest(rows, ["memory"], k)
    assert store.last_search_stats["knn_capped"] is False
    assert len(store.search(QUERY, k=k)) == MAX_KNN_K


def test_mmr_with_a_type(store, rows):
    out, knns = knn_statements(store, k=5, source_types=["memory"], mmr=True)
    assert knns == 1
    assert store.last_search_stats["returned"] == 15  # three candidates per result asked for
    assert len(set(names(out))) == 5
    assert set(names(out)) <= set(nearest(rows, ["memory"], 15))
    assert names(out)[0] == "m0"
    by_similarity = store.search(QUERY, k=5, source_types=["memory"], mmr=True, mmr_lambda=1.0)
    assert names(by_similarity) == nearest(rows, ["memory"], 5)


def test_sqlite_that_filters_after_the_knn_still_gets_every_row(tmp_path):
    """SQLite before 3.38 can't pass the rowid list to sqlite-vec. A unary plus stops it here too."""
    class FiltersAfterwards:
        def __init__(self, conn):
            self.conn = conn

        def execute(self, sql, params=()):
            return self.conn.execute(sql.replace("AND vc.rowid IN", "AND +vc.rowid IN"), params)

    s = VectorStore(tmp_path / "v.db")
    s.init_schema()
    angles = [("transcript", 0.1 + i * 1e-3) for i in range(300)] + [("memory", 1.0 + i * 1e-3) for i in range(6)]
    s.upsert([Chunk(t, f"{t}{i}", 1, 1, f"text {i}") for i, (t, _) in enumerate(angles)], [vec(a) for _, a in angles])
    real = s._conn
    s._conn = FiltersAfterwards(real)
    try:
        assert names(s.search(QUERY, k=4, source_types=["memory"])) == [f"memory{300 + i}" for i in range(4)]
        assert s.last_search_stats["escalations"] > 0
        assert len(s.search(QUERY, k=10, source_types=["memory"])) == 6
    finally:
        real.close()
