"""A prompt gets its answer quickly while an index run keeps the embedding server busy (#200).

Indexing sends a server on this machine small requests with a rest in between, and the prompt hook
stops waiting for its own embed after a fixed time. The hook runs here as Claude Code runs it, in its
own process, against a server that answers one request at a time."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("sqlite_vec")

ORCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ORCH / "hooks"))

import embedder  # noqa: E402

VECTOR = [0.5] * embedder.DEFAULT_DIMS
ZERO = [0.0] * embedder.DEFAULT_DIMS
PROMPT = "what did we decide about the harbor lights"
LIMIT = 1.5  # seconds, instead of the hook's own, to keep these tests short


class Server(ThreadingHTTPServer):
    """Answers in order of arrival, one at a time. `slow(texts)` is how long one answer takes."""
    daemon_threads = True

    def __init__(self, slow=lambda texts: 0.0, raw=None):
        self.slow, self.raw = slow, raw
        self.turn, self.waiting, self.served = threading.Condition(), [], []
        self.arrived = {}  # a prompt's text: how many requests had been answered when it came in
        self.got_one = threading.Event()
        self.stopping = threading.Event()
        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}/v1"

    def stop(self):
        self.stopping.set()
        self.shutdown()
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        s, asked = self.server, json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
        texts = asked if isinstance(asked, list) else [asked]
        with s.turn:
            me = object()
            s.waiting.append(me)
            s.arrived[texts[0]] = len(s.served)
            s.got_one.set()
            s.turn.wait_for(lambda: s.waiting[0] is me)
        s.stopping.wait(s.slow(texts))
        with s.turn:
            s.waiting.pop(0)
            s.served.append(texts)
            s.turn.notify_all()
        try:
            if s.raw:
                s.raw(self)
                return
            data = json.dumps({"data": [{"index": i, "embedding": VECTOR} for i in range(len(texts))]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            self.close_connection = True  # the client gave up first

    def log_message(self, *args):
        pass


@pytest.fixture
def serve():
    servers = []

    def start(*args, **kwargs):
        servers.append(Server(*args, **kwargs))
        return servers[-1]

    yield start
    for s in servers:
        s.stop()
    for t in threading.enumerate():  # a request left behind must not reach into a later test
        if t.name == "embed_within":
            t.join(30)
            assert not t.is_alive()


# ---------------------------------------------------------------- indexing gives way

class Client:
    """Stands in for a server: each request takes `takes` seconds on the clock below."""

    def __init__(self, clock, takes):
        self.embeddings, self.clock, self.takes, self.sizes = self, clock, takes, []

    def create(self, model, input):
        self.sizes.append(len(input))
        self.clock.now += self.takes
        return types.SimpleNamespace(data=[types.SimpleNamespace(embedding=VECTOR) for _ in input])


@pytest.fixture
def indexing(monkeypatch):
    clock = types.SimpleNamespace(now=1000.0, slept=[])

    def sleep(seconds):
        clock.slept.append(round(seconds, 6))
        clock.now += seconds

    monkeypatch.setattr(embedder, "time", types.SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))

    def make(url, takes=3.0):
        e = embedder.Embedder(base_url=url)
        e._client = Client(clock, takes)
        return e, e._client, clock

    return make


LOCAL, REMOTE = "http://127.0.0.1:9/v1", "https://embed.example.com/v1"


def test_a_local_server_gets_small_requests_and_every_text_its_vector(indexing):
    e, client, _ = indexing(LOCAL)
    assert e.embed_batch([f"text {i}" for i in range(65)]) == [VECTOR] * 65
    assert client.sizes == [2] * 32 + [1]


def test_a_server_on_another_machine_keeps_its_batches_and_gets_no_rest(indexing):
    e, client, clock = indexing(REMOTE)
    assert e.embed_batch([f"text {i}" for i in range(70)]) == [VECTOR] * 70
    e.embed_batch(["one more"])
    assert client.sizes == [64, 6, 1] and clock.slept == []


def test_indexing_rests_between_requests_for_a_tenth_of_the_last_one(indexing):
    e, _, clock = indexing(LOCAL, takes=3.0)
    e.embed_batch(["a"] * 6)
    assert clock.slept == [0.3, 0.3]  # and none after the last one


def test_indexing_rests_between_two_files_too(indexing):
    e, _, clock = indexing(LOCAL, takes=3.0)
    e.embed_batch(["file one"])
    e.embed_batch(["file two"])
    assert clock.slept == [0.3]
    clock.now += 5  # something else took longer than the rest
    e.embed_batch(["file three"])
    assert clock.slept == [0.3]


def test_a_very_slow_request_is_followed_by_a_rest_of_a_second_at_most(indexing):
    e, _, clock = indexing(LOCAL, takes=500.0)
    e.embed_batch(["a"] * 4)
    assert clock.slept == [1.0]


# ---------------------------------------------------------------- the prompt's own embed

def timed(call):
    started = time.monotonic()
    result = call()
    return result, time.monotonic() - started


def test_embed_within_returns_the_vector_when_there_is_time(serve):
    e = embedder.Embedder(base_url=serve().url)
    assert e.embed_within("a text", 20) == VECTOR
    assert e.stats["failed"] == 0


def drip(handler):
    """A reply that never ends, with a byte often enough that no single read times out."""
    handler.send_response(200)
    handler.send_header("Content-Length", "1000000")
    handler.end_headers()
    while not handler.server.stopping.wait(0.05):
        handler.wfile.write(b" ")
    handler.close_connection = True


def busy(handler):
    handler.send_response(503)
    handler.send_header("Retry-After", "60")
    handler.send_header("Content-Length", "0")
    handler.end_headers()


@pytest.mark.parametrize("how", [{"slow": lambda texts: 60}, {"raw": drip}, {"raw": busy}],
                         ids=["slow", "one byte at a time", "busy, with a retry in a minute"])
def test_embed_within_stops_at_its_limit(serve, capsys, monkeypatch, how):
    s = serve(**how)
    # A wait before a retry ends early once the test is over.
    monkeypatch.setattr(embedder, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=s.stopping.wait))
    e = embedder.Embedder(base_url=s.url)
    vector, took = timed(lambda: e.embed_within("a text", 0.5))
    assert vector == ZERO and embedder.is_failed_vector(vector)
    assert 0.4 < took < 5
    assert e.stats["failed"] == 1 and "no answer within 0.5 s" in capsys.readouterr().err


def test_embed_within_raises_what_embed_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setattr(embedder, "_openai", None)
    with pytest.raises(ImportError):
        embedder.Embedder(base_url=REMOTE).embed_within("a text", 20)


# ---------------------------------------------------------------- the hook, in its own process

def turn(i: int) -> str:
    """One transcript line that fills a chunk of its own."""
    return json.dumps({"type": "user", "message": {"role": "user", "content": f"turn {i} " + "x" * 1500}}) + "\n"


class Engine:
    """A copied engine with one indexed memory."""

    def __init__(self, root: Path):
        self.root, self.orch = root, root / "orchestrator"
        for d in ("hooks", "lib", "integrations", "runbooks"):
            shutil.copytree(ORCH / d, self.orch / d, ignore=shutil.ignore_patterns("__pycache__"))
        (self.orch / "transcripts").mkdir()
        self.memory = self.orch / "memory" / "feedback_harbor.md"
        self.memory.parent.mkdir()
        self.memory.write_text("---\nname: harbor\n---\n\nThe harbor lights stay on.\n", encoding="utf-8")
        self.transcript = self.orch / "transcripts" / "s1.jsonl"

    def start(self, code: str, url: str) -> subprocess.Popen:
        head = f"import sys; sys.path.insert(0, {str(self.orch / 'hooks')!r})\n"
        env = {**os.environ, "EMBEDDER_BASE_URL": url, "NO_PROXY": "127.0.0.1", "PYTHONUTF8": "1"}
        return subprocess.Popen([sys.executable, "-B", "-c", head + code], env=env, cwd=self.root, encoding="utf-8",
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def index(self, what: str, url: str) -> subprocess.Popen:
        return self.start("from pathlib import Path\nfrom embedder import Embedder\nfrom indexer import Indexer\n"
                          "from vectorstore import VectorStore\n"
                          f"s = VectorStore({str(self.orch / 'vectors.db')!r}); s.init_schema()\n"
                          f"print(Indexer(s, Embedder()).{what}, end='')", url)

    def index_memory(self, url: str) -> None:
        out, err = self.index(f"index_memory_file(Path({str(self.memory)!r}))", url).communicate(timeout=60)
        assert out == "1", err

    def hook(self, url: str, before: str = ""):
        """(stdout, stderr, seconds) of one prompt."""
        p = self.start(f"import user_prompt_submit as u\nu.QUERY_EMBED_SECONDS = {LIMIT}\n{before}\nu.main()", url)
        (out, err), took = timed(lambda: p.communicate(
            json.dumps({"prompt": PROMPT, "session_id": "s1", "cwd": str(self.root)}), timeout=90))
        assert p.returncode == 0, err
        return out, err, took


@pytest.fixture
def engine(tmp_path):
    return Engine(tmp_path)


def test_a_prompt_is_embedded_once_and_gets_its_memory(engine, serve):
    s = serve()
    engine.index_memory(s.url)
    s.served.clear()
    out, err, _ = engine.hook(s.url)
    assert "The harbor lights stay on." in json.loads(out)["hookSpecificOutput"]["additionalContext"], err
    assert s.served == [[PROMPT]]


@pytest.mark.parametrize("before", ["", "sys.stderr.close()"], ids=["", "stderr closed"])
def test_a_prompt_goes_on_without_memories_when_the_server_does_not_answer(engine, serve, before):
    engine.index_memory(serve().url)
    out, err, took = engine.hook(serve(slow=lambda texts: 60).url, before)
    assert out == "" and took < LIMIT + 15
    assert "Traceback" not in err and (before or "no answer within" in err), err


@pytest.mark.parametrize("raw", [None, lambda h: h.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\n???")],
                         ids=["down", "garbage"])
def test_a_prompt_gets_no_memory_from_a_server_that_is_down_or_answers_garbage(engine, serve, raw):
    engine.index_memory(serve().url)
    out, err, took = engine.hook(serve(raw=raw).url if raw else LOCAL)
    assert out == "" and took < LIMIT + 15 and "Traceback" not in err, err


def test_a_prompt_during_an_index_run_waits_for_one_small_request(engine, serve):
    s = serve(slow=lambda texts: 0.1 * len(texts))
    engine.index_memory(s.url)
    chunks = 100
    engine.transcript.write_text("".join(map(turn, range(chunks))), encoding="utf-8", newline="\n")
    s.got_one.clear()
    run = engine.index(f"index_transcript(Path({str(engine.transcript)!r}))", s.url)
    assert s.got_one.wait(60)
    out, err, _ = engine.hook(s.url)
    assert run.poll() is None, "the index run must still be going, or this shows nothing"
    assert "The harbor lights stay on." in out, err
    before = s.served[s.arrived[PROMPT]:s.served.index([PROMPT])]
    assert sum(map(len, before)) <= 2
    indexed, err = run.communicate(timeout=60)
    assert indexed == str(chunks) and "failed" not in err, "indexing lost nothing: " + err
