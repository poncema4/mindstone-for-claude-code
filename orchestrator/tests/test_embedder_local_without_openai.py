"""A local embedding server is called with the standard library, without the openai package.

Every prompt runs a new hook process, so importing openai was paid for on every prompt. These run
the real Embedder against a small HTTP server on this machine. The parity tests give the same server
to the openai client and to ours and compare vectors, counters and messages."""
from __future__ import annotations

import base64
import http.client
import json
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[1] / "hooks"
sys.path.insert(0, str(HOOKS))

import embedder  # noqa: E402

DIMS = embedder.DEFAULT_DIMS
ZERO = [0.0] * DIMS


def vector(text: str) -> list[float]:
    """A vector that names its text, in values a 32-bit float holds exactly."""
    return [float(len(text)), float(sum(text.encode("utf-8")) % 65536)] + [0.5] * (DIMS - 2)


def rows(texts):
    return [{"object": "embedding", "index": i, "embedding": vector(t)} for i, t in enumerate(texts)]


def error(status, message):
    return status, {"error": {"message": message}}


class Server(ThreadingHTTPServer):
    """An OpenAI-style /embeddings endpoint. `reply(texts, n)` answers the nth request with a list
    of rows, (status, body), (status, body, headers), raw bytes, or None to drop the connection."""
    daemon_threads = True

    def __init__(self, reply=lambda texts, n: rows(texts), host="127.0.0.1"):
        self.reply, self.requests, self.connections = reply, [], 0
        self.closed = threading.Event()  # set once a connection was closed
        super().__init__((host, 0), Handler)
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def get_request(self):
        self.connections += 1
        return super().get_request()

    def shutdown_request(self, request):
        super().shutdown_request(request)
        self.closed.set()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}/v1"

    @property
    def inputs(self):
        return [r["body"]["input"] for r in self.requests]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
        answer = self.server.reply(texts, len(self.server.requests))
        if answer is None:
            self.close_connection = True
            return
        status, headers = 200, {}
        if isinstance(answer, tuple):
            status, answer, *more = answer
            headers = more[0] if more else {}
        elif isinstance(answer, list):
            answer = {"object": "list", "model": "m", "data": answer,
                      "usage": {"prompt_tokens": 0, "total_tokens": 0}}
        data = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
        try:
            self.send_response(status)
            for k, v in {"Content-Type": "application/json", "Content-Length": str(len(data)), **headers}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = "X-Close" in headers or self.close_connection
        except OSError:
            pass  # the client gave up first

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
        s.shutdown()
        s.server_close()


@pytest.fixture
def no_openai(monkeypatch):
    """`import openai` fails."""
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setattr(embedder, "_openai", None)


@pytest.fixture
def slept(monkeypatch):
    """The waits between attempts, recorded and skipped."""
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    return waits


# ---------------------------------------------------------------- which client

def test_a_local_embed_never_imports_openai(serve):
    code = ("import sys, embedder\n"
            "e = embedder.Embedder(base_url=sys.argv[1])\n"
            "assert e.embed('harbor')[0] == 6.0 and len(e.embed_batch(['a', 'bb'])) == 2\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('openai', 'httpx', 'httpx2', 'pydantic')))")
    r = subprocess.run([sys.executable, "-B", "-c", code, serve().url], cwd=HOOKS, capture_output=True,
                       encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"


@pytest.mark.parametrize("url", ["http://127.0.0.1:9/v1", "http://localhost:9/v1", "http://LOCALHOST/v1/",
                                 "http://[::1]:9/v1", "http://[::1]/v1", "https://localhost/v1"])
def test_these_urls_are_local(no_openai, url):
    embedder.Embedder(base_url=url)._client_or_init()


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "http://192.168.1.5:11434/v1",
                                 "http://127.0.0.1.example.com/v1", "http://localhost@example.com/v1",
                                 "http://example.com/127.0.0.1", "http://[broken/v1",
                                 # On this machine, but openai handles these and http.client doesn't.
                                 "http://user:pw@127.0.0.1:9/v1", "http://127.0.0.1:99999/v1",
                                 "http://127.0.0.1:port/v1", "http://127.0.0.1:9/my models/v1",
                                 "http://127.0.0.1:9/modèles/v1", "ftp://127.0.0.1:9/v1", "//127.0.0.1:9/v1"])
def test_any_other_url_still_uses_openai(monkeypatch, url):
    fake = types.SimpleNamespace(OpenAI=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "openai", fake)
    monkeypatch.setattr(embedder, "_openai", None)
    assert embedder.Embedder(base_url=url, api_key="k")._client_or_init() == {"api_key": "k", "base_url": url}


def test_ipv6_loopback(serve, no_openai):
    class Server6(Server):
        address_family = socket.AF_INET6
    try:
        s = Server6(host="::1")
    except OSError:
        pytest.skip("no IPv6 here")
    try:
        assert embedder.Embedder(base_url=f"http://[::1]:{s.server_port}/v1").embed("abc") == vector("abc")
        assert s.requests[0]["headers"]["Host"] == f"[::1]:{s.server_port}"
    finally:
        s.shutdown()
        s.server_close()


def test_proxy_settings_are_ignored(serve, no_openai, monkeypatch):
    server, proxy = serve(), serve()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.server_port}")
        monkeypatch.setenv(name.lower(), f"http://127.0.0.1:{proxy.server_port}")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    assert embedder.Embedder(base_url=server.url).embed("abc") == vector("abc")
    assert len(server.requests) == 1 and not proxy.requests


def test_an_impossible_port_is_a_counted_failure(slept, capsys):
    pytest.importorskip("openai")
    e = embedder.Embedder(base_url="http://127.0.0.1:99999/v1")
    assert e.embed("a") == ZERO and e.embed_batch(["a", "b"]) == [ZERO, ZERO]
    assert e.stats == {"truncated": 0, "failed": 3}
    assert "using zero vector" in capsys.readouterr().err


# ---------------------------------------------------------------- the API key is never printed

KEY = "sk-madeup-LOCALKEY-0001"


@pytest.mark.parametrize("key", [KEY + "\r", KEY + "\n", KEY + "\r\n", "\n" + KEY, "sk-madeup\n-LOCALKEY-0001",
                                 "sk-madeup\n -LOCALKEY-0001", KEY + "\0", KEY + "é", KEY + "\u2026"], ids=ascii)
def test_a_key_that_cannot_be_sent_is_a_failure_that_does_not_print_it(serve, no_openai, slept, capsys, key):
    s = serve()
    e = embedder.Embedder(base_url=s.url, api_key=key)
    assert e.embed("hello") == ZERO and e.embed_batch(["a", "b"]) == [ZERO, ZERO]
    assert e.stats == {"truncated": 0, "failed": 3} and not s.requests
    with pytest.raises(Exception) as caught:
        e._client_or_init().embeddings.create(model="m", input="hello")
    chain, error = "", caught.value
    while error:
        chain, error = chain + repr(error) + repr(vars(error)), error.__cause__ or error.__context__
    printed = capsys.readouterr().err + "".join(traceback.format_exception(caught.value)) + chain
    assert "using zero vector" in printed
    assert "madeup" not in printed and "LOCALKEY" not in printed and "\u2026" not in printed


def test_a_key_the_server_repeats_is_not_printed(serve, no_openai, capsys):
    s = serve(lambda texts, n: error(401, f"Invalid proxy key: {KEY}"))
    assert embedder.Embedder(base_url=s.url, api_key=KEY).embed_batch(["a"]) == [ZERO]
    err = capsys.readouterr().err
    assert "Error code: 401 - Invalid proxy key: [REDACTED]" in err and "LOCALKEY" not in err


# ---------------------------------------------------------------- the reply

def test_vectors_keep_the_input_order_across_batches_on_one_connection(serve, no_openai):
    s = serve()
    texts = [f"text {'x' * i} é" for i in range(2 * embedder.LOCAL_BATCH_SIZE + 1)]
    e = embedder.Embedder(base_url=s.url + "/", api_key="k")
    assert e.embed_batch(texts) == [vector(t) for t in texts]
    assert [len(i) for i in s.inputs] == [embedder.LOCAL_BATCH_SIZE] * 2 + [1]
    assert s.connections == 1
    assert e.stats == {"truncated": 0, "failed": 0}
    assert s.requests[0]["path"] == "/v1/embeddings"
    assert s.requests[0]["headers"]["Authorization"] == "Bearer k"
    assert s.requests[0]["body"]["model"] == embedder.DEFAULT_MODEL


def test_rows_in_another_order_are_matched_by_index(serve, no_openai):
    s = serve(lambda texts, n: rows(texts)[::-1])
    assert embedder.Embedder(base_url=s.url).embed_batch(["a", "bb"]) == [vector("a"), vector("bb")]
    assert len(s.requests) == 1


def _with(row, **changes):
    return {**row, **changes}


BAD_REPLIES = {
    "short": lambda r: r[:-1],
    "long": lambda r: r + [_with(r[0], index=len(r))],
    "duplicated index": lambda r: [r[0]] * max(2, len(r)),
    "extra row with a duplicated index": lambda r: r + [r[0]],
    "index out of range": lambda r: [_with(x, index=x["index"] + 1) for x in r],
    "no index": lambda r: [{"embedding": x["embedding"]} for x in r],
    "index is text": lambda r: [_with(x, index=str(x["index"])) for x in r],
    "no embedding": lambda r: [{"index": x["index"]} for x in r],
    "embedding is null": lambda r: [_with(x, embedding=None) for x in r],
    "embedding is empty": lambda r: [_with(x, embedding=[]) for x in r],
    "a number is null": lambda r: [_with(x, embedding=[None] * DIMS) for x in r],
    "a number is NaN": lambda r: [_with(x, embedding=[float("nan")] * DIMS) for x in r],
    "cut base64": lambda r: [_with(x, embedding=base64.b64encode(b"12345").decode()) for x in r],
    "no data": lambda r: (200, {"object": "list"}),
    "data is null": lambda r: (200, {"data": None}),
    "not an object": lambda r: (200, b"[]"),
    "not JSON": lambda r: b"<html>",
    # The parser's own message ends in "column 400 (char 399)": it must not read as an HTTP 400.
    "cut JSON": lambda r: b"[" + b" " * 398,
    "empty": lambda r: b"",
}


@pytest.mark.parametrize("bad", BAD_REPLIES.values(), ids=BAD_REPLIES)
def test_a_malformed_reply_is_a_failure(serve, no_openai, slept, capsys, monkeypatch, bad):
    """The batch is retried one by one; what is still malformed is a zero vector, never another text's."""
    monkeypatch.setattr(embedder, "LOCAL_BATCH_SIZE", 3)
    s = serve(lambda texts, n: bad(rows(texts)) if n == 1 or texts == ["bb"] else rows(texts))
    e = embedder.Embedder(base_url=s.url)
    assert e.embed_batch(["a", "bb", "ccc"]) == [vector("a"), ZERO, vector("ccc")]
    assert e.stats == {"truncated": 0, "failed": 1}
    assert s.inputs == [["a", "bb", "ccc"], "a", "bb", "ccc"]
    err = capsys.readouterr().err
    assert "batch embed failed (" in err and "embed failed (" in err and "using zero vector" in err


# ---------------------------------------------------------------- the same as the openai client

def _busy_twice(texts, n):
    return error(503, "server busy, please try again") if n <= 2 else rows(texts)


def _too_long(limit):
    def reply(texts, n):
        if any(len(t) > limit for t in texts):
            return error(400, "the input length exceeds the context length")
        return rows(texts)
    return reply


PARITY = {
    "plain": lambda texts, n: rows(texts),
    "base64": lambda texts, n: [_with(r, embedding=base64.b64encode(
        struct.pack(f"<{DIMS}f", *[0.1] * DIMS)).decode()) for r in rows(texts)],
    "too long halves": _too_long(700),
    "too long for ever": _too_long(0),
    "a plain 400": lambda texts, n: error(400, "bad"),
    "too long said with a 500": lambda texts, n: rows(texts) if len(texts[0]) < 700 else error(500, "input too long"),
    "busy, then fine": _busy_twice,
    "429, then fine": lambda texts, n: error(429, "slow down") if n == 1 else rows(texts),
    "busy for ever": lambda texts, n: error(503, "server busy"),
    "500": lambda texts, n: error(500, "model runner has crashed"),
    "404": lambda texts, n: error(404, 'model "m" not found, try pulling it first'),
    "error is a string": lambda texts, n: (500, {"error": "context length"}),
    "message at the top": lambda texts, n: (403, {"message": "refused"}),
    "error is not JSON": lambda texts, n: (403, b"context length"),
    "connection dropped": lambda texts, n: None,
    "dropped once": lambda texts, n: None if n == 1 else rows(texts),
}


@pytest.mark.parametrize("reply", PARITY.values(), ids=PARITY)
def test_the_same_result_counters_requests_and_messages_as_openai(serve, slept, capsys, monkeypatch, reply):
    openai = pytest.importorskip("openai")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    key = "sk-proj-" + "A" * 40
    seen = []
    for client in (openai.OpenAI, None):
        s = serve(reply)
        e = embedder.Embedder(base_url=s.url)
        if client:
            e._client = client(api_key=e.api_key, base_url=e.base_url)
        got = [e.embed("short"), e.embed("y" * 3000), e.embed(""), e.embed_batch(["a", "", key, "z" * 2600])]
        # The class of an error differs ("InternalServerError: ..."); its text does not.
        said = re.sub(r"\(\w+: ", "(", capsys.readouterr().err)
        seen.append((got, dict(e.stats), [r["body"] for r in s.requests], said))
        assert key not in json.dumps(s.inputs)
    assert seen[0] == seen[1]


# ---------------------------------------------------------------- retries and timeouts

def test_a_busy_server_is_asked_three_times(serve, no_openai, slept):
    s = serve(_busy_twice)
    e = embedder.Embedder(base_url=s.url)
    assert e.embed_batch(["a", "bb"]) == [vector("a"), vector("bb")]
    assert len(s.requests) == 3 and slept == [0.5, 1.0]
    assert e.stats["failed"] == 0


@pytest.mark.parametrize("header, wait", [("7", 7.0), ("0", 0.5), ("600", 0.5), ("soon", 0.5), ("nan", 0.5)])
def test_retry_after_is_honored_up_to_two_minutes(serve, no_openai, slept, header, wait):
    s = serve(lambda texts, n: (*error(503, "busy"), {"Retry-After": header}) if n == 1 else rows(texts))
    assert embedder.Embedder(base_url=s.url).embed("a") == vector("a")
    assert slept == [wait]


def test_connection_refused(no_openai, slept, capsys):
    s = Server()  # a port that was free a moment ago
    s.shutdown()
    s.server_close()
    e = embedder.Embedder(base_url=s.url)
    assert e.embed("a") == ZERO
    assert e.stats == {"truncated": 0, "failed": 1} and slept == [0.5, 1.0]
    assert "Connection error." in capsys.readouterr().err


@pytest.fixture
def connects(monkeypatch):
    """Every connection the client opens, or tries to."""
    made, real = [], http.client.HTTPConnection.connect
    monkeypatch.setattr(http.client.HTTPConnection, "connect", lambda self: (made.append(1), real(self))[1])
    return made


def _closes_after_first(then):
    """The first reply is fine, and the server then closes the connection without saying so."""
    def reply(texts, n):
        return (200, {"data": rows(texts)}, {"X-Close": "1"}) if n == 1 else then(texts, n)
    return reply


def test_a_connection_closed_while_idle_costs_no_attempt(serve, no_openai, slept):
    s = serve(_closes_after_first(lambda texts, n: rows(texts)))
    e = embedder.Embedder(base_url=s.url)
    assert e.embed("a") == vector("a") and s.closed.wait(5)
    assert e.embed("bb") == vector("bb")
    assert slept == [] and s.connections == 2 and e.stats["failed"] == 0


def test_a_stale_connection_and_then_a_busy_server(serve, no_openai, slept):
    s = serve(_closes_after_first(lambda texts, n: error(503, "busy") if n <= 3 else rows(texts)))
    e = embedder.Embedder(base_url=s.url)
    assert e.embed("a") == vector("a") and s.closed.wait(5)
    assert e.embed("bb") == vector("bb")
    assert slept == [0.5, 1.0] and len(s.requests) == 4


def test_a_server_that_went_down_after_a_call_is_tried_three_times(serve, no_openai, slept, connects):
    s = serve(_closes_after_first(lambda texts, n: rows(texts)))
    e = embedder.Embedder(base_url=s.url)
    assert e.embed("a") == vector("a") and s.closed.wait(5)
    s.shutdown()
    s.server_close()
    connects.clear()
    assert e.embed("bb") == ZERO
    assert len(connects) == 3 and slept == [0.5, 1.0] and e.stats["failed"] == 1


def test_a_reused_connection_that_drops_after_the_reply_began_uses_an_attempt(serve, no_openai, slept):
    cut = {"Content-Length": "999999"}
    s = serve(lambda texts, n: (200, b"{", {**cut, "X-Close": "1"}) if n == 2 else rows(texts))
    e = embedder.Embedder(base_url=s.url)
    assert e.embed("a") == vector("a") and e.embed("bb") == vector("bb")
    assert slept == [0.5]


def test_a_timeout_on_a_reused_connection_is_not_repeated(serve, no_openai, slept, monkeypatch):
    monkeypatch.setattr(embedder, "LOCAL_READ_TIMEOUT", 0.3)
    release = threading.Event()
    s = serve(lambda texts, n: rows(texts) if n == 1 else release.wait(5) and None)
    e = embedder.Embedder(base_url=s.url)
    assert e.embed("a") == vector("a") and e.embed("bb") == ZERO
    release.set()
    assert len(s.requests) == 1 + 3


def test_a_server_that_does_not_answer_times_out(serve, no_openai, slept, capsys, monkeypatch):
    monkeypatch.setattr(embedder, "LOCAL_READ_TIMEOUT", 0.2, raising=False)
    release = threading.Event()
    s = serve(lambda texts, n: release.wait(5) and None)
    e = embedder.Embedder(base_url=s.url)
    assert e.embed("a") == ZERO
    release.set()
    assert len(s.requests) == 3 and e.stats["failed"] == 1
    assert "Request timed out." in capsys.readouterr().err


def test_a_slow_answer_is_waited_for(serve, no_openai, monkeypatch):
    """The short timeout is for connecting only: a big batch on a busy laptop takes longer."""
    monkeypatch.setattr(embedder, "LOCAL_CONNECT_TIMEOUT", 0.5, raising=False)
    s = serve(lambda texts, n: threading.Event().wait(1.2) or rows(texts))
    assert embedder.Embedder(base_url=s.url).embed("a") == vector("a")
    assert len(s.requests) == 1


def test_the_default_timeouts_are_the_openai_clients():
    openai = pytest.importorskip("openai")
    assert (embedder.LOCAL_CONNECT_TIMEOUT, embedder.LOCAL_READ_TIMEOUT) == (
        openai.DEFAULT_TIMEOUT.connect, openai.DEFAULT_TIMEOUT.read)
    assert len(embedder.LOCAL_RETRY_WAITS) == openai.DEFAULT_MAX_RETRIES
