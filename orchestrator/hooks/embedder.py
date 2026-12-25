"""Local embedding client (Ollama nomic-embed-text) with secret scrubbing.

Uses Ollama's OpenAI-compatible /v1/embeddings endpoint. No API key required
for the default local-Ollama setup. A server on this machine is called with the
standard library: every prompt runs a new hook process, and importing the openai
package there takes seconds. Any other base URL uses the openai package. Scrubs obvious
secret-shaped tokens from text before sending, so accidental key leaks in
transcripts don't end up embedded in the vector store.

Usage:
    from embedder import Embedder
    e = Embedder()
    vec = e.embed("some text")         # single string → list[float]
    vecs = e.embed_batch(["a", "b"])   # batch → list[list[float]]

Switched from OpenAI text-embedding-3-small (1536-dim) to nomic-embed-text
(768-dim) on 2026-05-15 — OpenAI account quota exhausted, family already on
local Ollama for inference.

CONTEXT CEILING (verified empirically 2026-05-29): nomic-embed-text as served
by Ollama enforces the model's TRAINED context of **2048 tokens**, NOT the 8192
implied by the Modelfile's `PARAMETER num_ctx 8192`. Past 2048 tokens Ollama
silently truncates prose and returns HTTP 400 "input length exceeds the context
length" for token-dense input (JSON / logs / hex tokenize at ~1.3–1.5
chars/token). That 400, on a single chunk inside an embed_batch() request, used
to fail the WHOLE batch and abort a transcript's indexing — silently dropping a
month of session texture. The chunker now sizes chunks to SAFE_INPUT_CHARS, and
embed_batch() degrades to per-item embedding so one bad chunk can't poison the
rest. See orchestrator/memory/project_scri_vectorization_failure_2026-05-21.md.
"""

from __future__ import annotations

import base64
import http.client
import json
import math
import os
import re
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

# Lazy import: openai is only needed for a server on another machine.
_openai = None

def _get_openai():
    global _openai
    if _openai is None:
        import openai as _o
        _openai = _o
    return _openai

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "nomic-embed-text"
DEFAULT_DIMS = 768
DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
BATCH_SIZE = 64      # texts per request to a server on another machine

# A server on this machine handles one request at a time, and the prompt hook needs it too. So
# indexing sends it small requests and rests in between, for a share of the time the last one took.
LOCAL_BATCH_SIZE = 2
LOCAL_REST_SHARE = 0.1
LOCAL_REST_MAX = 1.0  # seconds

# For a server on this machine: the openai client's own defaults, so a busy or slow
# Ollama gets as long as it always did. Seconds; one wait before each retry.
LOCAL_CONNECT_TIMEOUT = 5.0
LOCAL_READ_TIMEOUT = 600.0
LOCAL_RETRY_WAITS = (0.5, 1.0)
RETRY_AFTER_MAX = 120.0

# Hard input ceiling of the active embedding model, in tokens. nomic-embed-text
# via Ollama enforces its trained 2048-token context (see module docstring).
MAX_INPUT_TOKENS = 2048
# Char cap the chunker (indexer.py) targets and embed() enforces as a
# last-resort safety net. Sized to stay under MAX_INPUT_TOKENS even at
# worst-case tokenization density (~1.3 chars/token for hex/base64/JSON):
# 2400 / 1.3 ≈ 1846 tokens < 2048. The OpenAI build of this file sets these
# to 8191 / ~24000 instead; indexer.py reads SAFE_INPUT_CHARS from here so the
# chunker stays correct (and byte-identical) across both embedder builds.
SAFE_INPUT_CHARS = 2400

API_KEY_FILE = Path.home() / ".config" / "openai-api-key"  # only consulted if base_url overridden to cloud

# ---------------------------------------------------------------------------
# Secret scrubbing
# ---------------------------------------------------------------------------

# Patterns and scrub() live in scrubber.py so every store writer shares them;
# re-exported here for existing importers (`from embedder import scrub`).
from oscompat import print_stderr  # noqa: E402
from scrubber import SECRET_PATTERNS, scrub  # noqa: E402,F401
from textclean import no_lone_surrogates  # noqa: E402

# ---------------------------------------------------------------------------
# Client for a server on this machine
# ---------------------------------------------------------------------------

def _is_local(base_url: str) -> bool:
    """A plain URL of a server on this machine. One with a login, a bad port, or a character that
    needs escaping is left to openai, which handles those."""
    try:
        url = urlsplit(base_url)
        url.port  # raises when it isn't a port number
    except ValueError:
        return False
    return (url.hostname in ("127.0.0.1", "localhost", "::1") and url.scheme in ("http", "https")
            and "@" not in url.netloc and _header_safe(base_url) and " " not in base_url)


def _header_safe(text: str) -> bool:
    return text.isascii() and text.isprintable()


class _LocalClient:
    """The one openai call we use, `client.embeddings.create(model=, input=)`, without openai.

    Error texts are the openai client's ("Error code: 400 - ..."), because _embed_one_safe decides
    by them. http.client never looks up a proxy. The connection is kept open between calls.
    """

    def __init__(self, api_key: str, base_url: str):
        url = urlsplit(base_url)
        https = url.scheme == "https"
        self.embeddings = self
        self._api_key = api_key
        self._path = url.path.rstrip("/") + "/embeddings"
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self._conn = (http.client.HTTPSConnection if https else http.client.HTTPConnection)(
            url.hostname, url.port or (443 if https else 80), timeout=LOCAL_CONNECT_TIMEOUT)

    def create(self, model: str, input: str | list[str]):
        if not _header_safe(self._api_key):
            # Checked here because http.client's own error prints the header, key included.
            raise ValueError("the API key holds a line break or another character a header can't carry")
        body = json.dumps({"model": model, "input": input, "encoding_format": "base64"},
                          ensure_ascii=False).encode("utf-8")
        for wait in (*LOCAL_RETRY_WAITS, None):
            try:
                status, retry_after, raw = self._post(body)
            except TimeoutError:
                error = TimeoutError("Request timed out.")
            except (OSError, http.client.HTTPException):
                error = ConnectionError("Connection error.")
            else:
                if 200 <= status < 300:
                    return self._parse(raw, 1 if isinstance(input, str) else len(input))
                error = RuntimeError(self._error_text(status, raw))
                if status < 500 and status not in (408, 409, 429):
                    raise error
                if wait is not None and 0 < retry_after <= RETRY_AFTER_MAX:
                    wait = retry_after
            if wait is None:
                raise error
            time.sleep(wait)

    def _post(self, body: bytes) -> tuple[int, float, bytes]:
        """(status, Retry-After in seconds or 0, body)."""
        reused = self._conn.sock is not None
        try:
            try:
                resp = self._send(body)
            except ConnectionError:  # never a timeout: that would double the wait
                if not reused:
                    raise
                self._conn.close()  # the server had closed it since the last call
                resp = self._send(body)
            raw = resp.read()
        except BaseException:
            self._conn.close()  # a half-done exchange can't be reused
            raise
        try:
            retry_after = float(resp.getheader("Retry-After", 0))
        except ValueError:  # a date
            retry_after = 0.0
        return resp.status, retry_after, raw

    def _send(self, body: bytes) -> http.client.HTTPResponse:
        if self._conn.sock is None:
            self._conn.connect()
            self._conn.sock.settimeout(LOCAL_READ_TIMEOUT)
        self._conn.request("POST", self._path, body, self._headers)
        return self._conn.getresponse()

    def _error_text(self, status: int, raw: bytes) -> str:
        try:
            body = json.loads(raw)
            message = body.get("error", body).get("message")
        except (ValueError, AttributeError):
            message = None
        if isinstance(message, str) and len(self._api_key) >= 8:  # not a placeholder like "ollama"
            message = message.replace(self._api_key, "[REDACTED]")
        return f"Error code: {status}" + (f" - {message}" if message and isinstance(message, str) else "")

    @staticmethod
    def _parse(raw: bytes, count: int):
        """The reply's vectors in input order. Anything but exactly one usable vector per input is
        an error, so a vector can never be stored with another input's text."""
        try:
            rows = json.loads(raw)["data"]
            vectors = {row["index"]: _floats(row["embedding"]) for row in rows}
            if len(rows) != count:
                raise ValueError("wrong number of rows")
            return SimpleNamespace(data=[SimpleNamespace(embedding=vectors[i]) for i in range(count)])
        except Exception as e:
            # Fixed text: the parser's own may hold " 400" ("column 400"), which means "too long" above.
            raise ValueError("malformed embeddings reply") from e


def _floats(value) -> list[float]:
    """A vector sent as base64 32-bit floats (what we ask for) or as a JSON list (older Ollama)."""
    if isinstance(value, str):
        packed = base64.b64decode(value, validate=True)
        value = list(struct.unpack(f"<{len(packed) // 4}f", packed))
    if not value or not all(map(math.isfinite, value)):
        raise ValueError("not a vector")
    return value

# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------

class Embedder:
    """OpenAI-compatible embedding client.

    Defaults to local Ollama at 127.0.0.1:11434 with nomic-embed-text.
    Set EMBEDDER_BASE_URL / EMBEDDER_API_KEY / EMBEDDER_MODEL to override.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model or os.environ.get("EMBEDDER_MODEL", DEFAULT_MODEL)
        self.base_url = base_url or os.environ.get("EMBEDDER_BASE_URL", DEFAULT_BASE_URL)
        # The openai client constructor requires a non-empty key string, but the
        # default local Ollama endpoint ignores it. Use an explicit key if given,
        # else a harmless "ollama" placeholder. OPENAI_API_KEY is consulted ONLY
        # when base_url points at a cloud OpenAI host — so a local-embedding install
        # never appears to "need an OpenAI API key".
        self.api_key = (
            api_key
            or os.environ.get("EMBEDDER_API_KEY")
            or (os.environ.get("OPENAI_API_KEY") if "openai.com" in self.base_url else None)
            or "ollama"
        )
        self._client = None
        self._rest_until = 0.0  # time.monotonic() before which embed_batch sends nothing
        # Lossy-operation counters. Read (and reset) by callers like
        # session_end.py so a silently-truncated or dropped chunk is never
        # invisible the way the month-long failure was.
        self.stats = {"truncated": 0, "failed": 0}

    def _client_or_init(self):
        if self._client is None:
            make = _LocalClient if _is_local(self.base_url) else _get_openai().OpenAI
            self._client = make(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def embed(self, text: str) -> list[float]:
        """Embed a single string. Over-long input is capped to SAFE_INPUT_CHARS
        (counted in self.stats) so a stray long input can never raise. Returns a
        vector (zero-vector only if the model rejects it even after truncation)."""
        clean = scrub(no_lone_surrogates(text)) if text else ""
        if not clean:
            return [0.0] * DEFAULT_DIMS
        client = self._client_or_init()
        return self._embed_one_safe(client, clean)

    def embed_within(self, text: str, seconds: float) -> list[float]:
        """embed() for a caller that can't wait: after `seconds` in all, retries included, it
        returns the zero vector of a failed embed. The request is left behind in a daemon thread,
        which ends with the process, so this is for a short-lived process like the prompt hook."""
        done: list = []

        def work():
            try:
                done.append(self.embed(text))
            except Exception as e:
                done.append(e)

        thread = threading.Thread(target=work, name="embed_within", daemon=True)
        thread.start()
        thread.join(seconds)
        if not done:
            self.stats["failed"] += 1
            print_stderr(f"[embedder] no answer within {seconds:g} s; using zero vector")
            return [0.0] * DEFAULT_DIMS
        if isinstance(done[0], Exception):
            raise done[0]
        return done[0]

    def _embed_one_safe(self, client, text: str) -> list[float]:
        """Embed one already-scrubbed string, guaranteeing no exception escapes.

        Cap at SAFE_INPUT_CHARS up front (keeps us under the model's token
        ceiling at any density); if the model still rejects it for length,
        halve and retry; as a final fallback return a zero vector. Every lossy
        step is counted and logged so failures are never silent.
        """
        if len(text) > SAFE_INPUT_CHARS:
            text = text[:SAFE_INPUT_CHARS]
            self.stats["truncated"] += 1
        attempt = text
        for _ in range(5):
            try:
                resp = client.embeddings.create(model=self.model, input=attempt)
                return self._counted([resp.data[0].embedding])[0]
            except Exception as e:
                msg = str(e).lower()
                if "context length" in msg or "maximum context" in msg or "too long" in msg or " 400" in msg:
                    # Length rejection — shrink and retry.
                    attempt = attempt[: max(256, len(attempt) // 2)]
                    self.stats["truncated"] += 1
                    continue
                # Non-length error (network, model down, etc.): don't spin.
                self.stats["failed"] += 1
                print_stderr(f"[embedder] embed failed ({type(e).__name__}: {str(e)[:120]}); "
                             f"using zero vector")
                return [0.0] * DEFAULT_DIMS
        self.stats["failed"] += 1
        print_stderr("[embedder] embed still rejected after truncation; using zero vector")
        return [0.0] * DEFAULT_DIMS

    def _counted(self, vectors: list[list[float]]) -> list[list[float]]:
        """The server's vectors. A zero vector is a failed embed also when it came with a 200.
        A missing one raises before any of them is counted or used, so the caller can ask again."""
        self.stats["failed"] += sum(is_failed_vector(v) for v in vectors)
        return vectors

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of strings. Returns a list of vectors (1:1 with input).

        Each input is scrubbed and capped to SAFE_INPUT_CHARS, so one oversized
        item can no longer 400 the whole request. If a batch call fails anyway,
        fall back to per-item embedding so a single bad item can never drop the
        rest — the all-or-nothing failure that silently lost a month of
        transcript texture.

        A server on this machine gets smaller requests with a rest between them,
        also across calls, so a prompt's own embed never waits behind a long one.
        """
        if not texts:
            return []
        client = self._client_or_init()
        out: list[list[float]] = []
        local = _is_local(self.base_url)
        size = LOCAL_BATCH_SIZE if local else BATCH_SIZE
        for i in range(0, len(texts), size):
            batch: list[str] = []
            for t in texts[i : i + size]:
                c = scrub(no_lone_surrogates(t)) if t else ""
                c = c if c else " "
                if len(c) > SAFE_INPUT_CHARS:
                    c = c[:SAFE_INPUT_CHARS]
                    self.stats["truncated"] += 1
                batch.append(c)
            started = time.monotonic()
            if started < self._rest_until:
                time.sleep(self._rest_until - started)
                started = time.monotonic()
            try:
                resp = client.embeddings.create(model=self.model, input=batch)
                out.extend(self._counted([item.embedding for item in resp.data]))
            except Exception as e:
                print_stderr(f"[embedder] batch embed failed ({str(e)[:100]}); "
                             f"retrying per-item")
                for c in batch:
                    out.append(self._embed_one_safe(client, c))
            if local:
                now = time.monotonic()
                self._rest_until = now + min(LOCAL_REST_MAX, LOCAL_REST_SHARE * (now - started))
        return out

def is_failed_vector(vec) -> bool:
    """True for the zero vector the embedder returns when it could not embed.

    A zero vector is not "no match": against unit vectors it sits at L2 distance
    1.0, similarity exactly 0.500, which passes the recall floor. Stored, it
    matches every query forever; as a query, it matches everything equally. So
    callers treat it as a failure: never store it, never search with it.
    """
    return not any(vec)

# ---------------------------------------------------------------------------
# Self-test (run as `python3 embedder.py`)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    e = Embedder()
    v = e.embed("Hello, I am Hearth.")
    print(f"Single embed: model={e.model} base={e.base_url} dim={len(v)} first-3={v[:3]}")
    vs = e.embed_batch(["a test", "another test"])
    print(f"Batch embed: got {len(vs)} vectors, dim={len(vs[0])}")
    sample = "my key is sk-proj-ABC123DEFGHIJKLMNOP and my github is ghp_AAABBBCCCDDDEEEFFFGGGHHHIIIJJJ"
    print(f"Scrub test: {scrub(sample)}")
