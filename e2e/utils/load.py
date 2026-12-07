"""Sustained mixed load and correctness canaries for the engine soak scenario.

The driver keeps a fixed number of worker threads in flight, each drawing
requests from a seeded request mix until stopped, and writes one JSON line
per request. The canary replays prompts whose answers are fixed, so a
replica that starts answering wrongly is caught even while every request
still returns HTTP 200.
"""

import json
import logging
import random
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Deque, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

CHAT_PATH = "/v1/chat/completions"

# Request classes: name, weight, (min input tokens, max input tokens),
# (min output tokens, max output tokens). Short chat dominates; long
# prompts make the engine prefill large steps and long outputs fill its
# KV cache.
REQUEST_CLASSES: Tuple[Tuple[str, int, Tuple[int, int], Tuple[int, int]], ...] = (
    ("short", 55, (32, 256), (64, 256)),
    ("medium", 25, (1024, 2048), (128, 512)),
    ("long", 10, (6144, 8192), (64, 256)),
    ("long_output", 10, (32, 128), (1024, 2048)),
)
REQUEST_CLASSES_BY_NAME = {spec[0]: spec for spec in REQUEST_CLASSES}

# Errors that mean the service is not answering rather than answering
# badly; a worker that hits several in a row pauses briefly so an outage
# does not turn into a tight loop of failing requests.
BACKOFF_ERRORS = frozenset({"http_5xx", "timeout", "transport_error"})
BACKOFF_AFTER = 5

# Prompts whose answer is fixed: kind, prompt, expected answer. The answer
# is compared after normalize_answer().
CANARY_PROMPTS: Tuple[Tuple[str, str, str], ...] = (
    (
        "copy",
        'Repeat the text between the quotes exactly, with nothing else: '
        '"falcon 4177 quartz"',
        "falcon 4177 quartz",
    ),
    (
        "copy",
        'Repeat the text between the quotes exactly, with nothing else: '
        '"velvet harbor 9028"',
        "velvet harbor 9028",
    ),
    (
        "copy",
        'Repeat the text between the quotes exactly, with nothing else: '
        '"orbit maple 5561"',
        "orbit maple 5561",
    ),
    (
        "copy",
        'Repeat the text between the quotes exactly, with nothing else: '
        '"copper meadow 7309"',
        "copper meadow 7309",
    ),
    ("arithmetic", "What is 17 + 26? Reply with only the number.", "43"),
    ("arithmetic", "What is 9 * 7? Reply with only the number.", "63"),
    ("arithmetic", "What is 144 - 89? Reply with only the number.", "55"),
    ("arithmetic", "What is 84 / 4? Reply with only the number.", "21"),
)
# The prompt every replica is asked directly on its own port.
PROBE_PROMPT, PROBE_EXPECTED = CANARY_PROMPTS[2][1], CANARY_PROMPTS[2][2]

# Narrative English runs about 1.3 tokens per word with Qwen tokenizers,
# and a generated sentence has nine words.
TOKENS_PER_WORD = 1.3
WORDS_PER_SENTENCE = 9

_SUBJECTS = (
    "engineer harbor museum observatory village library garden laboratory "
    "bridge archive farm academy theater lighthouse market factory clinic "
    "station cathedral winery"
).split()
_OBJECTS = (
    "notes readings letters maps invoices photographs samples drawings "
    "ledgers records sketches reports"
).split()
_VERBS = (
    "records reviews compares archives copies measures indexes summarizes "
    "files restores"
).split()
_ADJECTIVES = (
    "old plain early later annual local draft final detailed brief rough bound"
).split()
_ADVERBS = ("carefully", "twice", "daily", "again", "promptly", "in full", "at once")

SHORT_PROMPTS = (
    "Explain in two sentences why the sky is blue.",
    "Give three tips for writing clear technical documentation.",
    "What is the difference between a process and a thread? Answer briefly.",
    "Suggest a name for a small coffee shop and say why it fits.",
    "Summarize the water cycle in three sentences.",
    "List four things to check before deploying a service.",
    "Write a two-sentence story about a lighthouse keeper.",
    "Explain what a hash table is to a beginner, in three sentences.",
)

# Open-ended questions are answered in a few dozen tokens however large
# max_tokens is; these keep the model generating until the limit.
LONG_OUTPUT_PROMPTS = (
    "Write the integers from 1 to 900 in ascending order, one per line, "
    "with no other text.",
    "Repeat the line 'The quick brown fox jumps over the lazy dog.' exactly "
    "300 times, each on its own line, with no other text.",
    "Write the integers from 1000 down to 100 in descending order, one per "
    "line, with no other text.",
    "List 400 different three-digit numbers, one per line, with no other text.",
)

# The last integer in an answer to an arithmetic prompt is the answer
# itself; models state the sum ("17 + 26 = 43") or reason before it.
_LAST_INTEGER = re.compile(r"-?\d+(?![\s\S]*\d)")


def answer_matches(kind: str, actual: str, expected: str) -> bool:
    """Whether a canary answer is right for a prompt of ``kind``.

    A copied string must come back as that string; an arithmetic answer is
    right when the last number in the reply is the expected one.
    """
    normalized = normalize_answer(actual)
    if kind == "arithmetic":
        match = _LAST_INTEGER.search(normalized.replace(",", ""))
        return match is not None and match.group(0) == expected
    return normalized == expected


def normalize_answer(text: str) -> str:
    """Reduce an answer to the form the canary compares.

    Models wrap a copied string in quotes or end a number with a period;
    neither is a wrong answer, so surrounding quotes, backticks and a
    trailing period are dropped and the rest is case-folded.
    """
    return text.strip().strip("\"'`").rstrip(".! ").strip().lower()


def build_prompt(rng: random.Random, tokens: int, kind: str) -> str:
    """Build a user prompt of roughly ``tokens`` tokens for a request class."""
    if kind == "short":
        return rng.choice(SHORT_PROMPTS)
    if kind == "long_output":
        return rng.choice(LONG_OUTPUT_PROMPTS)
    sentences = []
    for _ in range(max(1, round(tokens / TOKENS_PER_WORD / WORDS_PER_SENTENCE))):
        sentences.append(
            f"The {rng.choice(_ADJECTIVES)} {rng.choice(_SUBJECTS)} "
            f"{rng.choice(_VERBS)} the {rng.choice(_ADJECTIVES)} "
            f"{rng.choice(_OBJECTS)} {rng.choice(_ADVERBS)}."
        )
    return (
        "Read the notes below and answer in one sentence: what do the "
        "notes describe?\n\n" + " ".join(sentences)
    )


@dataclass
class RequestRecord:
    """Outcome of one load request, in the shape it is written to disk."""

    started_at: float
    worker: int
    kind: str
    stream: bool
    aborted: bool
    expected_client_error: bool
    status: int = 0
    error: str = ""
    error_detail: str = ""
    ttft_ms: Optional[float] = None
    latency_ms: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    chunks: int = 0
    content_chars: int = 0


@dataclass
class CanaryRecord:
    """One canary prompt sent through the gateway and how it was answered."""

    started_at: float
    prompt_index: int
    kind: str
    expected: str
    actual: str
    ok: bool
    status: int = 0
    error: str = ""
    latency_ms: float = 0.0


class JsonlWriter:
    """Append JSON lines to one file from several threads."""

    def __init__(self, path):
        self._lock = threading.Lock()
        self._file = open(path, "a", encoding="utf-8")

    def write(self, record) -> None:
        data = record if isinstance(record, dict) else asdict(record)
        line = json.dumps(data, default=str)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            self._file.close()


def make_http_client(base_url: str, api_key: str, read_timeout: float) -> httpx.Client:
    """HTTP client for inference traffic through the gateway.

    trust_env=False keeps proxies from the environment out of the path, the
    same way GPUStackClient does, so the load always reaches the configured
    server directly.
    """
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=httpx.Timeout(connect=10.0, read=read_timeout, write=60.0, pool=10.0),
        trust_env=False,
    )


class LoadDriver:
    """Keep a fixed number of mixed requests in flight until stopped.

    Args:
        base_url: GPUStack server URL (the gateway)
        api_key: API key the load authenticates with
        model: Model name every request asks for
        concurrency: Worker threads, i.e. requests in flight
        stream_ratio: Fraction of requests sent as SSE streams
        abort_ratio: Fraction of streaming requests the client aborts after
            the first content chunk
        invalid_ratio: Fraction of requests made invalid on purpose
        seed: Seed of the request mix; each worker derives its own stream
        writer: Receiver of the per-request records
        read_timeout: Seconds a single read of a response may take
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        concurrency: int,
        stream_ratio: float,
        abort_ratio: float,
        invalid_ratio: float,
        seed: int,
        writer: JsonlWriter,
        read_timeout: float = 300.0,
    ):
        self.base_url = base_url
        self.model = model
        self.concurrency = concurrency
        self.stream_ratio = stream_ratio
        self.abort_ratio = abort_ratio
        self.invalid_ratio = invalid_ratio
        self.seed = seed
        self._api_key = api_key
        self._writer = writer
        self._read_timeout = read_timeout
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self._lock = threading.Lock()
        self._counts: Dict[str, int] = {}
        self._server_error_times: Deque[float] = deque()

    def start(self) -> None:
        """Start the worker threads."""
        for index in range(self.concurrency):
            thread = threading.Thread(
                target=self._worker,
                args=(index,),
                name=f"soak-load-{index}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)

    def stop(self, timeout: float = 330.0) -> None:
        """Stop issuing requests and wait for the ones in flight to finish."""
        self._stop.set()
        deadline = time.monotonic() + timeout
        for thread in self._threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))

    def snapshot(self) -> dict:
        """Totals so far, keyed by outcome."""
        with self._lock:
            return dict(self._counts)

    def recent_server_errors(self, seconds: float) -> int:
        """5xx responses and transport failures in the last ``seconds``."""
        cutoff = time.monotonic() - seconds
        with self._lock:
            while self._server_error_times and self._server_error_times[0] < cutoff:
                self._server_error_times.popleft()
            return len(self._server_error_times)

    def _worker(self, index: int) -> None:
        rng = random.Random(self.seed * 1009 + index)
        client = make_http_client(self.base_url, self._api_key, self._read_timeout)
        consecutive = 0
        try:
            while not self._stop.is_set():
                record = self._send(client, rng, index)
                self._record(record)
                consecutive = consecutive + 1 if record.error in BACKOFF_ERRORS else 0
                if consecutive >= BACKOFF_AFTER:
                    time.sleep(min(2.0, 0.2 * consecutive))
        finally:
            client.close()

    def _send(
        self, client: httpx.Client, rng: random.Random, worker: int
    ) -> RequestRecord:
        kind = rng.choices(
            [spec[0] for spec in REQUEST_CLASSES],
            weights=[spec[1] for spec in REQUEST_CLASSES],
        )[0]
        _, _, (in_lo, in_hi), (out_lo, out_hi) = REQUEST_CLASSES_BY_NAME[kind]
        invalid = rng.random() < self.invalid_ratio
        stream = not invalid and rng.random() < self.stream_ratio
        record = RequestRecord(
            started_at=time.time(),
            worker=worker,
            kind=kind,
            stream=stream,
            aborted=stream and rng.random() < self.abort_ratio,
            expected_client_error=invalid,
        )
        body = self._body(
            build_prompt(rng, rng.randint(in_lo, in_hi), kind),
            0 if invalid else rng.randint(out_lo, out_hi),
            stream,
        )
        try:
            if stream:
                self._send_stream(client, body, record)
            else:
                self._send_once(client, body, record)
        except httpx.TimeoutException as e:
            record.error = "timeout"
            record.error_detail = type(e).__name__
        except httpx.HTTPError as e:
            record.error = "transport_error"
            record.error_detail = f"{type(e).__name__}: {e}"[:300]
        record.latency_ms = round((time.time() - record.started_at) * 1000, 1)
        return record

    def _body(self, prompt: str, max_tokens: int, stream: bool) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.9,
            # Qwen3 emits its reasoning inside the answer unless the chat
            # template is told not to, which would spend the token budget
            # on thinking instead of on the answer.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        return body

    def _send_once(
        self, client: httpx.Client, body: dict, record: RequestRecord
    ) -> None:
        response = client.post(CHAT_PATH, json=body)
        record.status = response.status_code
        if response.status_code >= 400:
            record.error = "http_5xx" if response.status_code >= 500 else "http_4xx"
            record.error_detail = response.text[:300]
            return
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        usage = data.get("usage") or {}
        record.finish_reason = choice.get("finish_reason")
        record.prompt_tokens = usage.get("prompt_tokens")
        record.completion_tokens = usage.get("completion_tokens")
        record.content_chars = len(content)
        if not content.strip():
            record.error = "empty_response"

    def _send_stream(
        self, client: httpx.Client, body: dict, record: RequestRecord
    ) -> None:
        done = False
        first_chunk_at = None
        content = []
        with client.stream("POST", CHAT_PATH, json=body) as response:
            record.status = response.status_code
            if response.status_code >= 400:
                record.error = "http_5xx" if response.status_code >= 500 else "http_4xx"
                record.error_detail = response.read().decode(errors="replace")[:300]
                return
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: ") :].strip()
                if payload == "[DONE]":
                    done = True
                    break
                if first_chunk_at is None:
                    first_chunk_at = time.time()
                record.chunks += 1
                chunk = json.loads(payload)
                usage = chunk.get("usage")
                if usage:
                    record.prompt_tokens = usage.get("prompt_tokens")
                    record.completion_tokens = usage.get("completion_tokens")
                for choice in chunk.get("choices", []):
                    text = (choice.get("delta") or {}).get("content") or ""
                    if text:
                        content.append(text)
                    if choice.get("finish_reason"):
                        record.finish_reason = choice["finish_reason"]
                # Leaving the response block closes the connection, which
                # is the client abort this request was drawn to perform.
                if record.aborted and content:
                    break
        if first_chunk_at is not None:
            record.ttft_ms = round((first_chunk_at - record.started_at) * 1000, 1)
        record.content_chars = sum(len(part) for part in content)
        if record.aborted:
            record.error = "aborted"
        elif not done:
            record.error = (
                "stream_broken" if not record.finish_reason else "stream_no_done"
            )
        elif not content and not record.completion_tokens:
            record.error = "empty_response"

    def _record(self, record: RequestRecord) -> None:
        with self._lock:
            # An invalid request answered with 4xx is the expected outcome
            # of its request class, counted apart from real 4xx failures.
            expected_4xx = record.error == "http_4xx" and record.expected_client_error
            outcome = "expected_4xx" if expected_4xx else (record.error or "ok")
            self._counts[outcome] = self._counts.get(outcome, 0) + 1
            if record.error in BACKOFF_ERRORS:
                self._server_error_times.append(time.monotonic())
        self._writer.write(record)


class CanaryRunner(threading.Thread):
    """Replay the fixed-answer prompts through the gateway at a fixed interval.

    The rounds a run completes before its warmup ends form the baseline the
    report reads from the records: a prompt the model gets right throughout
    the baseline is a stable prompt, and a later miss on it is a
    correctness finding. A prompt the model already misses in the baseline
    says something about the model rather than the serving path.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        interval: float,
        writer: JsonlWriter,
    ):
        super().__init__(name="soak-canary", daemon=True)
        self.base_url = base_url
        self.model = model
        self.interval = interval
        self._api_key = api_key
        self._writer = writer
        self._stop_event = threading.Event()

    def stop(self) -> None:
        """Stop after the round in progress."""
        self._stop_event.set()

    def run(self) -> None:
        client = make_http_client(self.base_url, self._api_key, 120.0)
        try:
            while not self._stop_event.is_set():
                self._round(client)
                self._stop_event.wait(self.interval)
        finally:
            client.close()

    def _round(self, client: httpx.Client) -> None:
        for index, (kind, prompt, expected) in enumerate(CANARY_PROMPTS):
            if self._stop_event.is_set():
                return
            self._writer.write(self._send(client, index, kind, prompt, expected))

    def _send(
        self, client: httpx.Client, index: int, kind: str, prompt: str, expected: str
    ) -> CanaryRecord:
        record = CanaryRecord(
            started_at=time.time(),
            prompt_index=index,
            kind=kind,
            expected=expected,
            actual="",
            ok=False,
        )
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 48,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            response = client.post(CHAT_PATH, json=body)
            record.status = response.status_code
            if response.status_code >= 400:
                record.error = f"http_{response.status_code}"
            else:
                choice = (response.json().get("choices") or [{}])[0]
                record.actual = (choice.get("message") or {}).get("content") or ""
                record.ok = answer_matches(kind, record.actual, expected)
        except httpx.HTTPError as e:
            record.error = type(e).__name__
        record.latency_ms = round((time.time() - record.started_at) * 1000, 1)
        return record
