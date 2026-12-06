"""LLM-written realistic prompts, labelled from the values we asked the model to include.

The model writes one user message that contains every supplied value verbatim. Spans are then
recovered by literal search over the returned text, so labels come from the values we supplied and
never from the model's own output. A value the model altered is dropped, not labelled.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from qshield.data.schema import Example, Span
from qshield.data.synth.templates import SLOT_LABELS
from qshield.data.synth.values import ValueFactory
from qshield.labels import SOURCE_ANNOTATED
from qshield.text.script import detect_script
from qshield.text.tokenize import SpanAlignmentError, make_example

_LANG_NAMES = {
    "kk": "Kazakh",
    "ru": "Russian",
    "en": "English",
    "mixed": "a natural mix of Kazakh, Russian and English",
}

_SYSTEM = (
    "You write realistic messages that people send to an AI assistant, for testing a privacy filter. "
    'Reply with a single JSON object of the form {"text": "..."} and nothing else.'
)

# Slot kinds that are never labelled (SLOT_LABELS maps them to None). Negatives carry no entity.
_NEGATIVE_KINDS = ("bad_iin", "year", "quantity", "percent", "job", "version", "city")
_POSITIVE_KINDS = (
    "person", "org", "address", "date", "financial", "contract", "project", "iin", "bin",
    "phone", "iban", "card", "id_card", "passport", "account", "email",
)

_CONTRACT_KEYWORD = {"kk": "келісімшарт", "ru": "договор", "en": "contract"}

logger = logging.getLogger(__name__)
_SAMPLE_CHARS = 300


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


@dataclass
class PromptSpec:
    """What to ask the model for. ``values`` are (label, value) pairs; label is None for email and negatives."""

    lang: str
    style: str
    topic: str
    values: list[tuple[str | None, str]]
    hard_negative: bool = field(default=False)


@dataclass
class GenerateStats:
    kept: int = 0
    bad_json: int = 0
    missing_values: int = 0
    overlap: int = 0
    misaligned: int = 0
    llm_errors: int = 0
    # Count per error code of the calls that raised: a ClientError's code, else the exception class name.
    llm_error_codes: dict[str, int] = field(default_factory=dict)
    # The first message seen for each error code, truncated to 300 characters.
    llm_error_samples: dict[str, str] = field(default_factory=dict)


# Auth failures will fail every later call too, so they stop the run at once instead of being counted.
FATAL_ERROR_CODES = frozenset({"AccessDeniedException", "UnrecognizedClientException", "ExpiredTokenException"})
# Transient service errors, retried with full jitter by BedrockClient.
RETRY_ERROR_CODES = frozenset({
    "ThrottlingException", "ModelTimeoutException", "ServiceUnavailableException", "InternalServerException",
})


def build_request(spec: PromptSpec) -> tuple[str, str]:
    """Return the (system, user) prompt asking for one message that contains every value verbatim."""
    values = json.dumps([value for _, value in spec.values], ensure_ascii=False)
    user = (
        "Write one realistic message that a user would send to an AI assistant.\n"
        f"Language: {_LANG_NAMES[spec.lang]}. Style: {spec.style}. Topic: {spec.topic}.\n"
        f"The message must include each of these values at least once, exactly as written, "
        f"character for character: {values}\n"
        "Do not translate, abbreviate, reformat or add punctuation inside the values. Do not explain anything.\n"
        'Return only JSON: {"text": "<the message>"}'
    )
    return _SYSTEM, user


def _recover(text: str, values: list[tuple[str | None, str]]) -> tuple[list[Span] | None, str]:
    """Return ``(spans, "ok")``, or ``(None, "missing")`` or ``(None, "overlap")`` (R26)."""
    occurrences: list[tuple[int, int, int, str | None]] = []
    for order, (label, value) in enumerate(values):
        if not value:
            return None, "missing"
        found = [m.span() for m in re.finditer(re.escape(value), text)]
        if not found:
            return None, "missing"
        occurrences.extend((start, end, order, label) for start, end in found)

    unlabelled = [(start, end) for start, end, _, label in occurrences if label is None]
    labelled = sorted(
        (c for c in occurrences if c[3] is not None),
        key=lambda c: (-(c[1] - c[0]), c[2], c[0]),
    )
    accepted: list[tuple[int, int, str]] = []
    for start, end, _, label in labelled:
        # R26: any overlap with an unlabelled occurrence drops the sample, unless the unlabelled
        # occurrence lies strictly inside this labelled one. Otherwise an entity would be left
        # partly unlabelled.
        for u_start, u_end in unlabelled:
            if u_start < end and start < u_end:
                unlabelled_inside_labelled = (
                    start <= u_start and u_end <= end and (u_start, u_end) != (start, end)
                )
                if not unlabelled_inside_labelled:
                    return None, "overlap"
        overlapping = [a for a in accepted if a[0] < end and start < a[1]]
        if not overlapping:
            accepted.append((start, end, label))
        elif all(a[0] <= start and end <= a[1] for a in overlapping):
            # Fully inside a longer labelled occurrence: the longer value wins.
            continue
        else:
            return None, "overlap"
    spans = sorted(
        (Span(start, end, label) for start, end, label in accepted),
        key=lambda sp: (sp.start, sp.end),
    )
    return spans, "ok"


def recover_spans(text: str, values: list[tuple[str | None, str]]) -> list[Span] | None:
    """Find every occurrence of every value in ``text`` and return the labelled spans.

    Returns None if any value does not occur, or on an overlap that would leave an entity partly
    unlabelled (R26). A labelled value fully inside a longer labelled one is dropped in favour of the
    longer one. Values with label None must occur but produce no span.
    """
    return _recover(text, values)[0]


def _parse_text(raw: str) -> str | None:
    """Return the ``text`` field of the model's JSON reply, or None if it is not that JSON."""
    body = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.DOTALL)
    if fenced:
        body = fenced.group(1)
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("text"), str):
        return None
    return data["text"]


def _is_fatal(exc: BaseException) -> bool:
    return isinstance(exc, ClientError) and exc.response.get("Error", {}).get("Code") in FATAL_ERROR_CODES


def _replies(
    client: LLMClient, requests: list[tuple[str, str]], max_workers: int
) -> Iterator[str | BaseException]:
    """Yield each request's reply, or the exception it raised, in request order.

    Fatal errors (auth) are re-raised at once. Other exceptions are yielded so the caller can count them.
    With ``max_workers > 1`` all calls are submitted up front.
    """
    if max_workers <= 1:
        for system, user in requests:
            try:
                reply: str | BaseException = client.complete(system, user)
            except Exception as exc:
                if _is_fatal(exc):
                    raise
                reply = exc
            yield reply
        return
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = [pool.submit(client.complete, system, user) for system, user in requests]
        for future in futures:
            try:
                reply = future.result()
            except Exception as exc:
                if _is_fatal(exc):
                    raise
                reply = exc
            yield reply
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _error_code(exc: BaseException) -> str:
    if isinstance(exc, ClientError):
        return str(exc.response.get("Error", {}).get("Code", "Unknown"))
    return type(exc).__name__


def _error_detail(stats: GenerateStats) -> str:
    """The error codes with their counts, then each code's first sample message."""
    codes = json.dumps(dict(sorted(stats.llm_error_codes.items())))
    samples = "; ".join(f"{code}: {sample}" for code, sample in sorted(stats.llm_error_samples.items()))
    return f"errors: {codes}; samples: {samples}"


def _check_error_rate(stats: GenerateStats, processed: int, max_error_rate: float, min_calls: int) -> None:
    if processed >= min_calls and stats.llm_errors / processed > max_error_rate:
        raise RuntimeError(
            f"LLM error rate {stats.llm_errors}/{processed} exceeds {max_error_rate:.2%}; {_error_detail(stats)}; "
            "the build is stopped so a broken endpoint does not produce a biased dataset"
        )


def _check_not_all_failed(stats: GenerateStats, processed: int) -> None:
    """End-of-run check, whatever the run size: if every call failed, the run must not return silently."""
    if processed >= 1 and stats.llm_errors == processed:
        raise RuntimeError(
            f"all {processed} LLM calls failed; {_error_detail(stats)}; no LLM rows were produced"
        )


def _generate(
    client: LLMClient,
    specs: list[PromptSpec],
    source: str,
    stats: GenerateStats,
    max_workers: int,
    max_error_rate: float,
    min_calls_for_rate: int,
) -> Iterator[Example]:
    requests = [build_request(spec) for spec in specs]
    # Stats are updated here, on the consuming thread only, so worker threads never touch them.
    for index, (spec, reply) in enumerate(zip(specs, _replies(client, requests, max_workers))):
        if isinstance(reply, BaseException):
            stats.llm_errors += 1
            code = _error_code(reply)
            stats.llm_error_codes[code] = stats.llm_error_codes.get(code, 0) + 1
            if code not in stats.llm_error_samples:
                sample = str(reply)[:_SAMPLE_CHARS]
                stats.llm_error_samples[code] = sample
                logger.warning("LLM error %s: %s", code, sample)
            _check_error_rate(stats, index + 1, max_error_rate, min_calls_for_rate)
            continue
        text = _parse_text(reply)
        if text is None:
            stats.bad_json += 1
            continue
        spans, reason = _recover(text, spec.values)
        if spans is None:
            if reason == "overlap":
                stats.overlap += 1
            else:
                stats.missing_values += 1
            continue
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        try:
            example = make_example(
                text,
                spans,
                id=f"{source}-{index}-{digest}",
                lang=spec.lang,
                script=detect_script(text),
                source=source,
                is_synthetic=True,
                is_augmented=False,
                annotated_labels=SOURCE_ANNOTATED[source],
                is_hard_negative=spec.hard_negative,
            )
        except SpanAlignmentError:
            stats.misaligned += 1
            continue
        stats.kept += 1
        yield example
    _check_not_all_failed(stats, len(specs))


def generate(
    client: LLMClient,
    specs: list[PromptSpec],
    rng: random.Random,
    *,
    source: str = "llm",
    max_workers: int = 1,
    max_error_rate: float = 0.02,
    min_calls_for_rate: int = 50,
) -> Iterator[Example]:
    """Yield one example per spec whose reply parses and whose values all survive.

    With ``max_workers > 1`` the client is called from a thread pool, but examples are yielded in spec
    order, so the output and the stats match ``max_workers=1`` exactly.

    A call that raises (other than an auth error) drops its spec and counts in ``llm_errors``. Once at
    least ``min_calls_for_rate`` specs are processed and ``llm_errors / processed`` exceeds
    ``max_error_rate``, a ``RuntimeError`` is raised. Auth errors (``FATAL_ERROR_CODES``) re-raise at once.
    When every call of a non-empty run fails, a ``RuntimeError`` is raised at the end whatever the run size.
    Error counts per code are kept in ``llm_error_codes``.

    Skipped specs are counted in ``generate.stats`` (a ``GenerateStats``) for the most recent call.
    ``rng`` is accepted for the generator interface; the model's sampling is not seedable through
    ``LLMClient``, so this function draws no random numbers of its own.
    """
    stats = GenerateStats()
    generate.stats = stats  # type: ignore[attr-defined]
    return _generate(client, specs, source, stats, max_workers, max_error_rate, min_calls_for_rate)


def _contract(factory: ValueFactory, lang: str) -> str:
    # R22: the value carries its document keyword so the recovered span covers keyword and number.
    value = factory.contract_id(lang)
    if value.startswith("No."):
        return f"{_CONTRACT_KEYWORD['en']} {value}"
    keyword = _CONTRACT_KEYWORD["kk"] if lang == "kk" else _CONTRACT_KEYWORD["ru"]
    return f"{keyword} {value}"


_MAKERS: dict[str, Callable[[ValueFactory, str], str]] = {
    "org": lambda f, lang: f.org(lang),
    "address": lambda f, lang: f.address(lang),
    "date": lambda f, lang: f.date(lang),
    "financial": lambda f, lang: f.financial(lang),
    "contract": _contract,
    "project": lambda f, lang: f.project(),
    "iin": lambda f, lang: f.iin(),
    "bin": lambda f, lang: f.bin(),
    "phone": lambda f, lang: f.phone(),
    "iban": lambda f, lang: f.iban(),
    "card": lambda f, lang: f.card(),
    "id_card": lambda f, lang: f.id_card(),
    "passport": lambda f, lang: f.passport(),
    "account": lambda f, lang: f.account(),
    "bad_iin": lambda f, lang: f.bad_iin(),
    "year": lambda f, lang: f.year(),
    "quantity": lambda f, lang: f.quantity(lang),
    "percent": lambda f, lang: f.percent(),
    "job": lambda f, lang: f.job_title(lang),
    "version": lambda f, lang: f.version(),
    "city": lambda f, lang: f.city(),
}


def _script_for(lang: str, factory: ValueFactory) -> str:
    if lang == "en":
        return "latn"
    return factory.rng.choice(("cyrl", "cyrl", "cyrl", "latn"))


def _spec_values(factory: ValueFactory, lang: str, kinds: list[str]) -> list[tuple[str | None, str]]:
    values: list[tuple[str | None, str]] = []
    person: str | None = None
    for kind in kinds:
        if kind == "person":
            person = factory.person(lang, _script_for(lang, factory))
            value = person
        elif kind == "email":
            # Email uses the person already in the prompt, or a fresh one that is not listed.
            owner = person if person is not None else factory.person(lang, _script_for(lang, factory))
            value = factory.email(owner)
        else:
            value = _MAKERS[kind](factory, lang)
        values.append((SLOT_LABELS[kind], value))
    return values


def make_specs(
    factory: ValueFactory,
    n: int,
    langs: list[str],
    styles: list[str],
    topics: list[str],
    rng: random.Random,
    negative_share: float = 0.2,
) -> list[PromptSpec]:
    """Draw ``n`` prompt specs. A ``negative_share`` fraction carry only unlabelled values."""
    if not (langs and styles and topics):
        raise ValueError("langs, styles and topics must be non-empty")
    specs: list[PromptSpec] = []
    for _ in range(n):
        lang = rng.choice(langs)
        style = rng.choice(styles)
        topic = rng.choice(topics)
        if rng.random() < negative_share:
            kinds = rng.sample(_NEGATIVE_KINDS, rng.randint(1, 2))
            specs.append(PromptSpec(lang, style, topic, _spec_values(factory, lang, kinds), hard_negative=True))
            continue
        kinds = rng.sample(_POSITIVE_KINDS, rng.randint(1, 4))
        if all(SLOT_LABELS[kind] is None for kind in kinds):
            kinds.append("person")
        specs.append(PromptSpec(lang, style, topic, _spec_values(factory, lang, kinds)))
    return specs


class BedrockClient:
    """``LLMClient`` backed by Bedrock ``converse``.

    Retries ``RETRY_ERROR_CODES`` with exponential backoff and full jitter (sleep ``uniform(0, base * 2**attempt)``).
    Any other error, including auth errors, is raised at once.

    The reply is the join of its ``text`` blocks only, so a reasoning model's ``reasoningContent`` is skipped.
    ``max_tokens`` bounds the whole reply, reasoning tokens included. Sampling parameters are never sent: the
    reasoning model rejects ``temperature``. ``counters()`` reports the calls made by this client: replies cut
    off at ``max_tokens`` and token usage. Retried attempts are not counted.

    ``model_id`` has no default and is never hardcoded here. ``client``, ``sleep`` and ``uniform`` are
    injectable for tests.
    """

    def __init__(
        self,
        model_id: str,
        region: str,
        *,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
        base_delay: float = 1.0,
        max_tokens: int = 4096,
        uniform: Callable[[float, float], float] = random.uniform,
        max_pool_connections: int = 10,
    ) -> None:
        self.model_id = model_id
        if client is None:
            # Pool sized to the caller's concurrency. Botocore keeps one retry for connection drops and read
            # timeouts, which the loop in ``complete`` does not catch. Its legacy default (5 attempts) would also
            # retry throttling and 5xx and multiply the app's own retries, so it is capped here.
            config = Config(
                max_pool_connections=max_pool_connections,
                read_timeout=300,
                connect_timeout=10,
                retries={"mode": "standard", "total_max_attempts": 2},
            )
            client = boto3.client("bedrock-runtime", region_name=region, config=config)
        self._client = client
        self._sleep = sleep
        self._uniform = uniform
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_tokens = max_tokens
        self._lock = threading.Lock()
        self._truncated = 0
        self._input_tokens = 0
        self._output_tokens = 0

    def counters(self) -> dict[str, int]:
        with self._lock:
            return {
                "llm_truncated": self._truncated,
                "llm_input_tokens": self._input_tokens,
                "llm_output_tokens": self._output_tokens,
            }

    def complete(self, system: str, user: str) -> str:
        request = {
            "modelId": self.model_id,
            "system": [{"text": system}],
            "messages": [{"role": "user", "content": [{"text": user}]}],
            "inferenceConfig": {"maxTokens": self.max_tokens},
        }
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.converse(**request)
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code")
                if code not in RETRY_ERROR_CODES or attempt == self.max_retries:
                    raise
                self._sleep(self._uniform(0.0, self.base_delay * 2**attempt))
                continue
            usage = response.get("usage", {})
            with self._lock:
                self._input_tokens += int(usage.get("inputTokens", 0))
                self._output_tokens += int(usage.get("outputTokens", 0))
                truncated = response.get("stopReason") == "max_tokens"
                if truncated:
                    self._truncated += 1
            if truncated:
                # Blank, not the cut-off text: CachingClient never stores a blank reply, so a truncated reply
                # is not replayed on rebuilds. The parse step drops it as bad JSON.
                return ""
            content = response["output"]["message"]["content"]
            return "".join(block["text"] for block in content if "text" in block)
        raise AssertionError("unreachable")
