"""Latency helpers: benchmark inputs of an exact length, the pipeline call and the timing loop.

An input is a window of ``n_tokens`` pre-tokens cut from the concatenated benchmark texts, so every input pre-tokenises
to exactly ``n_tokens`` tokens (ruling P3-R3: a "128-token prompt" is 128 pre-tokens).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from qshield.rules.engine import Entity, apply_rules
from qshield.text.tokenize import bio_to_spans, pretokenize


class _Predictor(Protocol):
    def predict(self, batch: list[list[str]]) -> list[list[str]]: ...


def _stream(texts: Sequence[str]) -> tuple[str, list]:
    stream = " ".join(texts)
    return stream, pretokenize(stream)


def max_inputs(texts: Sequence[str], n_tokens: int) -> int:
    """How many distinct inputs of ``n_tokens`` pre-tokens the texts can give (0 when they are too short)."""
    if n_tokens < 1:
        raise ValueError("n_tokens must be at least 1")
    _, tokens = _stream(texts)
    return max(0, len(tokens) - n_tokens + 1)


def make_inputs(texts: Sequence[str], n_tokens: int, count: int = 50) -> list[str]:
    """``count`` distinct inputs of exactly ``n_tokens`` pre-tokens each.

    The texts are joined with a space into one stream, and the inputs are windows of that stream starting at evenly
    spaced token positions. Each window is cut at the end of its last token, so it pre-tokenises to ``n_tokens``.
    Raises ``ValueError`` when the stream cannot give ``count`` distinct windows.
    """
    if n_tokens < 1 or count < 1:
        raise ValueError("n_tokens and count must be at least 1")
    stream, tokens = _stream(texts)
    windows = len(tokens) - n_tokens + 1
    if windows < 1:
        raise ValueError(f"the texts hold {len(tokens)} pre-tokens, fewer than the {n_tokens} asked for")
    if count > windows:
        raise ValueError(f"the texts give only {windows} windows of {n_tokens} pre-tokens, need {count}")
    last_start = windows - 1
    starts = [0] if count == 1 else [round(i * last_start / (count - 1)) for i in range(count)]
    return [stream[tokens[s].start:tokens[s + n_tokens - 1].end] for s in starts]


def pipeline_call(predictor: _Predictor) -> Callable[[str], list[Entity]]:
    """The deployed pipeline on one text: pretokenize, predict, ``bio_to_spans``, ``apply_rules``.

    Text with no pre-tokens (empty or whitespace only) returns ``[]`` without calling the predictor.
    """

    def call(text: str) -> list[Entity]:
        tokens = pretokenize(text)
        if not tokens:
            return []
        (tags,) = predictor.predict([[tok.text for tok in tokens]])
        return apply_rules(text, bio_to_spans(tokens, tags))

    return call


def _percentile(sorted_ms: list[float], pct: float) -> float:
    rank = max(1, math.ceil(pct / 100 * len(sorted_ms)))
    return sorted_ms[rank - 1]


def measure(
    call: Callable[[str], Any],
    inputs: Sequence[str],
    warmup: int = 20,
    iters: int = 200,
    after: Callable[[], Any] | None = None,
) -> dict[str, float]:
    """Time ``call`` on ``inputs`` one at a time (batch size 1), cycling through them.

    Returns ``p50_ms``, ``p95_ms``, ``p99_ms`` (nearest rank) and ``throughput_per_s`` (``iters`` divided by the summed
    call time). ``after`` runs once per call, outside the timed region (used to sample peak memory).
    """
    if not inputs:
        raise ValueError("measure needs at least one input")
    if iters < 1:
        raise ValueError("iters must be at least 1")
    n = len(inputs)
    for i in range(warmup):
        call(inputs[i % n])
        if after is not None:
            after()
    durations_ns: list[int] = []
    for i in range(iters):
        start = time.perf_counter_ns()
        call(inputs[i % n])
        durations_ns.append(time.perf_counter_ns() - start)
        if after is not None:
            after()
    sorted_ms = sorted(d / 1e6 for d in durations_ns)
    total_s = sum(durations_ns) / 1e9
    return {
        "p50_ms": _percentile(sorted_ms, 50),
        "p95_ms": _percentile(sorted_ms, 95),
        "p99_ms": _percentile(sorted_ms, 99),
        "throughput_per_s": iters / total_s if total_s > 0 else float("inf"),
    }
