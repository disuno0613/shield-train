"""Latency helpers: input construction, the pipeline call and the timing loop. CPU only, no model files."""

from __future__ import annotations

import time

import pytest

from qshield.bench.latency import make_inputs, measure, pipeline_call
from qshield.text.tokenize import pretokenize

TEXTS = [
    "Aida Nurlanova joined Ortas LLP on 12 February 2024.",
    "Самал Әбдіқызы 2024 жылғы 3 наурызда қол қойды.",
    "Юрист Олег Волков согласовал документы 20 июня 2024 года.",
    "Ticket 55443322 was opened by Liam Brown, phone +7 701 555 0199.",
    "Quarterly plan is ready for review.",
]


class _AllOutside:
    """Predictor stub: every token is O."""

    def predict(self, batch):
        return [["O"] * len(tokens) for tokens in batch]


def test_make_inputs_exact_length():
    inputs = make_inputs(TEXTS, 32, count=10)

    assert len(inputs) == 10
    assert all(len(pretokenize(text)) == 32 for text in inputs)


def test_make_inputs_distinct():
    inputs = make_inputs(TEXTS, 32, count=10)

    assert len(set(inputs)) == 10


def test_make_inputs_fails_on_empty_corpus():
    with pytest.raises(ValueError):
        make_inputs([], 32, count=3)


def test_measure_keys():
    def call(_text):
        time.sleep(0.001)

    stats = measure(call, ["a"], warmup=1, iters=5)

    assert set(stats) == {"p50_ms", "p95_ms", "p99_ms", "throughput_per_s"}
    assert 0.9 <= stats["p50_ms"] <= 5


def test_measure_calls_after_hook_every_iteration():
    calls: list[str] = []
    hook_calls: list[int] = []

    measure(calls.append, ["x", "y"], warmup=2, iters=4, after=lambda: hook_calls.append(1))

    assert len(calls) == 6
    assert len(hook_calls) == 6


def test_pipeline_call_empty():
    assert pipeline_call(_AllOutside())("") == []


def test_pipeline_call_whitespace_only():
    assert pipeline_call(_AllOutside())("   \n\t ") == []


def test_pipeline_call_all_outside_gives_no_entities():
    assert pipeline_call(_AllOutside())("Aida Nurlanova joined Ortas LLP.") == []


def test_measure_throughput_is_finite_when_calls_take_no_time():
    stats = measure(lambda _text: None, ["a"], warmup=0, iters=3)

    assert stats["throughput_per_s"] < float("inf")
    assert stats["throughput_per_s"] > 0
