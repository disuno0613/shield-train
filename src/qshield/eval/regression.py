"""Regression cases for the full pipeline: model spans (optional) passed through the rule engine.

A case lists entities that must appear (``expect``, exact text and type) and strings that must not appear inside
any predicted entity (``forbid``). ``rules_only`` cases run with no model spans, so they pass or fail the same way
with or without a predictor. Other cases are skipped when ``predictor`` is None.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

from qshield.rules.engine import Entity, apply_rules
from qshield.text.tokenize import bio_to_spans, pretokenize


class Predictor(Protocol):
    """Any object that tags a batch of pre-tokenised texts with BIO tags, one list per text."""

    def predict(self, batch: list[list[str]]) -> list[list[str]]: ...


@dataclass
class Case:
    id: str
    text: str
    expect: list[dict[str, str]] = field(default_factory=list)
    forbid: list[str] = field(default_factory=list)
    rules_only: bool = False


def load_cases(path: str | Path) -> list[Case]:
    with Path(path).open(encoding="utf-8") as fh:
        raw: Any = yaml.safe_load(fh)
    return [
        Case(
            id=str(d["id"]),
            text=str(d["text"]),
            expect=[dict(e) for e in d.get("expect", [])],
            forbid=[str(f) for f in d.get("forbid", [])],
            rules_only=bool(d.get("rules_only", False)),
        )
        for d in raw
    ]


def _entities(case: Case, predictor: Predictor | None) -> list[Entity]:
    if case.rules_only or predictor is None:
        model_spans = []
    else:
        tokens = pretokenize(case.text)
        if tokens:
            tags = predictor.predict([[t.text for t in tokens]])[0]
            model_spans = bio_to_spans(tokens, tags)
        else:
            model_spans = []
    return apply_rules(case.text, model_spans, candidate_union=True)


def _problems(case: Case, entities: Sequence[Entity]) -> list[str]:
    problems = []
    for exp in case.expect:
        if not any(e.text == exp["text"] and e.type == exp["type"] for e in entities):
            problems.append(f"expected {exp['type']} {exp['text']!r}")
    for bad in case.forbid:
        hits = [f"{e.type} {e.text!r}" for e in entities if bad in e.text]
        if hits:
            problems.append(f"forbidden {bad!r} found in {', '.join(hits)}")
    return problems


def run_regression(predictor: Predictor | None, cases: Sequence[Case]) -> list[str]:
    """One failure message per broken case. Cases that need a model are skipped when ``predictor`` is None."""
    failures = []
    for case in cases:
        if predictor is None and not case.rules_only:
            continue
        problems = _problems(case, _entities(case, predictor))
        if problems:
            failures.append(f"{case.id}: " + "; ".join(problems))
    return failures
