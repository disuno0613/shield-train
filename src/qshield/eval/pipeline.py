"""End-to-end pipeline metrics: model spans passed through the rule engine, scored on digit types.

Gold final entities are ``apply_rules(text, gold_spans, candidate_union=False)``; predicted final entities are
``apply_rules(text, pred_spans, candidate_union)``. An entity matches only when its character offsets and type
both agree. Model spans whose label is not in ``Example.annotated_labels`` are dropped on both sides first.

A type with no gold and no predicted entities emits no ``pipe_f1`` key.
"""

from __future__ import annotations

from collections.abc import Sequence

from qshield.data.schema import Example, Span
from qshield.eval.metrics import _f1
from qshield.rules.engine import Entity, apply_rules
from qshield.text.tokenize import bio_to_spans, pretokenize

DIGIT_TYPES: tuple[str, ...] = ("IIN", "PHONE", "DOC_NUMBER", "CARD", "IBAN", "BANK_ACCOUNT", "NUM_ID")

MISSED = "MISSED"
SPURIOUS = "SPURIOUS"


def _model_spans(ex: Example, tags: Sequence[str]) -> list[Span]:
    tokens = pretokenize(ex.text)
    return [sp for sp in bio_to_spans(tokens, tags) if sp.label in ex.annotated_labels]


def _digit_entities(text: str, spans: list[Span], candidate_union: bool) -> list[Entity]:
    return [e for e in apply_rules(text, spans, candidate_union) if e.type in DIGIT_TYPES]


def pipeline_metrics(
    split: str,
    examples: list[Example],
    pred_tags: list[list[str]],
    candidate_union: bool = True,
) -> tuple[dict[str, float], dict[str, dict[str, int]]]:
    """Strict pipeline F1 per digit type, plus a digit-type confusion matrix.

    Returns ``(metrics, confusion)``. Metric keys are ``<split>/pipe_f1/<TYPE>`` (one per digit type with any
    gold or predicted entity) and ``<split>/pipe_f1_micro``.

    ``confusion[gold_type][pred_type]`` counts gold entities whose offsets match a predicted entity;
    ``confusion[gold_type]["MISSED"]`` counts gold entities with no predicted entity at the same offsets;
    ``confusion["SPURIOUS"][pred_type]`` counts predicted entities with no gold entity at the same offsets.
    Every cell over ``DIGIT_TYPES`` is present, even when zero.
    """
    if len(examples) != len(pred_tags):
        raise ValueError(f"{len(examples)} examples but {len(pred_tags)} predicted tag sequences")

    tp: dict[str, int] = dict.fromkeys(DIGIT_TYPES, 0)
    fp: dict[str, int] = dict.fromkeys(DIGIT_TYPES, 0)
    fn: dict[str, int] = dict.fromkeys(DIGIT_TYPES, 0)
    confusion: dict[str, dict[str, int]] = {
        row: dict.fromkeys((*DIGIT_TYPES, MISSED), 0) for row in (*DIGIT_TYPES, SPURIOUS)
    }

    for ex, tags in zip(examples, pred_tags):
        gold = _digit_entities(ex.text, _model_spans(ex, ex.tags), False)
        pred = _digit_entities(ex.text, _model_spans(ex, tags), candidate_union)

        gold_by_span = {(e.start, e.end): e for e in gold}
        pred_by_span = {(e.start, e.end): e for e in pred}

        for g in gold:
            p = pred_by_span.get((g.start, g.end))
            if p is None:
                confusion[g.type][MISSED] += 1
                fn[g.type] += 1
            else:
                confusion[g.type][p.type] += 1
                if p.type == g.type:
                    tp[g.type] += 1
                else:
                    fn[g.type] += 1
                    fp[p.type] += 1
        for p in pred:
            if (p.start, p.end) not in gold_by_span:
                confusion[SPURIOUS][p.type] += 1
                fp[p.type] += 1

    prefix = f"{split}/"
    metrics: dict[str, float] = {}
    for t in DIGIT_TYPES:
        if tp[t] + fp[t] + fn[t]:
            metrics[f"{prefix}pipe_f1/{t}"] = _f1(tp[t], fp[t], fn[t])
    total_tp, total_fp, total_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    if total_tp + total_fp + total_fn:
        metrics[f"{prefix}pipe_f1_micro"] = _f1(total_tp, total_fp, total_fn)
    return metrics, confusion
