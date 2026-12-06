"""Strict entity-level metrics for the NER models.

A predicted span counts as correct only when its start token, end token and label all match a gold span.
Each example is scored only on the labels it annotates (``Example.annotated_labels``): gold and predicted spans
with any other label are ignored.

A slice (split, label, language, script, source, or the Cyrillic subset) with no gold and no predicted spans emits
no key. A slice with gold spans but no predictions has F1 0.0.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from qshield.data.schema import Example, Span
from qshield.labels import ALL_LABELS
from qshield.text.tokenize import Token, bio_to_spans


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def _ratio(num: int, denom: int) -> float:
    return num / denom if denom else 0.0


@dataclass
class _Tally:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    # label -> [tp, fp, fn]
    by_label: dict[str, list[int]] = field(default_factory=dict)

    def add(self, gold: set[Span], pred: set[Span]) -> None:
        for sp in gold & pred:
            self.tp += 1
            self._count(sp.label, 0)
        for sp in pred - gold:
            self.fp += 1
            self._count(sp.label, 1)
        for sp in gold - pred:
            self.fn += 1
            self._count(sp.label, 2)

    def _count(self, label: str, idx: int) -> None:
        self.by_label.setdefault(label, [0, 0, 0])[idx] += 1

    def is_empty(self) -> bool:
        return self.tp + self.fp + self.fn == 0

    def f1(self) -> float:
        return _f1(self.tp, self.fp, self.fn)


def _scored_spans(ex: Example, pred_tags: Sequence[str]) -> tuple[set[Span], set[Span]]:
    """Gold and predicted spans of ``ex`` restricted to its annotated labels."""
    tokens = [Token(text, s, e) for text, (s, e) in zip(ex.tokens, ex.token_offsets)]
    keep = ex.annotated_labels
    gold = {sp for sp in bio_to_spans(tokens, ex.tags) if sp.label in keep}
    pred = {sp for sp in bio_to_spans(tokens, pred_tags) if sp.label in keep}
    return gold, pred


def _is_negative(ex: Example) -> bool:
    """No gold spans, and every model label is annotated, so any predicted span is a false positive."""
    return all(tag == "O" for tag in ex.tags) and ALL_LABELS.issubset(ex.annotated_labels)


def split_metrics(split: str, examples: list[Example], pred_tags: list[list[str]]) -> dict[str, float]:
    """Strict entity metrics for one split. Keys are prefixed with ``<split>/``.

    ``pred_tags[i]`` is the predicted BIO sequence for ``examples[i]``, one tag per token.
    """
    if len(examples) != len(pred_tags):
        raise ValueError(f"{len(examples)} examples but {len(pred_tags)} predicted tag sequences")

    overall = _Tally()
    by_lang: dict[str, _Tally] = {}
    by_script: dict[str, _Tally] = {}
    by_source: dict[str, _Tally] = {}
    cyrl = _Tally()

    negative_tokens = 0
    negative_preds: Counter[str] = Counter()

    for ex, tags in zip(examples, pred_tags):
        gold, pred = _scored_spans(ex, tags)
        overall.add(gold, pred)
        by_lang.setdefault(ex.lang, _Tally()).add(gold, pred)
        by_script.setdefault(f"{ex.lang}-{ex.script}", _Tally()).add(gold, pred)
        by_source.setdefault(ex.source, _Tally()).add(gold, pred)
        if ex.script == "cyrl":
            cyrl.add(gold, pred)
        if _is_negative(ex):
            negative_tokens += len(ex.tokens)
            for sp in pred:
                negative_preds[sp.label] += 1

    p = f"{split}/"
    out: dict[str, float] = {}

    if not overall.is_empty():
        out[f"{p}f1_micro"] = overall.f1()
        out[f"{p}precision_micro"] = _ratio(overall.tp, overall.tp + overall.fp)
        out[f"{p}recall_micro"] = _ratio(overall.tp, overall.tp + overall.fn)

    gold_labels = [label for label, (tp, _fp, fn) in overall.by_label.items() if tp + fn > 0]
    if gold_labels:
        out[f"{p}f1_macro"] = sum(_f1(*overall.by_label[label]) for label in gold_labels) / len(gold_labels)

    for label in sorted(overall.by_label):
        out[f"{p}f1/{label}"] = _f1(*overall.by_label[label])

    for name, tally in (("lang", by_lang), ("script", by_script), ("source", by_source)):
        for key in sorted(tally):
            if not tally[key].is_empty():
                out[f"{p}f1_{name}/{key}"] = tally[key].f1()

    if not cyrl.is_empty():
        out[f"{p}f1_cyrl"] = cyrl.f1()

    if negative_tokens:
        out[f"{p}fp_per_1k"] = 1000 * sum(negative_preds.values()) / negative_tokens
        for label in sorted(negative_preds):
            out[f"{p}fp_per_1k/{label}"] = 1000 * negative_preds[label] / negative_tokens

    return out
