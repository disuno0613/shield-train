"""Strict entity metrics: per-example label masking, slices and fp_per_1k."""

from __future__ import annotations

import math

import pytest
from seqeval.metrics import f1_score
from seqeval.scheme import IOB2

from qshield.data.schema import Example, Span
from qshield.eval.metrics import split_metrics
from qshield.labels import ALL_LABELS
from qshield.text.tokenize import make_example, pretokenize, spans_to_bio
from qshield.train.data import load_split


def _sp(text: str, sub: str, label: str) -> Span:
    start = text.index(sub)
    return Span(start, start + len(sub), label)


def _ex(text: str, spans: list[Span], *, id: str = "x", lang: str = "kk", script: str = "cyrl",
        source: str = "llm", annotated: frozenset[str] = ALL_LABELS) -> Example:
    return make_example(
        text, spans, id=id, lang=lang, script=script, source=source,
        is_synthetic=False, is_augmented=False, annotated_labels=annotated,
    )


def _pred(ex: Example, spans: list[Span]) -> list[str]:
    return spans_to_bio(pretokenize(ex.text), spans)


def test_strict_match():
    # One exact match and one span with the right label but a wrong end token.
    exact = _ex("Ali Khan works here.", [_sp("Ali Khan works here.", "Ali Khan", "PERSON")], id="a")
    short = _ex("Ali Khan works here.", [_sp("Ali Khan works here.", "Ali Khan", "PERSON")], id="b")
    preds = [
        _pred(exact, [_sp(exact.text, "Ali Khan", "PERSON")]),
        _pred(short, [_sp(short.text, "Ali", "PERSON")]),
    ]
    m = split_metrics("test", [exact, short], preds)
    # TP=1 (exact), FP=1 and FN=1 (wrong end counts as both).
    assert m["test/precision_micro"] == pytest.approx(0.5)
    assert m["test/recall_micro"] == pytest.approx(0.5)
    assert m["test/f1_micro"] == pytest.approx(0.5)


def test_unannotated_labels_ignored():
    text = "Reuters said Monday in London."
    gold = _ex(text, [_sp(text, "Reuters", "ORG")], lang="en", script="latn",
               source="conll2003", annotated=frozenset({"PERSON", "ORG"}))
    base = split_metrics("test", [gold], [_pred(gold, [_sp(text, "Reuters", "ORG")])])
    with_date = split_metrics(
        "test", [gold],
        [_pred(gold, [_sp(text, "Reuters", "ORG"), _sp(text, "Monday", "DATE")])],
    )
    # DATE is not annotated for conll2003, so the spurious DATE span is not scored.
    assert with_date["test/precision_micro"] == pytest.approx(1.0)
    assert with_date["test/precision_micro"] == base["test/precision_micro"]
    assert "test/f1/DATE" not in with_date


def test_matches_seqeval_when_fully_annotated(tiny_dataset):
    examples = [e for e in load_split(tiny_dataset, "train") if e.source == "llm"]
    assert examples

    preds: list[list[str]] = []
    for i, ex in enumerate(examples):
        tokens = pretokenize(ex.text)
        kept: list[Span] = []
        for k, sp in enumerate(ex.spans):
            if (i + k) % 3 == 0:
                continue  # miss
            inside = [t for t in tokens if t.start >= sp.start and t.end <= sp.end]
            if (i + k) % 3 == 1 and len(inside) > 1:
                kept.append(Span(sp.start, inside[-2].end, sp.label))  # wrong end
                continue
            kept.append(sp)
        if i % 2 == 0:
            covered = {j for j, t in enumerate(tokens) if any(s.start <= t.start < s.end for s in kept)}
            free = next((j for j, tag in enumerate(ex.tags) if tag == "O" and j not in covered), None)
            if free is not None:
                kept.append(Span(tokens[free].start, tokens[free].end, "DATE"))  # false positive
        preds.append(spans_to_bio(tokens, kept))

    expected = f1_score([ex.tags for ex in examples], preds, mode="strict", scheme=IOB2)
    m = split_metrics("dev", examples, preds)
    assert m["dev/f1_micro"] == pytest.approx(expected, abs=1e-9)


def test_empty_slice_omitted():
    t1 = "Ortas LLP hired Dana Lee."
    t2 = "Meet at 5 Abai Street."
    ex1 = _ex(t1, [_sp(t1, "Ortas LLP", "ORG"), _sp(t1, "Dana Lee", "PERSON")], id="1", lang="en", script="latn")
    ex2 = _ex(t2, [_sp(t2, "5 Abai Street", "ADDRESS")], id="2", lang="en", script="latn")
    preds = [
        _pred(ex1, [_sp(t1, "Ortas LLP", "ORG"), _sp(t1, "Dana Lee", "PERSON")]),
        _pred(ex2, []),
    ]
    m = split_metrics("test", [ex1, ex2], preds)

    assert "test/f1/PROJECT" not in m
    assert "test/f1/DATE" not in m
    assert "test/f1_lang/ru" not in m
    assert "test/f1_script/kk-cyrl" not in m
    assert m["test/f1/ORG"] == 1.0
    assert m["test/f1/ADDRESS"] == 0.0
    assert all(isinstance(v, float) and math.isfinite(v) for v in m.values())


def test_fp_per_1k():
    text = " ".join(["word"] * 400)  # 400 tokens
    negative = _ex(text, [], id="neg", lang="en", script="latn", source="llm")
    spurious = [
        Span(text.index("word"), text.index("word") + 4, "DATE"),
        Span(text.index("word", 10 * 5), text.index("word", 10 * 5) + 4, "PERSON"),
    ]
    # A positive example with fewer tokens must not enter the denominator.
    positive_text = "Ali Khan works."
    positive = _ex(positive_text, [_sp(positive_text, "Ali Khan", "PERSON")], id="pos", lang="en", script="latn")

    m = split_metrics("test", [negative, positive], [_pred(negative, spurious), _pred(positive, [_sp(positive_text, "Ali Khan", "PERSON")])])
    assert m["test/fp_per_1k"] == pytest.approx(5.0)
    assert m["test/fp_per_1k/DATE"] == pytest.approx(2.5)
    assert m["test/fp_per_1k/PERSON"] == pytest.approx(2.5)
    assert "test/fp_per_1k/ORG" not in m


def test_f1_cyrl_masks_to_cyrl_examples():
    kk_cyrl = _ex("Ержан Тоқтаров кездесті.", [_sp("Ержан Тоқтаров кездесті.", "Ержан Тоқтаров", "PERSON")],
                  id="a", lang="kk", script="cyrl")
    ru_cyrl = _ex("Иван Петров работает.", [_sp("Иван Петров работает.", "Иван Петров", "PERSON")],
                  id="b", lang="ru", script="cyrl")
    kk_latn = _ex("Aigul Serikqyzy works.", [_sp("Aigul Serikqyzy works.", "Aigul Serikqyzy", "PERSON")],
                  id="c", lang="kk", script="latn")
    preds = [
        _pred(kk_cyrl, [_sp(kk_cyrl.text, "Ержан Тоқтаров", "PERSON")]),
        _pred(ru_cyrl, []),
        _pred(kk_latn, []),
    ]
    m = split_metrics("test", [kk_cyrl, ru_cyrl, kk_latn], preds)
    # Cyrillic slice: TP=1 (kk), FN=1 (ru): F1 = 2/3. The latn miss is excluded.
    assert m["test/f1_cyrl"] == pytest.approx(2 / 3)
    # Whole split: TP=1, FN=2 gives 0.5, so the slice really was filtered.
    assert m["test/f1_micro"] == pytest.approx(0.5)
    assert m["test/f1_script/kk-latn"] == 0.0


def test_f1_cyrl_omitted_without_cyrl_examples():
    text = "Aigul Serikqyzy works."
    latn = _ex(text, [_sp(text, "Aigul Serikqyzy", "PERSON")], id="c", lang="kk", script="latn")
    m = split_metrics("test", [latn], [_pred(latn, [_sp(text, "Aigul Serikqyzy", "PERSON")])])
    assert "test/f1_cyrl" not in m
