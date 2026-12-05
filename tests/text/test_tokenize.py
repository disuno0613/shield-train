import pytest

from qshield.data.schema import Span
from qshield.text.tokenize import (
    SpanAlignmentError,
    bio_to_spans,
    make_example,
    pretokenize,
    spans_to_bio,
)


def test_digits_and_punct_split():
    toks = pretokenize("ИИН:990621412497, тел +7(701)123-45-67")
    assert [t.text for t in toks] == [
        "ИИН", ":", "990621412497", ",", "тел", "+", "7", "(", "701", ")", "123", "-", "45", "-", "67",
    ]


def test_offsets_exact_with_nbsp():
    text = "99 06 21"
    toks = pretokenize(text)
    assert [(t.start, t.end) for t in toks] == [(0, 2), (3, 5), (6, 8)]
    assert all(text[t.start:t.end] == t.text for t in toks)


def test_empty_and_whitespace():
    assert pretokenize("") == []
    assert pretokenize(" \n\t ") == []


def test_long_text():
    assert len(pretokenize("Ali Bek " * 500)) == 1000


def test_bio_roundtrip():
    text = "мен Aidar Nurlanov, ТОО Альфа"
    spans = [Span(4, 18, "PERSON"), Span(20, 29, "ORG")]
    toks = pretokenize(text)
    tags = spans_to_bio(toks, spans)
    assert tags == ["O", "B-PERSON", "I-PERSON", "O", "B-ORG", "I-ORG"]
    assert bio_to_spans(toks, tags) == spans


def test_misaligned_span_raises():
    with pytest.raises(SpanAlignmentError):
        spans_to_bio(pretokenize("Almaty"), [Span(0, 3, "ORG")])


def test_bio_orphan_i_tag_treated_as_begin():
    text = "Aidar Nurlanov"
    toks = pretokenize(text)
    assert bio_to_spans(toks, ["I-PERSON", "I-PERSON"]) == [Span(0, 14, "PERSON")]


def test_bio_label_change_starts_new_span():
    toks = pretokenize("Aidar Nurlanov")
    assert bio_to_spans(toks, ["B-PERSON", "I-ORG"]) == [
        Span(0, 5, "PERSON"),
        Span(6, 14, "ORG"),
    ]


def test_combining_mark_is_own_token_with_exact_offsets():
    text = "ét"  # e + combining acute + t
    toks = pretokenize(text)
    assert [t.text for t in toks] == ["e", "́", "t"]
    assert all(text[t.start:t.end] == t.text for t in toks)


def test_empty_text_make_example():
    ex = make_example("", [], id="e0", lang="kk", script="latn", source="synthetic",
                      is_synthetic=True, is_augmented=False, annotated_labels=frozenset())
    assert ex.tokens == [] and ex.tags == [] and ex.spans == []


def test_make_example_fills_fields():
    text = "Aidar Nurlanov lives in Almaty"
    ex = make_example(
        text,
        [Span(0, 14, "PERSON")],
        id="e1",
        lang="en",
        script="latn",
        source="synthetic",
        is_synthetic=True,
        is_augmented=False,
        annotated_labels=frozenset({"PERSON"}),
    )
    assert ex.id == "e1"
    assert ex.text == text
    assert ex.tokens == ["Aidar", "Nurlanov", "lives", "in", "Almaty"]
    assert ex.token_offsets[0] == (0, 5) and ex.token_offsets[-1] == (24, 30)
    assert ex.tags == ["B-PERSON", "I-PERSON", "O", "O", "O"]
    assert ex.spans == [Span(0, 14, "PERSON")]
    assert ex.annotated_labels == frozenset({"PERSON"})
    assert ex.is_hard_negative is False


def test_whitespace_edge_span_is_trimmed():
    assert spans_to_bio(pretokenize("Aidar Nurlanov "), [Span(0, 15, "PERSON")]) == [
        "B-PERSON",
        "I-PERSON",
    ]
    assert spans_to_bio(pretokenize(" Aidar Nurlanov"), [Span(0, 15, "PERSON")]) == [
        "B-PERSON",
        "I-PERSON",
    ]


def test_all_whitespace_span_raises():
    with pytest.raises(SpanAlignmentError):
        spans_to_bio(pretokenize("a  b"), [Span(1, 3, "ORG")])


def test_overlapping_spans_raise():
    toks = pretokenize("Aidar Nurlanov Almaty")
    with pytest.raises(SpanAlignmentError):
        spans_to_bio(toks, [Span(0, 14, "PERSON"), Span(6, 14, "ORG")])


def test_bio_length_mismatch_raises():
    toks = pretokenize("Aidar Nurlanov")
    with pytest.raises(ValueError):
        bio_to_spans(toks, ["B-PERSON"])


def test_make_example_sorts_spans():
    ex = make_example(
        "Aidar Nurlanov lives in Almaty",
        [Span(24, 30, "ADDRESS"), Span(0, 14, "PERSON")],
        id="e2",
        lang="en",
        script="latn",
        source="synthetic",
        is_synthetic=True,
        is_augmented=False,
        annotated_labels=frozenset({"PERSON", "ADDRESS"}),
    )
    assert ex.spans == [Span(0, 14, "PERSON"), Span(24, 30, "ADDRESS")]
    assert ex.tags[0] == "B-PERSON" and ex.tags[-1] == "B-ADDRESS"


def test_make_example_stores_canonical_spans():
    ex = make_example(
        "  Ali works",
        [Span(0, 5, "PERSON")],
        id="e3",
        lang="en",
        script="latn",
        source="synthetic",
        is_synthetic=True,
        is_augmented=False,
        annotated_labels=frozenset({"PERSON"}),
    )
    assert ex.spans == [Span(2, 5, "PERSON")]
    assert ex.tags == ["B-PERSON", "O"]
