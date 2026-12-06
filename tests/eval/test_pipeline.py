"""Pipeline metrics: rules applied to model spans, strict F1 per digit type, digit-type confusion."""

from __future__ import annotations

from qshield.data.schema import Example, Span
from qshield.eval.pipeline import DIGIT_TYPES, pipeline_metrics
from qshield.labels import ALL_LABELS
from qshield.text.tokenize import make_example, pretokenize, spans_to_bio


def _ex(text: str, spans: list[Span], *, id: str = "p") -> Example:
    return make_example(
        text, spans, id=id, lang="kk", script="latn", source="llm",
        is_synthetic=False, is_augmented=False, annotated_labels=ALL_LABELS,
    )


def _tags_for(ex: Example, spans: list[Span]) -> list[str]:
    return spans_to_bio(pretokenize(ex.text), spans)


IIN_TEXT = "Code 99 06 21 412 497 was issued."
IIN_SPAN = Span(5, 21, "NUM_ID")


def test_pipeline_phone_vs_iin_confusion():
    ex = _ex(IIN_TEXT, [IIN_SPAN])
    assert ex.text[IIN_SPAN.start:IIN_SPAN.end] == "99 06 21 412 497"

    # The model tags the spaced IIN as NUM_ID; the rules retype it to IIN on both sides.
    _metrics, confusion = pipeline_metrics("dev", [ex], [_tags_for(ex, [IIN_SPAN])])
    assert confusion["IIN"]["IIN"] == 1
    assert confusion["IIN"]["MISSED"] == 0

    # The model misses it. Rules alone would catch it, so candidate_union is off here.
    _metrics, confusion = pipeline_metrics(
        "dev", [ex], [["O"] * len(ex.tokens)], candidate_union=False
    )
    assert confusion["IIN"]["MISSED"] == 1
    assert confusion["IIN"]["IIN"] == 0


def test_pipeline_confusion_matrix_covers_digit_types():
    _metrics, confusion = pipeline_metrics("dev", [], [])
    for gold in DIGIT_TYPES:
        assert set(confusion[gold]) >= set(DIGIT_TYPES) | {"MISSED"}
    assert "SPURIOUS" in confusion


def test_pipeline_emits_keys_only_for_nonempty_slices():
    ex = _ex(IIN_TEXT, [IIN_SPAN])
    metrics, _ = pipeline_metrics("dev", [ex], [_tags_for(ex, [IIN_SPAN])])
    assert metrics["dev/pipe_f1/IIN"] == 1.0
    assert metrics["dev/pipe_f1_micro"] == 1.0
    assert "dev/pipe_f1/PHONE" not in metrics


def test_pipeline_empty_text_gives_no_entities():
    ex = _ex("   ", [])
    metrics, confusion = pipeline_metrics("dev", [ex], [[]])
    assert metrics == {}
    assert all(sum(row.values()) == 0 for row in confusion.values())
