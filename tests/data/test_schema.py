from qshield.data.schema import Example, Span, read_jsonl, text_hash, write_jsonl
from qshield.labels import ALL_LABELS


def _example() -> Example:
    return Example(
        id="x1",
        text="Ali",
        tokens=["Ali"],
        token_offsets=[(0, 3)],
        tags=["B-PERSON"],
        spans=[Span(0, 3, "PERSON")],
        lang="kk",
        script="latn",
        source="synthetic",
        is_synthetic=True,
        is_augmented=False,
        annotated_labels=ALL_LABELS,
    )


def test_jsonl_roundtrip(tmp_path):
    ex = _example()
    write_jsonl(tmp_path / "a.jsonl", [ex])
    assert list(read_jsonl(tmp_path / "a.jsonl")) == [ex]


def test_json_roundtrip_preserves_types():
    ex = _example()
    d = ex.to_json()
    assert isinstance(d["annotated_labels"], list)
    back = Example.from_json(d)
    assert back == ex
    assert back.token_offsets == [(0, 3)]
    assert isinstance(back.annotated_labels, frozenset)
    assert back.spans == [Span(0, 3, "PERSON")]
    assert back.is_hard_negative is False


def test_span_is_frozen():
    import dataclasses

    import pytest

    s = Span(0, 1, "ORG")
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.start = 2  # type: ignore[misc]


def test_text_hash_normalises():
    assert text_hash("Ali  Bek") == text_hash("ali bek")
    assert text_hash("Ali\tBek\n") == text_hash("ali bek")


def test_text_hash_differs_for_different_text():
    assert text_hash("Ali Bek") != text_hash("Ali Beka")
