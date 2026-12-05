from pathlib import Path

import pytest

from qshield.data.schema import Span
from qshield.data.sources.collection3 import load_collection3
from qshield.data.sources.common import LoadStats, detokenize, tagged_tokens_to_example
from qshield.data.sources.conll2003 import load_conll2003
from qshield.data.sources.fewnerd import load_fewnerd

RAW = Path(__file__).resolve().parents[2] / "fixtures" / "raw"


@pytest.fixture
def fixture_conll() -> Path:
    return RAW / "conll2003"


@pytest.fixture
def fixture_c3() -> Path:
    return RAW / "collection3"


@pytest.fixture
def fixture_fewnerd() -> Path:
    return RAW / "fewnerd"


def test_detokenize():
    assert detokenize(["Hello", ",", "Ali", "(", "KZ", ")", "."])[0] == "Hello, Ali (KZ)."


def test_detokenize_offsets_index_original_text():
    text, offsets = detokenize(["Ali", "(", "KZ", ")", "."])
    assert text == "Ali (KZ)."
    assert [text[s:e] for s, e in offsets] == ["Ali", "(", "KZ", ")", "."]


def test_detokenize_quotes():
    assert detokenize(["Ali", "said", '"', "hi", '"', "."])[0] == 'Ali said "hi".'


def test_detokenize_empty():
    assert detokenize([]) == ("", [])


def test_conll_mapping(fixture_conll):
    ex = next(load_conll2003(fixture_conll, "train"))
    assert {s.label for s in ex.spans} <= {"PERSON", "ORG"} and ex.annotated_labels == frozenset(
        {"PERSON", "ORG"}
    )


def test_conll_example_fields(fixture_conll):
    examples = list(load_conll2003(fixture_conll, "train"))
    assert len(examples) == 5
    first = examples[0]
    assert first.id == "conll2003-train-0"
    assert first.lang == "en"
    assert first.script == "latn"
    assert first.source == "conll2003"
    assert first.is_synthetic is False
    assert first.is_augmented is False
    assert [(first.text[s.start : s.end], s.label) for s in first.spans] == [
        ("Tarvan Mirel", "PERSON"),
        ("Orbita Corp", "ORG"),
    ]


def test_conll_missing_split_raises(fixture_conll):
    with pytest.raises(FileNotFoundError):
        list(load_conll2003(fixture_conll, "validation"))


def test_collection3_loc_dropped(fixture_c3):
    assert all(s.label != "LOC" for ex in load_collection3(fixture_c3, "train") for s in ex.spans)


def test_collection3_person_org_kept(fixture_c3):
    examples = list(load_collection3(fixture_c3, "train"))
    assert len(examples) >= 4
    labels = {s.label for ex in examples for s in ex.spans}
    assert {"PERSON", "ORG"} <= labels
    for ex in examples:
        assert ex.lang == "ru"
        assert ex.script == "cyrl"
        assert ex.annotated_labels == frozenset({"PERSON", "ORG"})


def test_fewnerd_io_merge(tmp_path):
    (tmp_path / "train.txt").write_text(
        "Ali\tperson-other\nBek\tperson-other\nworks\tO\nat\tO\nKaspi\torganization-company\n\n",
        encoding="utf-8",
    )
    ex = next(load_fewnerd(tmp_path, "train"))
    assert [(ex.text[s.start : s.end], s.label) for s in ex.spans] == [
        ("Ali Bek", "PERSON"),
        ("Kaspi", "ORG"),
    ]


def test_fewnerd_adjacent_coarse_types_are_separate_spans(tmp_path):
    (tmp_path / "train.txt").write_text(
        "Ali\tperson-other\nKaspi\torganization-company\n\n", encoding="utf-8"
    )
    ex = next(load_fewnerd(tmp_path, "train"))
    assert [(ex.text[s.start : s.end], s.label) for s in ex.spans] == [
        ("Ali", "PERSON"),
        ("Kaspi", "ORG"),
    ]


def test_fewnerd_fixture(fixture_fewnerd):
    examples = list(load_fewnerd(fixture_fewnerd, "train"))
    assert len(examples) == 3
    assert examples[0].id == "fewnerd-train-0"
    assert examples[0].lang == "en"
    assert examples[0].script == "latn"
    assert all(s.label != "LOC" for ex in examples for s in ex.spans)


def test_skipped_examples_are_counted(tmp_path):
    # Second sentence is a single whitespace token: its only span is whitespace,
    # so it cannot survive the round trip and must be skipped and counted.
    (tmp_path / "train.txt").write_text(
        "Ali\tperson-other\n\n \tperson-other\n\n", encoding="utf-8"
    )
    stats = LoadStats()
    examples = list(load_fewnerd(tmp_path, "train", stats=stats))
    assert [ex.text for ex in examples] == ["Ali"]
    assert stats.kept == 1
    assert stats.skipped == 1


def test_tagged_tokens_whitespace_span_returns_none():
    assert (
        tagged_tokens_to_example(
            [" "],
            ["B-PER"],
            {"PER": "PERSON"},
            source="conll2003",
            lang="en",
            script="latn",
            id="x",
        )
        is None
    )


def test_leading_whitespace_token_gives_canonical_span():
    ex = tagged_tokens_to_example(
        [" ", "Ali", "works"],
        ["O", "B-PER", "O"],
        {"PER": "PERSON"},
        source="conll2003",
        lang="en",
        script="latn",
        id="x",
    )
    assert ex is not None
    assert ex.spans == [Span(2, 5, "PERSON")]
    assert ex.text[2:5] == "Ali"


def test_trailing_whitespace_token_in_entity_is_trimmed():
    ex = tagged_tokens_to_example(
        ["Ali", " "],
        ["B-PER", "I-PER"],
        {"PER": "PERSON"},
        source="conll2003",
        lang="en",
        script="latn",
        id="x",
    )
    assert ex is not None
    assert ex.spans == [Span(0, 3, "PERSON")]


def test_round_trip_mismatch_returns_none(monkeypatch):
    import qshield.data.sources.common as common

    real_make_example = common.make_example

    def lossy_make_example(text, spans, **meta):
        ex = real_make_example(text, spans, **meta)
        ex.spans = []  # simulate a span lost in the round trip
        return ex

    monkeypatch.setattr(common, "make_example", lossy_make_example)
    assert (
        tagged_tokens_to_example(
            ["Ali", "works"],
            ["B-PER", "O"],
            {"PER": "PERSON"},
            source="conll2003",
            lang="en",
            script="latn",
            id="x",
        )
        is None
    )
