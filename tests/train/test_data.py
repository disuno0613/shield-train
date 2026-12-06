"""Dataset split discovery, loading and partial-label allowed tags."""

import re

import pytest

from qshield.data.schema import Span
from qshield.labels import ALL_LABELS
from qshield.text.tokenize import make_example
from qshield.train.data import allowed_tags, list_splits, load_split

UNANNOTATED_CONLL_TAGS = {
    "O",
    "B-ADDRESS", "I-ADDRESS",
    "B-DATE", "I-DATE",
    "B-FINANCIAL_FIGURE", "I-FINANCIAL_FIGURE",
    "B-CONTRACT_ID", "I-CONTRACT_ID",
    "B-PROJECT", "I-PROJECT",
    "B-NUM_ID", "I-NUM_ID",
}


def test_allowed_tags_full_annotation():
    ex = make_example(
        "Ali Ros ok",
        [Span(0, 7, "PERSON")],
        id="t1", lang="en", script="latn", source="llm",
        is_synthetic=False, is_augmented=False, annotated_labels=ALL_LABELS,
    )
    assert ex.tags == ["B-PERSON", "I-PERSON", "O"]
    assert allowed_tags(ex) == [{"B-PERSON"}, {"I-PERSON"}, {"O"}]


def test_allowed_tags_partial(tiny_dataset):
    ex = next(e for e in load_split(tiny_dataset, "test_conll2003") if e.text.startswith("Reuters"))
    allowed = allowed_tags(ex)
    assert len(allowed) == len(ex.tokens)

    o_index = ex.tokens.index("reported")
    assert ex.tags[o_index] == "O"
    assert allowed[o_index] == UNANNOTATED_CONLL_TAGS
    assert len(allowed[o_index]) == 13

    assert ex.tags[0] == "B-ORG"
    assert allowed[0] == {"B-ORG"}


def test_list_splits_order(tiny_dataset):
    assert list_splits(tiny_dataset) == ["train", "dev", "test_conll2003", "test_realistic"]


def test_load_split_missing(tiny_dataset):
    missing = tiny_dataset / "test_kk_latn.jsonl"
    with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
        load_split(tiny_dataset, "test_kk_latn")


def test_load_split_returns_examples(tiny_dataset):
    examples = load_split(tiny_dataset, "dev")
    assert len(examples) == 6
    assert all(e.tokens and len(e.tokens) == len(e.tags) for e in examples)
