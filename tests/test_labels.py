from qshield.labels import (
    ALL_LABELS,
    BIO_TAGS,
    ID2TAG,
    MODEL_LABELS,
    RULE_TYPES,
    SOURCE_ANNOTATED,
    TAG2ID,
)


def test_labels_exact():
    assert MODEL_LABELS == ("PERSON", "ORG", "ADDRESS", "DATE", "FINANCIAL_FIGURE", "CONTRACT_ID", "PROJECT", "NUM_ID")
    assert "MONEY" not in MODEL_LABELS
    assert len(BIO_TAGS) == 17 and BIO_TAGS[0] == "O"
    assert ID2TAG[TAG2ID["B-ORG"]] == "B-ORG"


def test_bio_tags_and_maps_consistent():
    assert len(set(BIO_TAGS)) == len(BIO_TAGS)
    assert TAG2ID == {tag: i for i, tag in enumerate(BIO_TAGS)}
    assert ID2TAG == {i: tag for i, tag in enumerate(BIO_TAGS)}


def test_all_labels_matches_model_labels():
    assert ALL_LABELS == frozenset(MODEL_LABELS)


def test_rule_types_exact():
    assert RULE_TYPES == ("IIN", "PHONE", "IBAN", "BANK_ACCOUNT", "CARD", "DOC_NUMBER", "EMAIL", "NUM_ID")


def test_source_annotated_subset():
    for labs in SOURCE_ANNOTATED.values():
        assert labs <= ALL_LABELS
    assert SOURCE_ANNOTATED["kaznerd"] == {"PERSON", "ORG", "DATE", "FINANCIAL_FIGURE", "NUM_ID"}
    assert SOURCE_ANNOTATED["synthetic"] == ALL_LABELS
    assert SOURCE_ANNOTATED["llm"] == ALL_LABELS
