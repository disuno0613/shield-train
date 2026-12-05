"""Label vocabulary shared by the dataset builder, rules and model training."""

MODEL_LABELS: tuple[str, ...] = (
    "PERSON",
    "ORG",
    "ADDRESS",
    "DATE",
    "FINANCIAL_FIGURE",
    "CONTRACT_ID",
    "PROJECT",
    "NUM_ID",
)

BIO_TAGS: tuple[str, ...] = ("O",) + tuple(
    f"{prefix}-{label}" for label in MODEL_LABELS for prefix in ("B", "I")
)

TAG2ID: dict[str, int] = {tag: i for i, tag in enumerate(BIO_TAGS)}
ID2TAG: dict[int, str] = {i: tag for i, tag in enumerate(BIO_TAGS)}

RULE_TYPES: tuple[str, ...] = (
    "IIN",
    "PHONE",
    "IBAN",
    "BANK_ACCOUNT",
    "CARD",
    "DOC_NUMBER",
    "EMAIL",
    "NUM_ID",
)

ALL_LABELS: frozenset[str] = frozenset(MODEL_LABELS)

# Labels each upstream source is known to annotate. Anything outside this set
# is "unannotated" for that source and must not be treated as an O tag.
SOURCE_ANNOTATED: dict[str, frozenset[str]] = {
    "kaznerd": frozenset({"PERSON", "ORG", "DATE", "FINANCIAL_FIGURE", "NUM_ID"}),
    "nerel": frozenset({"PERSON", "ORG", "DATE", "FINANCIAL_FIGURE"}),
    "collection3": frozenset({"PERSON", "ORG"}),
    "conll2003": frozenset({"PERSON", "ORG"}),
    "fewnerd": frozenset({"PERSON", "ORG"}),
    "synthetic": ALL_LABELS,
    "llm": ALL_LABELS,
}
