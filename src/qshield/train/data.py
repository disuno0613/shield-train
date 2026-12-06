"""Dataset split discovery and partial-label allowed tags.

Splits are the ``<split>.jsonl`` files that ``qshield.data.build`` writes.
"""

from __future__ import annotations

from pathlib import Path

from qshield.data.schema import Example, read_jsonl
from qshield.labels import BIO_TAGS, MODEL_LABELS

_LEADING_SPLITS = ("train", "dev")
_BIO_TAG_SET = frozenset(BIO_TAGS)


def list_splits(root: Path) -> list[str]:
    """Split names found under ``root``. ``train`` and ``dev`` come first, the rest sorted."""
    names = sorted(p.stem for p in Path(root).glob("*.jsonl"))
    leading = [name for name in _LEADING_SPLITS if name in names]
    return leading + [name for name in names if name not in _LEADING_SPLITS]


def load_split(root: Path, split: str) -> list[Example]:
    """Read ``<root>/<split>.jsonl``. Raises ``FileNotFoundError`` naming the path if it is missing."""
    path = Path(root) / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"split {split!r} not found at {path}")
    return list(read_jsonl(path))


def allowed_tags(ex: Example) -> list[frozenset[str]]:
    """Per-token allowed tag sets for partial-label training (spec 7.1).

    A gold ``B-X``/``I-X`` token allows only its gold tag. A gold ``O`` token allows ``O`` plus
    ``B-Y``/``I-Y`` for every label Y that the example does not annotate.
    """
    unannotated = [label for label in MODEL_LABELS if label not in ex.annotated_labels]
    o_allowed = frozenset({"O"} | {f"{prefix}-{label}" for label in unannotated for prefix in ("B", "I")})

    allowed: list[frozenset[str]] = []
    for tag in ex.tags:
        if tag == "O":
            allowed.append(o_allowed)
        elif tag in _BIO_TAG_SET:
            allowed.append(frozenset({tag}))
        else:
            raise ValueError(f"unknown tag {tag!r} in example {ex.id!r}")
    return allowed
