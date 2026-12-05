"""Example record schema and JSONL persistence."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Span:
    """A labelled character span. ``start`` is inclusive, ``end`` exclusive."""

    start: int
    end: int
    label: str


@dataclass
class Example:
    id: str
    text: str
    tokens: list[str]
    token_offsets: list[tuple[int, int]]
    tags: list[str]
    spans: list[Span]
    lang: str  # "kk" | "ru" | "en" | "mixed"
    script: str  # "cyrl" | "latn" | "mixed"
    source: str
    is_synthetic: bool
    is_augmented: bool
    annotated_labels: frozenset[str]
    is_hard_negative: bool = field(default=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "tokens": list(self.tokens),
            "token_offsets": [[s, e] for s, e in self.token_offsets],
            "tags": list(self.tags),
            "spans": [{"start": sp.start, "end": sp.end, "label": sp.label} for sp in self.spans],
            "lang": self.lang,
            "script": self.script,
            "source": self.source,
            "is_synthetic": self.is_synthetic,
            "is_augmented": self.is_augmented,
            "annotated_labels": sorted(self.annotated_labels),
            "is_hard_negative": self.is_hard_negative,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Example:
        return cls(
            id=d["id"],
            text=d["text"],
            tokens=list(d["tokens"]),
            token_offsets=[(int(s), int(e)) for s, e in d["token_offsets"]],
            tags=list(d["tags"]),
            spans=[Span(sp["start"], sp["end"], sp["label"]) for sp in d["spans"]],
            lang=d["lang"],
            script=d["script"],
            source=d["source"],
            is_synthetic=bool(d["is_synthetic"]),
            is_augmented=bool(d["is_augmented"]),
            annotated_labels=frozenset(d["annotated_labels"]),
            is_hard_negative=bool(d.get("is_hard_negative", False)),
        )


def write_jsonl(path: str | Path, examples: list[Example] | Iterator[Example]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_json(), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> Iterator[Example]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield Example.from_json(json.loads(line))


def text_hash(text: str) -> str:
    """SHA-1 of the NFKC-lowercased text with whitespace runs collapsed to one space."""
    normalised = " ".join(unicodedata.normalize("NFKC", text).lower().split())
    return hashlib.sha1(normalised.encode("utf-8")).hexdigest()
