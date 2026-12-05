"""Collection3 loader over ``raw_dir/<split>.txt`` (CoNLL lines "token TAG")."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from qshield.data.schema import Example
from qshield.data.sources.common import LoadStats, read_column_sentences, tagged_tokens_to_example

MAPPING: dict[str, str | None] = {"PER": "PERSON", "ORG": "ORG", "LOC": None}


def load_collection3(
    raw_dir: str | Path, split: str, *, stats: LoadStats | None = None
) -> Iterator[Example]:
    path = Path(raw_dir) / f"{split}.txt"
    for index, (tokens, tags) in enumerate(read_column_sentences(path, sep=None)):
        ex = tagged_tokens_to_example(
            tokens,
            tags,
            MAPPING,
            source="collection3",
            lang="ru",
            script="cyrl",
            id=f"collection3-{split}-{index}",
        )
        if ex is None:
            if stats is not None:
                stats.skipped += 1
            continue
        if stats is not None:
            stats.kept += 1
        yield ex
