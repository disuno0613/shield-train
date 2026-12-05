"""Few-NERD loader over ``raw_dir/<split>.txt`` ("token<TAB>coarse-fine" or "token<TAB>O").

Few-NERD uses IO tags, so adjacent tokens with the same coarse type are one
span. Those are converted to BIO before mapping, which means two adjacent
entities of the same coarse type cannot be told apart in this format.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from qshield.data.schema import Example
from qshield.data.sources.common import LoadStats, read_column_sentences, tagged_tokens_to_example

MAPPING: dict[str, str | None] = {"person": "PERSON", "organization": "ORG"}


def _io_to_bio(raw_tags: list[str]) -> list[str]:
    bio: list[str] = []
    prev: str | None = None
    for raw in raw_tags:
        if raw == "O":
            bio.append("O")
            prev = None
            continue
        coarse = raw.split("-", 1)[0]
        bio.append(("I-" if coarse == prev else "B-") + coarse)
        prev = coarse
    return bio


def load_fewnerd(
    raw_dir: str | Path, split: str, *, stats: LoadStats | None = None
) -> Iterator[Example]:
    path = Path(raw_dir) / f"{split}.txt"
    for index, (tokens, raw_tags) in enumerate(read_column_sentences(path, sep="\t")):
        ex = tagged_tokens_to_example(
            tokens,
            _io_to_bio(raw_tags),
            MAPPING,
            source="fewnerd",
            lang="en",
            script="latn",
            id=f"fewnerd-{split}-{index}",
        )
        if ex is None:
            if stats is not None:
                stats.skipped += 1
            continue
        if stats is not None:
            stats.kept += 1
        yield ex
