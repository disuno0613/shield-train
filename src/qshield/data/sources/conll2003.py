"""CoNLL-2003 loader over the Hub parquet conversion (``raw_dir/<split>/*.parquet``)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq

from qshield.data.schema import Example
from qshield.data.sources.common import LoadStats, tagged_tokens_to_example

CONLL_TAGS: tuple[str, ...] = (
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
    "B-MISC",
    "I-MISC",
)

MAPPING: dict[str, str | None] = {"PER": "PERSON", "ORG": "ORG", "LOC": None, "MISC": None}


def load_conll2003(
    raw_dir: str | Path, split: str, *, stats: LoadStats | None = None
) -> Iterator[Example]:
    files = sorted((Path(raw_dir) / split).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files for split {split!r} under {raw_dir}")
    index = 0
    for path in files:
        table = pq.read_table(path, columns=["tokens", "ner_tags"])
        for tokens, ner_tags in zip(
            table.column("tokens").to_pylist(), table.column("ner_tags").to_pylist()
        ):
            tags = [CONLL_TAGS[i] for i in ner_tags]
            ex = tagged_tokens_to_example(
                tokens,
                tags,
                MAPPING,
                source="conll2003",
                lang="en",
                script="latn",
                id=f"conll2003-{split}-{index}",
            )
            index += 1
            if ex is None:
                if stats is not None:
                    stats.skipped += 1
                continue
            if stats is not None:
                stats.kept += 1
            yield ex
