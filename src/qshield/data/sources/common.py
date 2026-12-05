"""Helpers shared by the source loaders: detokenisation, BIO mapping, file reading."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from qshield.data.schema import Example, Span
from qshield.labels import SOURCE_ANNOTATED
from qshield.text.tokenize import SpanAlignmentError, make_example

# No space before these tokens, and none after the openers.
_CLOSERS = frozenset({",", ".", ";", ":", "!", "?", ")", "]", "”", "»"})
_OPENERS = frozenset({"(", "[", "“", "«"})


@dataclass
class LoadStats:
    kept: int = 0
    skipped: int = 0


def detokenize(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Join tokens with spaces, attaching closing punctuation and quotes to the left
    and opening brackets and quotes to the right.

    Returns the text and the ``(start, end)`` offset of each token within it.
    A straight double quote alternates between opener and closer.
    """
    pieces: list[str] = []
    offsets: list[tuple[int, int]] = []
    pos = 0
    attach_next = False  # previous token was an opener
    open_quote = False
    for i, tok in enumerate(tokens):
        if tok == '"':
            is_closer = open_quote
            open_quote = not open_quote
        else:
            is_closer = tok in _CLOSERS
        is_opener = tok in _OPENERS or (tok == '"' and not is_closer)
        if i > 0 and not is_closer and not attach_next:
            pieces.append(" ")
            pos += 1
        pieces.append(tok)
        offsets.append((pos, pos + len(tok)))
        pos += len(tok)
        attach_next = is_opener
    return "".join(pieces), offsets


def tagged_tokens_to_example(
    tokens: list[str],
    tags: list[str],
    mapping: Mapping[str, str | None],
    *,
    source: str,
    lang: str,
    script: str,
    id: str,
) -> Example | None:
    """Map source BIO tags through ``mapping`` and build an Example.

    ``mapping`` takes a source label (the part after the BIO prefix) to a model
    label; a missing key or ``None`` makes the token O. A B- tag starts a new
    span and an I- tag continues the open span when the source label matches.
    Returns ``None`` when the resulting spans cannot be aligned to the
    re-tokenised text (for example a whitespace-only span).
    """
    if len(tokens) != len(tags):
        raise ValueError(f"{len(tokens)} tokens but {len(tags)} tags")
    text, offsets = detokenize(tokens)

    spans: list[Span] = []
    cur_raw: str | None = None
    cur_target: str | None = None
    cur_first = cur_last = 0

    def flush() -> None:
        if cur_raw is not None and cur_target is not None:
            spans.append(Span(offsets[cur_first][0], offsets[cur_last][1], cur_target))

    for i, tag in enumerate(tags):
        if tag == "O":
            flush()
            cur_raw = None
            continue
        prefix, _, raw = tag.partition("-")
        target = mapping.get(raw)
        if target is None:
            flush()
            cur_raw = None
            continue
        if prefix == "I" and cur_raw == raw:
            cur_last = i
        else:
            flush()
            cur_raw, cur_target, cur_first, cur_last = raw, target, i, i
    flush()

    try:
        return make_example(
            text,
            spans,
            id=id,
            source=source,
            lang=lang,
            script=script,
            is_synthetic=False,
            is_augmented=False,
            annotated_labels=SOURCE_ANNOTATED[source],
        )
    except SpanAlignmentError:
        return None


def read_column_sentences(path: Path, sep: str | None) -> Iterator[tuple[list[str], list[str]]]:
    """Yield ``(tokens, tags)`` per sentence from a two-column file.

    Sentences are separated by blank lines. ``sep=None`` splits on any
    whitespace. Lines without exactly two columns raise ``ValueError``.
    """
    tokens: list[str] = []
    tags: list[str] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                if tokens:
                    yield tokens, tags
                    tokens, tags = [], []
                continue
            parts = line.split(sep)
            if len(parts) != 2:
                raise ValueError(f"{path}:{lineno}: expected 2 columns, got {len(parts)}")
            tokens.append(parts[0])
            tags.append(parts[1])
    if tokens:
        yield tokens, tags


