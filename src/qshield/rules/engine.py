"""Rule engine: merges model spans with regex rules (email, number candidates) into entities."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from typing import Literal

from qshield.data.schema import Span
from qshield.rules.patterns import EMAIL_RE, classify_number, has_keyword
from qshield.text.tokenize import pretokenize

_CONTEXT_TOKENS = 5
# A KZ/N prefix may not be glued to a preceding letter or digit (R13).
_CANDIDATE_RE = re.compile(
    r"(?:(?<![A-Za-zА-Яа-яЁё0-9])(?:KZ\d{2}|N)|\+)?\s?\d[\d\s\-\.\(\)]{6,30}\d",
    re.IGNORECASE,
)
# IBANs whose body contains letters (R14).
_IBAN_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){11,30}(?![A-Za-z0-9])", re.IGNORECASE
)
_TRAILING_SEP = re.compile(r"[\s\-.()]+\Z")
_UNION_TYPES = frozenset({"IBAN", "CARD", "IIN", "PHONE", "DOC_NUMBER", "BANK_ACCOUNT"})


@dataclass
class Entity:
    start: int
    end: int
    type: str
    text: str
    source: Literal["model", "rule"]
    meta: dict = field(default_factory=dict)


class _Document:
    """Text with its tokens pre-computed, so context windows can be looked up by character offset."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = pretokenize(text)
        self._starts = [t.start for t in self.tokens]
        self._ends = [t.end for t in self.tokens]

    def context(self, start: int, end: int) -> str:
        """Original text from the 5th token before [start, end) to the 5th token after it."""
        first = bisect.bisect_right(self._ends, start)  # first token ending after start
        after = bisect.bisect_left(self._starts, end)  # first token starting at or after end
        lo = max(0, first - _CONTEXT_TOKENS)
        hi = min(len(self.tokens), after + _CONTEXT_TOKENS)
        if hi <= lo:
            return ""
        return self.text[self.tokens[lo].start : self.tokens[hi - 1].end]


def _overlaps(start: int, end: int, taken: list[tuple[int, int]]) -> bool:
    return any(start < t_end and t_start < end for t_start, t_end in taken)


def _trim_candidate(text: str, start: int, end: int) -> tuple[int, int]:
    """Drop leading whitespace and trailing separators from a candidate span."""
    segment = text[start:end]
    stripped = segment.lstrip()
    new_start = start + len(segment) - len(stripped)
    body = _TRAILING_SEP.sub("", stripped)
    return new_start, new_start + len(body)


_MIN_IBAN_ALNUM = 15


def _iban_cuts(text: str, start: int, end: int) -> list[int]:
    """End offsets for shorter IBAN candidates: cut at each inner whitespace, longest first.

    Stops once fewer than ``_MIN_IBAN_ALNUM`` alphanumerics would remain. Each cut ends on the last
    kept character, so no trailing whitespace is included.
    """
    cuts = []
    for m in reversed(list(re.finditer(r"\s", text[start:end]))):
        cut = start + m.start()
        if sum(1 for c in text[start:cut] if c.isalnum()) < _MIN_IBAN_ALNUM:
            break
        cuts.append(cut)
    return cuts


def _classify_span(doc: _Document, start: int, end: int) -> tuple[str, dict]:
    return classify_number(doc.text[start:end], doc.context(start, end))


def _whitespace_parts(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Whitespace-separated pieces of [start, end), each trimmed of trailing separators."""
    parts = []
    for m in re.finditer(r"\S+", text[start:end]):
        ps, pe = _trim_candidate(text, start + m.start(), start + m.end())
        if ps < pe:
            parts.append((ps, pe))
    return parts


def _accept_candidate(
    doc: _Document, start: int, end: int, taken: list[tuple[int, int]], iban_pattern: bool
) -> tuple[int, int, str, dict] | None:
    """The first reading of a candidate that is a union type, or None.

    The whole candidate is tried first (IBAN candidates also at shorter whitespace cuts). If it overlaps
    a model span or fails classification, runs of consecutive whitespace-separated parts are tried longest
    first. A run that overlaps a model span is skipped.
    """
    if not _overlaps(start, end, taken):
        typ, meta = _classify_span(doc, start, end)
        if iban_pattern and typ != "IBAN":
            for cut in _iban_cuts(doc.text, start, end):
                cut_typ, cut_meta = _classify_span(doc, start, cut)
                if cut_typ == "IBAN":
                    end, typ, meta = cut, cut_typ, cut_meta
                    break
        if typ in _UNION_TYPES:
            return start, end, typ, meta
    parts = _whitespace_parts(doc.text, start, end)
    runs = [(parts[i][0], parts[j][1]) for i in range(len(parts)) for j in range(i, len(parts))]
    for run_start, run_end in sorted(runs, key=lambda r: (-(r[1] - r[0]), r[0])):
        if _overlaps(run_start, run_end, taken):
            continue
        typ, meta = _classify_span(doc, run_start, run_end)
        if typ in _UNION_TYPES:
            return run_start, run_end, typ, meta
    return None


def _model_entity(doc: _Document, span: Span) -> Entity:
    raw = doc.text[span.start : span.end]
    if span.label == "NUM_ID":
        typ, meta = classify_number(raw, doc.context(span.start, span.end))
        return Entity(span.start, span.end, typ, raw, "model", meta)
    meta: dict = {}
    if span.label == "DATE":
        meta["dob_context"] = has_keyword(doc.context(span.start, span.end), "dob")
    return Entity(span.start, span.end, span.label, raw, "model", meta)


def apply_rules(text: str, model_spans: list[Span], candidate_union: bool = True) -> list[Entity]:
    """Combine model spans with rule matches. Model spans win over any overlapping rule match.

    NUM_ID model spans are retyped by ``classify_number``. Emails and, when ``candidate_union`` is
    true, number candidates whose class is IBAN, CARD, IIN, PHONE, DOC_NUMBER or BANK_ACCOUNT are
    added as rule entities. The result is sorted by start with no overlaps.
    """
    doc = _Document(text)
    entities = [_model_entity(doc, sp) for sp in model_spans]
    taken = [(e.start, e.end) for e in entities]

    for m in EMAIL_RE.finditer(text):
        if not _overlaps(m.start(), m.end(), taken):
            entities.append(Entity(m.start(), m.end(), "EMAIL", m.group(0), "rule"))
            taken.append((m.start(), m.end()))

    if candidate_union:
        classified = []
        for pattern in (_CANDIDATE_RE, _IBAN_CANDIDATE_RE):
            for m in pattern.finditer(text):
                start, end = _trim_candidate(text, m.start(), m.end())
                if start >= end:
                    continue
                accepted = _accept_candidate(doc, start, end, taken, pattern is _IBAN_CANDIDATE_RE)
                if accepted is not None:
                    classified.append(accepted)
        # Longest candidate wins when the two patterns overlap.
        classified.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
        for start, end, typ, meta in classified:
            if _overlaps(start, end, taken):
                continue
            entities.append(Entity(start, end, typ, text[start:end], "rule", meta))
            taken.append((start, end))

    entities.sort(key=lambda e: (e.start, e.end))
    return entities
