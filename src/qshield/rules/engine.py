"""Rule engine: merges model spans with regex rules (email, number candidates) into entities."""

from __future__ import annotations

import bisect
import re
import string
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
# Types proven by a checksum: a match overrides any model span it overlaps.
_CHECKSUM_TYPES = frozenset({"IBAN", "CARD", "IIN"})
_EDGE_CHARS = string.whitespace + ",;:.-"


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


def _candidates(doc: _Document, taken: list[tuple[int, int]]) -> list[tuple[int, int, str, dict]]:
    """Accepted number candidates of both patterns, longest first so it wins when they overlap."""
    found = []
    for pattern in (_CANDIDATE_RE, _IBAN_CANDIDATE_RE):
        for m in pattern.finditer(doc.text):
            start, end = _trim_candidate(doc.text, m.start(), m.end())
            if start >= end:
                continue
            accepted = _accept_candidate(doc, start, end, taken, pattern is _IBAN_CANDIDATE_RE)
            if accepted is not None:
                found.append(accepted)
    found.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
    return found


def _outside(doc: _Document, entity: Entity, start: int, end: int) -> list[Entity]:
    """The parts of ``entity`` left and right of [start, end). A NUM_ID model span has no parts worth keeping."""
    if not _overlaps(start, end, [(entity.start, entity.end)]):
        return [entity]
    if entity.type in _UNION_TYPES or entity.type == "NUM_ID":
        return []
    parts = []
    for lo, hi in ((entity.start, start), (end, entity.end)):
        raw = doc.text[lo:max(lo, hi)]
        body = raw.strip(_EDGE_CHARS)
        if any(c.isalnum() for c in body):
            at = lo + raw.index(body)
            parts.append(_model_entity(doc, Span(at, at + len(body), entity.type)))
    return parts


def _apply_checksum_matches(doc: _Document, entities: list[Entity]) -> list[Entity]:
    """Add checksum-proven numbers, trimming the model spans they overlap."""
    for start, end, typ, meta in _candidates(doc, []):
        if typ not in _CHECKSUM_TYPES:
            continue
        # The model already has exactly this number, or a longer checksum match took the place.
        if any(
            _overlaps(start, end, [(e.start, e.end)])
            and (e.source == "rule" or (e.start, e.end, e.type) == (start, end, typ))
            for e in entities
        ):
            continue
        entities = [part for e in entities for part in _outside(doc, e, start, end)]
        entities.append(Entity(start, end, typ, doc.text[start:end], "rule", meta))
    return entities


def apply_rules(text: str, model_spans: list[Span], candidate_union: bool = True) -> list[Entity]:
    """Combine model spans with rule matches. Model spans win over overlapping rule matches, except checksum matches.

    NUM_ID model spans are retyped by ``classify_number``. Emails and, when ``candidate_union`` is
    true, number candidates whose class is IBAN, CARD, IIN, PHONE, DOC_NUMBER or BANK_ACCOUNT are
    added as rule entities. With ``candidate_union``, an IBAN, CARD or IIN that passes its checksum replaces
    the overlapping part of a model span. The result is sorted by start with no overlaps.
    """
    doc = _Document(text)
    entities = [_model_entity(doc, sp) for sp in model_spans]
    if candidate_union:
        entities = _apply_checksum_matches(doc, entities)
    taken = [(e.start, e.end) for e in entities]

    for m in EMAIL_RE.finditer(text):
        if not _overlaps(m.start(), m.end(), taken):
            entities.append(Entity(m.start(), m.end(), "EMAIL", m.group(0), "rule"))
            taken.append((m.start(), m.end()))

    if candidate_union:
        classified = _candidates(doc, taken)
        for start, end, typ, meta in classified:
            if _overlaps(start, end, taken):
                continue
            entities.append(Entity(start, end, typ, text[start:end], "rule", meta))
            taken.append((start, end))

    entities.sort(key=lambda e: (e.start, e.end))
    return entities
