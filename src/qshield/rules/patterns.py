"""Number normalisation, context keywords and the number classifier used by the PII rules."""

from __future__ import annotations

import functools
import re
from pathlib import Path
from typing import Literal

import yaml

from qshield.rules.validators import (
    card_scheme,
    is_valid_bin,
    is_valid_iban,
    is_valid_iin,
)

NumberType = Literal["IBAN", "CARD", "IIN", "PHONE", "DOC_NUMBER", "BANK_ACCOUNT", "NUM_ID"]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

_RESOURCES = Path(__file__).resolve().parents[3] / "resources"

_SEPARATORS = re.compile(r"[\s\-.()]")
_BARE_TRUNK = re.compile(r"[78][0-9]{10}")
_GENERIC_PHONE = re.compile(r"\+?[0-9]{10,15}")
_DOC_NUMBER = re.compile(r"[0-9]{9}|N[0-9]{8}|[0-9]{10}")
_BANK_ACCOUNT = re.compile(r"[0-9]{10,20}")


def normalize_number(raw: str) -> str:
    """Remove all whitespace, '-', '.', '(' and ')'; keep a leading '+'; uppercase letters."""
    return _SEPARATORS.sub("", raw).upper()


@functools.lru_cache(maxsize=1)
def load_keywords() -> dict[str, list[str]]:
    with (_RESOURCES / "keywords.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@functools.lru_cache(maxsize=1)
def _load_phone_prefixes() -> tuple[str, ...]:
    with (_RESOURCES / "phone_prefixes.yaml").open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return tuple(p for group in data.values() for p in group)


@functools.lru_cache(maxsize=None)
def _keyword_patterns(key: str) -> tuple[re.Pattern, ...]:
    """Compile a keyword group to word-boundary regexes.

    Every keyword must start at a word boundary. Keywords of 3 or fewer characters must also end
    at a word boundary, so short keywords such as "тел" or "шот" match whole words only.
    """
    patterns = []
    for kw in load_keywords()[key]:
        body = re.escape(kw)
        if len(kw) <= 3:
            body += r"(?!\w)"
        patterns.append(re.compile(r"(?<!\w)" + body))
    return tuple(patterns)


def has_keyword(context: str, group: str) -> bool:
    """True if any keyword in ``group`` occurs in ``context`` at word boundaries (case-insensitive)."""
    context_lower = context.lower()
    return any(p.search(context_lower) for p in _keyword_patterns(group))


def _is_known_prefix(norm: str) -> bool:
    """True if the national number (digits after the leading 7/8) starts with a known prefix."""
    national = norm[1:]
    return any(re.match(p, national) for p in _load_phone_prefixes())


def classify_number(raw: str, context: str = "") -> tuple[NumberType, dict]:
    """Classify a numeric candidate. First matching rule wins.

    `context` is the text window around the candidate (about +-5 tokens). Returns the type and a
    metadata dict: {"is_bin": bool} for IIN, {"scheme": str} for CARD, otherwise {}.
    """
    norm = normalize_number(raw)

    if is_valid_iban(norm):
        return "IBAN", {}

    scheme = card_scheme(norm)
    if scheme is not None:
        return "CARD", {"scheme": scheme}

    if is_valid_bin(norm):
        return "IIN", {"is_bin": True}
    if is_valid_iin(norm):
        return "IIN", {"is_bin": False}

    has_phone_kw = has_keyword(context, "phone")
    if _BARE_TRUNK.fullmatch(norm):
        if has_phone_kw or _is_known_prefix(norm):
            return "PHONE", {}
    elif _GENERIC_PHONE.fullmatch(norm):
        if raw.lstrip().startswith("+") or has_phone_kw:
            return "PHONE", {}

    if has_keyword(context, "doc") and _DOC_NUMBER.fullmatch(norm):
        return "DOC_NUMBER", {}

    if has_keyword(context, "account") and _BANK_ACCOUNT.fullmatch(norm):
        return "BANK_ACCOUNT", {}

    return "NUM_ID", {}
