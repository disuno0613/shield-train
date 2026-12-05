"""Checksum and format validators for numeric identifiers, plus generators for test data."""

from __future__ import annotations

import calendar
import datetime
import random
import re

_W_FORWARD = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
_W_ALTERNATE = (3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2)

# Digit 7 of an IIN selects the century: 1/2 -> 1800s, 3/4 -> 1900s, 5/6 -> 2000s.
_CENTURY_BASE = {1: 1800, 2: 1800, 3: 1900, 4: 1900, 5: 2000, 6: 2000}

_CARD_LENGTHS = {
    "visa": (13, 16, 19),
    "mastercard": (16,),
    "mir": (16, 17, 18, 19),
    "amex": (15,),
    "unionpay": (16, 17, 18, 19),
}


def _weighted_mod11(digits: str, weights: tuple[int, ...]) -> int:
    return sum(int(d) * w for d, w in zip(digits, weights)) % 11


def iin_checksum_digit(first11: str) -> int | None:
    """Check digit for the first 11 digits of an IIN/BIN, or None if both passes give 10."""
    s = _weighted_mod11(first11, _W_FORWARD)
    if s != 10:
        return s
    s = _weighted_mod11(first11, _W_ALTERNATE)
    if s != 10:
        return s
    return None


def _is_date(year: int, month: int, day: int) -> bool:
    try:
        datetime.date(year, month, day)
    except ValueError:
        return False
    return True


def is_valid_iin(d: str) -> bool:
    if not re.fullmatch(r"[0-9]{12}", d):
        return False
    century = int(d[6])
    if not 1 <= century <= 6:
        return False
    year = _CENTURY_BASE[century] + int(d[0:2])
    if not _is_date(year, int(d[2:4]), int(d[4:6])):
        return False
    return iin_checksum_digit(d[:11]) == int(d[11])


def is_valid_bin(d: str) -> bool:
    if not re.fullmatch(r"[0-9]{12}", d):
        return False
    if not 1 <= int(d[2:4]) <= 12:
        return False
    if d[4] not in "456":
        return False
    return iin_checksum_digit(d[:11]) == int(d[11])


def is_valid_iban(s: str) -> bool:
    if not re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}", s):
        return False
    if s.startswith("KZ") and len(s) != 20:
        return False
    rearranged = s[4:] + s[:4]
    numeric = "".join(str(int(c, 36)) for c in rearranged)
    return int(numeric) % 97 == 1


def luhn_ok(d: str) -> bool:
    if not re.fullmatch(r"[0-9]+", d):
        return False
    total = 0
    for i, c in enumerate(reversed(d)):
        n = int(c)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def card_scheme(d: str) -> str | None:
    """Return the card scheme for a Luhn-valid PAN with a known prefix and length, else None."""
    if not luhn_ok(d):
        return None
    scheme = _match_scheme(d)
    if scheme is None or len(d) not in _CARD_LENGTHS[scheme]:
        return None
    return scheme


def _match_scheme(d: str) -> str | None:
    prefix2 = int(d[:2]) if len(d) >= 2 else -1
    prefix4 = int(d[:4]) if len(d) >= 4 else -1
    if d.startswith("4"):
        return "visa"
    if 51 <= prefix2 <= 55 or 2221 <= prefix4 <= 2720:
        return "mastercard"
    if 2200 <= prefix4 <= 2204:
        return "mir"
    if prefix2 in (34, 37):
        return "amex"
    if prefix2 == 62:
        return "unionpay"
    return None


def make_iin(rng: random.Random, heldout: bool = False) -> str:
    """Generate a valid 12-digit IIN.

    Train draws the serial (digits 8-11) from 0000-4999; heldout from 5000-9999, so the two
    value spaces are disjoint. Serials that would produce an invalid checksum are re-drawn.
    """
    serial_range = (5000, 9999) if heldout else (0, 4999)
    while True:
        century = rng.randint(1, 6)
        yy = rng.randint(0, 99)
        month = rng.randint(1, 12)
        year = _CENTURY_BASE[century] + yy
        day = rng.randint(1, calendar.monthrange(year, month)[1])
        serial = rng.randint(*serial_range)
        first11 = f"{yy:02d}{month:02d}{day:02d}{century}{serial:04d}"
        check = iin_checksum_digit(first11)
        if check is not None:
            return first11 + str(check)


def make_bin(rng: random.Random) -> str:
    """Generate a valid 12-digit BIN: YYMM with MM 01-12, digit 5 in {4,5,6}, valid checksum."""
    while True:
        yy = rng.randint(0, 99)
        month = rng.randint(1, 12)
        digit5 = rng.choice("456")
        rest = "".join(rng.choice("0123456789") for _ in range(6))
        first11 = f"{yy:02d}{month:02d}{digit5}{rest}"
        check = iin_checksum_digit(first11)
        if check is not None:
            return first11 + str(check)
