"""High-precision regex prefilter for dates, money and addresses left unannotated by a source."""

from __future__ import annotations

import re

from qshield.data.schema import Example

_MONTHS_KK_CYRL = "қаңтар|ақпан|наурыз|сәуір|мамыр|маусым|шілде|тамыз|қыркүйек|қазан|қараша|желтоқсан"
# Latin Kazakh (2021 alphabet with acute accents, plus informal ASCII spellings)
_MONTHS_KK_LATN = (
    "qańtar|qantar|aqpan|naýryz|nauryz|sáýir|saýir|sauir|mamyr|maýsym|mausym|"
    "shilde|tamyz|qyrkúiek|qyrkuiek|qazan|qarasha|jeltoqsan|zheltoqsan"
)
_MONTHS_RU = "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
_MONTHS_EN = "january|february|march|april|may|june|july|august|september|october|november|december"

DATE_RE = re.compile(
    # day month year in kk (cyrl or latn), ru or en
    r"\b\d{1,2}[ \t ]+(?:"
    + "|".join((_MONTHS_KK_CYRL, _MONTHS_KK_LATN, _MONTHS_RU, _MONTHS_EN))
    + r")[ \t ]+\d{4}\b"
    # en month day, year
    r"|\b(?:" + _MONTHS_EN + r")[ \t ]+\d{1,2},?[ \t ]+\d{4}\b"
    # dd.mm.yyyy and ISO yyyy-mm-dd
    r"|\b\d{2}\.\d{2}\.\d{4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b",
    re.IGNORECASE,
)

_CURRENCY = (
    r"тенге|теңге|тг\.?|teńge|teñge|tenge|kzt|доллар\w*|usd|евро|eur|рубл\w*|руб\.?|rub|₸|₽|€|\$|£"
)
MONEY_RE = re.compile(
    # symbol before the amount: $500, ₸ 10 000
    r"[$€£₽₸][   ]?\d(?:[\d   ,.]*\d)?"
    # amount followed by a currency word or symbol
    r"|\b\d(?:[\d   ,.]*\d)?[   ]?(?:" + _CURRENCY + r")(?!\w)",
    re.IGNORECASE,
)

_NAME = r"[^\W\d_][\w\-]*"
_SP = r"[ \t ]"
_ADDR_MARKERS_BEFORE = r"ул\.|пр\.|көшесі|көшесінде|kóshesi|koshesi|kóshesinde|koshesinde|dańǵyly|dangyly|street|avenue"
_ADDR_MARKERS_AFTER = r"көшесі|көшесінде|kóshesi|koshesi|kóshesinde|koshesinde|dańǵyly|dangyly|street|avenue"
ADDRESS_RE = re.compile(
    # marker, then a name, then the house number: "ул. Абая, 15", "pr. Abai 7", "Street Main 12"
    r"\b(?:" + _ADDR_MARKERS_BEFORE + r")" + _SP + "+" + _NAME + _SP + r"*,?" + _SP + r"*\d+"
    # name, then the marker, then the house number: "Абай көшесі, 15", "Abai kóshesi, 15", "Main street 12"
    r"|\b" + _NAME + _SP + "+(?:" + _ADDR_MARKERS_AFTER + r")" + _SP + r"*,?" + _SP + r"*\d+",
    re.IGNORECASE,
)

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("DATE", DATE_RE),
    ("FINANCIAL_FIGURE", MONEY_RE),
    ("ADDRESS", ADDRESS_RE),
)


def has_unannotated_pattern(ex: Example) -> bool:
    """True if the text matches a date, money or address pattern for a label the source did not annotate."""
    return any(
        label not in ex.annotated_labels and pattern.search(ex.text) is not None
        for label, pattern in _PATTERNS
    )
