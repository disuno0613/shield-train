import random

import pytest

from qshield.rules.patterns import EMAIL_RE, classify_number, load_keywords
from qshield.rules.validators import make_bin


@pytest.mark.parametrize("raw,ctx,want", [
    ("99 06 21 412 497", "", "IIN"),
    ("87 781 278 397", "", "PHONE"),           # notebook example: 8 + operator 778 + 7 digits
    ("8 777 123 45 67", "", "PHONE"),
    ("+7 (701) 123-45-67", "", "PHONE"),
    ("(+7 701 123 45 67)", "", "PHONE"),        # leading punctuation before the '+' still counts as a plus
    ("-+77011234567", "", "PHONE"),
    ("+7 727 250 00 00", "", "PHONE"),
    ("+44 20 7946 0958", "", "PHONE"),
    ("4111 1111 1111 1111", "", "CARD"),
    ("KZ86 125K ZT50 0410 0100", "", "IBAN"),
    ("N12345678", "паспорт", "DOC_NUMBER"),
    ("012345678", "удостоверение личности", "DOC_NUMBER"),
    ("012345678", "", "NUM_ID"),
    ("1234567890123", "номер счёта", "BANK_ACCOUNT"),
    ("990621412498", "", "NUM_ID"),            # bad checksum, no keyword
    ("2024", "", "NUM_ID"),
])
def test_classify(raw, ctx, want):
    assert classify_number(raw, ctx)[0] == want


def test_bin_flag():
    t, meta = classify_number(make_bin(random.Random(3)))
    assert t == "IIN" and meta["is_bin"]


def test_email_re():
    assert EMAIL_RE.search("write to a.b-c@corp.kz now").group() == "a.b-c@corp.kz"


def test_card_meta_has_scheme():
    t, meta = classify_number("4111 1111 1111 1111")
    assert t == "CARD" and meta["scheme"] == "visa"


def test_number_in_phone_keyword_context_without_plus():
    assert classify_number("77011234567", "тел")[0] == "PHONE"


def test_bare_eleven_digits_without_known_prefix_is_not_phone():
    assert classify_number("80123456789")[0] == "NUM_ID"


def test_phone_keyword_does_not_include_nomer():
    assert "номер" not in load_keywords()["phone"]


@pytest.mark.parametrize("raw,ctx,not_want", [
    ("12345678901", "получатель", "PHONE"),       # "тел" inside a longer word
    ("80123456789", "пользователь", "PHONE"),     # "тел" inside a longer word, bare 8 + unknown prefix
])
def test_keyword_not_matched_inside_word_phone(raw, ctx, not_want):
    assert classify_number(raw, ctx)[0] != not_want


@pytest.mark.parametrize("raw,ctx,want", [
    ("1234567890123", "расчёт", "NUM_ID"),       # "счёт" inside a longer word
    ("1234567890123", "шотландия", "NUM_ID"),    # "шот" inside a longer word
])
def test_keyword_not_matched_inside_word_account(raw, ctx, want):
    assert classify_number(raw, ctx)[0] == want


def test_short_keyword_with_dot_still_matches():
    assert classify_number("87011234567", "тел.")[0] == "PHONE"


def test_keyword_keys_present():
    kw = load_keywords()
    assert set(kw) == {"iin", "phone", "doc", "account", "card", "iban", "dob", "contract"}
    assert all(all(w == w.lower() for w in v) for v in kw.values())
