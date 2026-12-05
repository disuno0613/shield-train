import random

from qshield.rules.validators import (
    card_scheme,
    iin_checksum_digit,
    is_valid_bin,
    is_valid_iban,
    is_valid_iin,
    luhn_ok,
    make_bin,
    make_iin,
)


def test_iin_worked_example():
    assert iin_checksum_digit("99062141249") == 7 and is_valid_iin("990621412497")


def test_iin_bad_checksum():
    assert not is_valid_iin("990621412498")


def test_iin_bad_date():
    assert not is_valid_iin("991321412497")


def test_bin_not_iin():
    rng = random.Random(1)
    b = make_bin(rng)
    assert is_valid_bin(b) and not is_valid_iin(b) and b[4] in "456"


def test_generated_iins_valid():
    rng = random.Random(0)
    assert all(is_valid_iin(make_iin(rng)) for _ in range(500))


def test_iban():
    assert is_valid_iban("KZ86125KZT5004100100") and not is_valid_iban("KZ87125KZT5004100100")


def test_cards():
    assert card_scheme("4111111111111111") == "visa"
    assert card_scheme("2200000000000004") == "mir"
    assert card_scheme("4111111111111112") is None      # Luhn fails
    assert card_scheme("9111111111111110") is None      # Luhn-valid, unknown prefix


def test_checksum_none_when_both_passes_give_ten():
    assert iin_checksum_digit("00000000281") is None


def test_checksum_second_pass_used_when_first_gives_ten():
    assert iin_checksum_digit("00000000010") == 1


def test_iin_century_digit_out_of_range_rejected():
    # Checksum digit matches, but digit 7 = 0 is outside 1-6.
    assert iin_checksum_digit("99062101249") == 1
    assert not is_valid_iin("990621012491")


def test_generated_iins_respect_serial_split():
    train = [int(make_iin(random.Random(s))[7:11]) for s in range(200)]
    held = [int(make_iin(random.Random(s), heldout=True)[7:11]) for s in range(200)]
    assert all(0 <= x <= 4999 for x in train)
    assert all(5000 <= x <= 9999 for x in held)


def test_generated_bins_valid():
    rng = random.Random(2)
    bins = [make_bin(rng) for _ in range(300)]
    assert all(is_valid_bin(b) and b[4] in "456" for b in bins)


def test_luhn():
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("4111111111111112")
    assert not luhn_ok("")
    assert not luhn_ok("4111-1111")


def test_card_scheme_prefix_ranges():
    assert card_scheme("5555555555554444") == "mastercard"
    assert card_scheme("2221000000000009") == "mastercard"
    assert card_scheme("378282246310005") == "amex"
    assert card_scheme("6200000000000005") == "unionpay"
