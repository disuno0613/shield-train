from qshield.text.script import detect_script


def test_pure_cyrillic():
    assert detect_script("Клиент Нурлан Ахметов") == "cyrl"


def test_pure_latin():
    assert detect_script("Write an email to the client") == "latn"


def test_no_letters_defaults_to_latn():
    assert detect_script("12 345 -- 6.7%") == "latn"
    assert detect_script("") == "latn"


def test_mixed_when_minority_share_at_least_20_percent():
    # 5 Latin letters out of 20 letters: share 0.25 -> mixed
    assert detect_script("Email ИИН номер клиента") == "mixed"


def test_small_latin_share_stays_cyrl():
    # 1 Latin letter out of 24 letters: share ~0.04 -> cyrl
    assert detect_script("Клиент Нурлан Ахметов, тел 8701 а X") == "cyrl"
