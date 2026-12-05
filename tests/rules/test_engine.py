from qshield.data.schema import Span
from qshield.rules.engine import apply_rules

TEXT = ("мен aidar nurlanov, айлык 250000 тг. наберите 87 781 278 397 или a.b@corp.kz. "
        "мой иин 99 06 21 412 497, туған күнім 01.02.1985, адрес: Altyn Orda 6/45k3, 30")


def test_union_finds_phone_and_iin_without_model():
    ents = apply_rules(TEXT, model_spans=[])
    types = {e.text: e.type for e in ents}
    assert types["87 781 278 397"] == "PHONE" and types["99 06 21 412 497"] == "IIN"
    assert types["a.b@corp.kz"] == "EMAIL"
    assert "01.02.1985" not in types and "6/45k3, 30" not in types   # dates/addresses never become numbers


def test_model_spans_win_and_are_retyped():
    s = TEXT.index("99 06"); d = TEXT.index("01.02"); a = TEXT.index("Altyn")
    ents = apply_rules(TEXT, [Span(s, s+16, "NUM_ID"), Span(d, d+10, "DATE"), Span(a, len(TEXT), "ADDRESS")])
    by = {e.type: e for e in ents}
    assert by["IIN"].source == "model" and by["DATE"].meta["dob_context"] is True
    assert by["ADDRESS"].text == "Altyn Orda 6/45k3, 30"
    assert not any(e.type == "PHONE" and e.start >= a for e in ents)


def test_glued_punctuation():
    ents = apply_rules("ИИН:990621412497, тел.87011234567", [])
    assert [(e.type, e.text) for e in ents] == [("IIN", "990621412497"), ("PHONE", "87011234567")]


def test_union_off_and_empty():
    assert apply_rules("наберите 87011234567", [], candidate_union=False) == []
    assert apply_rules("", []) == [] and apply_rules("x " * 2000, []) == []


def test_dob_context_false_without_keyword():
    ents = apply_rules("дата 01.02.1985 здесь", [Span(6, 16, "DATE")])
    assert ents[0].type == "DATE" and ents[0].meta["dob_context"] is False


def test_letter_prefix_not_glued_to_word():
    ents = apply_rules("IIN 990621412497", [])
    assert [(e.type, e.text) for e in ents] == [("IIN", "990621412497")]


def test_letter_prefix_kept_when_standalone():
    ents = apply_rules("passport N12345678", [])
    assert [(e.type, e.text) for e in ents] == [("DOC_NUMBER", "N12345678")]


def test_iban_with_letters_in_body():
    ents = apply_rules("IBAN: KZ86 125K ZT50 0410 0100", [])
    assert [(e.type, e.text) for e in ents] == [("IBAN", "KZ86 125K ZT50 0410 0100")]


def test_number_followed_by_latin_word_not_absorbed():
    assert [(e.type, e.text) for e in apply_rules("IIN 990621412497 and more", [])] == [("IIN", "990621412497")]
    assert [(e.type, e.text) for e in apply_rules("call 87011234567 now", [])] == [("PHONE", "87011234567")]


def test_iban_with_nbsp_and_thin_space_groups():
    text = "IBAN KZ86\u00a0125K\u202fZT50\u00a00410\u00a00100"
    ents = apply_rules(text, [])
    assert [(e.type, e.start, e.end) for e in ents] == [("IBAN", 5, len(text))]


def test_iban_followed_by_words_on_same_line():
    ents = apply_rules("IBAN KZ86 125K ZT50 0410 0100 and more", [])
    assert [(e.type, e.text) for e in ents] == [("IBAN", "KZ86 125K ZT50 0410 0100")]


def test_iban_followed_by_words_on_next_line():
    ents = apply_rules("IBAN KZ86 125K ZT50 0410 0100\nand more", [])
    assert [(e.type, e.text) for e in ents] == [("IBAN", "KZ86 125K ZT50 0410 0100")]


def test_iban_compact_followed_by_cyrillic_word():
    ents = apply_rules("IBAN KZ86125KZT5004100100 и далее", [])
    assert [(e.type, e.text) for e in ents] == [("IBAN", "KZ86125KZT5004100100")]


def test_phone_next_to_date_without_model_span():
    ents = apply_rules("Дата 01.02.1985 87011234567", [])
    assert [(e.type, e.text) for e in ents] == [("PHONE", "87011234567")]


def test_phone_next_to_date_with_model_span():
    text = "Дата 01.02.1985 87011234567"
    ents = apply_rules(text, [Span(5, 15, "DATE")])
    by = {e.type: e for e in ents}
    assert by["DATE"].text == "01.02.1985" and by["DATE"].source == "model"
    assert by["PHONE"].text == "87011234567" and by["PHONE"].start == text.index("87011234567")


def test_spaced_iin_followed_by_digit_group_is_kept():
    ents = apply_rules("ИИН 99 06 21 412 497 2019", [])
    assert [(e.type, e.text) for e in ents] == [("IIN", "99 06 21 412 497")]
