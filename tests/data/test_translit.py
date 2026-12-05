import random

import pytest

from qshield.data.schema import Span
from qshield.data.translit import SCHEMES, lowercase_example, transliterate, translit_example
from qshield.labels import ALL_LABELS
from qshield.text.tokenize import make_example


def test_kk_informal_name():
    rng = random.Random(0)
    ex = make_example("Мен Айдар Нұрланов, Алматы.", [Span(4, 18, "PERSON")], lang="kk", script="cyrl",
                      source="kaznerd", is_synthetic=False, is_augmented=False, annotated_labels=ALL_LABELS, id="k1")
    out = translit_example(ex, "kk_informal", rng)
    assert out.text[out.spans[0].start:out.spans[0].end] == "Aidar Nurlanov" and out.script == "latn"


def test_offsets_with_expansion():
    t, m = transliterate("Шұғыла", "kk_latin_2021", random.Random(0))
    assert t == "Şūğyla" and len(m) == 7 and m[-1] == len(t)


def test_entity_only_mixed():
    ex = make_example("Мен Айдар келдім", [Span(4, 9, "PERSON")], lang="kk", script="cyrl", source="kaznerd",
                      is_synthetic=False, is_augmented=False, annotated_labels=ALL_LABELS, id="k2")
    out = translit_example(ex, "kk_informal", random.Random(0), entity_only=True)
    assert out.text.startswith("Мен Aidar") and out.script == "mixed"


def test_passthrough_lookalikes():
    assert transliterate("Kaspi Банк 2024", "ru_gost", random.Random(0))[0] == "Kaspi Bank 2024"


def test_id_and_flags_on_translit_example():
    ex = make_example("Айдар", [Span(0, 5, "PERSON")], lang="kk", script="cyrl", source="kaznerd",
                      is_synthetic=True, is_augmented=False, annotated_labels=ALL_LABELS, id="k3",
                      is_hard_negative=True)
    out = translit_example(ex, "kk_latin_2021", random.Random(0))
    assert out.id == "k3#tl-kk_latin_2021"
    assert out.is_augmented is True and out.is_synthetic is True and out.is_hard_negative is True
    assert out.lang == "kk" and out.source == "kaznerd" and out.annotated_labels == ALL_LABELS
    ent = translit_example(ex, "kk_latin_2021", random.Random(0), entity_only=True)
    assert ent.id == "k3#tl-kk_latin_2021-ent"


def test_span_remapped_and_tokens_rebuilt():
    ex = make_example("Мен Айдар келдім", [Span(4, 9, "PERSON")], lang="kk", script="cyrl", source="kaznerd",
                      is_synthetic=False, is_augmented=False, annotated_labels=ALL_LABELS, id="k4")
    out = translit_example(ex, "kk_latin_2021", random.Random(0))
    assert out.text == "Men Aidar keldım"
    assert out.text[out.spans[0].start:out.spans[0].end] == "Aidar"
    assert len(out.tags) == len(out.tokens) == len(out.token_offsets)


def test_capitalisation_follows_first_char():
    assert transliterate("Ш", "kk_latin_2021", random.Random(0))[0] == "Ş"
    assert transliterate("Я", "ru_gost", random.Random(0))[0] == "Ya"
    assert transliterate("Жук", "ru_gost", random.Random(0))[0] == "Zhuk"


def test_ru_gost_system_b_words():
    t, _ = transliterate("щука ёж цирк юла яма", "ru_gost", random.Random(0))
    assert t == "shhuka yozh cirk yula yama"


def test_ru_gost_standard_letters():
    assert transliterate("ы", "ru_gost", random.Random(0))[0] == "y'"
    assert transliterate("э", "ru_gost", random.Random(0))[0] == "e'"
    assert transliterate("ц", "ru_gost", random.Random(0))[0] == "c"
    assert transliterate("щ", "ru_gost", random.Random(0))[0] == "shh"
    assert transliterate("ъь", "ru_gost", random.Random(0))[0] == ""


@pytest.mark.parametrize("scheme", SCHEMES)
def test_offset_map_invariants(scheme):
    text = "Мен Айдар Нұрланов, ұлы Ёлкин 2024 ъ ь; ЖЫҒ."
    new, m = transliterate(text, scheme, random.Random(7))
    assert len(m) == len(text) + 1
    assert m[0] == 0 and m[-1] == len(new)
    assert all(a <= b for a, b in zip(m, m[1:]))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_deterministic_for_same_seed(scheme):
    text = "Жанболат Қайратұлы, Ғалым Яковлев, Юлия Ёжикова"
    a = transliterate(text, scheme, random.Random(42))
    b = transliterate(text, scheme, random.Random(42))
    assert a == b


def test_multi_option_choice_once_per_sentence():
    # Same letter used twice in one call must get the same option.
    t, _ = transliterate("ғ ғ ғ ғ ғ ғ ғ ғ", "kk_informal", random.Random(3))
    assert len(set(t.split(" "))) == 1


def test_unknown_scheme_rejected():
    with pytest.raises(ValueError):
        transliterate("Айдар", "nope", random.Random(0))


def test_transliterate_exact_offset_map_for_sh():
    assert transliterate("щ", "kk_latin_2021", random.Random(0)) == ("şş", [0, 2])


def test_lowercase_example_keeps_length_with_dotted_capital_i():
    ex = make_example("İstanbul Айдар", [Span(9, 14, "PERSON")], lang="mixed", script="mixed",
                      source="kaznerd", is_synthetic=False, is_augmented=False, annotated_labels=ALL_LABELS, id="k6")
    out = lowercase_example(ex)
    assert len(out.text) == len(ex.text)
    assert out.text == "İstanbul айдар"
    assert out.spans == ex.spans
    assert out.id.endswith("#lc") and out.is_augmented is True


def test_lowercase_example():
    ex = make_example("Айдар Ахметов, Алматы", [Span(0, 13, "PERSON")], lang="kk", script="cyrl",
                      source="kaznerd", is_synthetic=False, is_augmented=False, annotated_labels=ALL_LABELS, id="k5")
    out = lowercase_example(ex)
    assert out.text == "айдар ахметов, алматы"
    assert out.spans == ex.spans
    assert out.id == "k5#lc" and out.is_augmented is True
    assert out.script == "cyrl"
