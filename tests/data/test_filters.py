from qshield.data.filters import has_unannotated_pattern
from qshield.data.schema import Example

BASE = {"PERSON", "ORG"}


def mk_text(text, annotated):
    return Example(
        id="t",
        text=text,
        tokens=[text],
        token_offsets=[(0, len(text))],
        tags=["O"],
        spans=[],
        lang="en",
        script="latn",
        source="fewnerd",
        is_synthetic=False,
        is_augmented=False,
        annotated_labels=frozenset(annotated),
    )


def test_prefilter():
    ex = mk_text("Signed on 12 March 2021 by Ali", annotated={"PERSON", "ORG"})
    assert has_unannotated_pattern(ex) and not has_unannotated_pattern(
        mk_text("Ali met Bek", annotated={"PERSON", "ORG"})
    )


def test_kk_prefilter():
    assert has_unannotated_pattern(mk_text("Шарт 12 наурыз 2021 жылы жасалды", BASE))
    assert not has_unannotated_pattern(mk_text("Шарт 12 наурыз 2021 жылы жасалды", BASE | {"DATE"}))
    assert has_unannotated_pattern(mk_text("Сома 10 000 тенге төленді", BASE))
    assert not has_unannotated_pattern(mk_text("Сома 10 000 тенге төленді", BASE | {"FINANCIAL_FIGURE"}))
    assert has_unannotated_pattern(mk_text("Абай көшесі, 15 үйде тұрады", BASE))
    assert not has_unannotated_pattern(mk_text("Бала 15 жаста", BASE))


def test_ru_prefilter():
    assert has_unannotated_pattern(mk_text("Договор подписан 5 марта 2020 года", BASE))
    assert not has_unannotated_pattern(mk_text("Договор подписан 5 марта 2020 года", BASE | {"DATE"}))
    assert has_unannotated_pattern(mk_text("Оплата 500 рублей по счёту", BASE))
    assert has_unannotated_pattern(mk_text("Адрес: ул. Абая, 15, кв. 3", BASE))
    assert not has_unannotated_pattern(mk_text("Иван пришёл в 15 часов", BASE))


def test_en_prefilter():
    assert has_unannotated_pattern(mk_text("Signed on March 12, 2021 by Ali", BASE))
    assert has_unannotated_pattern(mk_text("Paid $500 to Ali", BASE))
    assert has_unannotated_pattern(mk_text("Office on Main street 12", BASE))
    assert not has_unannotated_pattern(mk_text("Paid $500 to Ali", BASE | {"FINANCIAL_FIGURE"}))
    assert not has_unannotated_pattern(mk_text("Ali paid 15 people", BASE))


def test_kk_latn_prefilter():
    assert has_unannotated_pattern(mk_text("Shart 12 mausym 2021 jyly jasaldy", BASE))
    assert not has_unannotated_pattern(mk_text("Shart 12 mausym 2021 jyly jasaldy", BASE | {"DATE"}))
    assert has_unannotated_pattern(mk_text("Somasy 10 000 teńge boldy", BASE))
    assert has_unannotated_pattern(mk_text("Somasy 10 000 tenge boldy", BASE))
    assert not has_unannotated_pattern(mk_text("Somasy 10 000 teńge boldy", BASE | {"FINANCIAL_FIGURE"}))
    assert has_unannotated_pattern(mk_text("Abai kóshesi, 15 үйде", BASE))
    assert has_unannotated_pattern(mk_text("Abai koshesi, 15", BASE))
    assert not has_unannotated_pattern(mk_text("Ali 12 mausym boldy", BASE))
