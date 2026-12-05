import random
import re
from pathlib import Path

import pytest

from qshield.data.synth.templates import Template, load_templates, render
from qshield.data.synth.values import ValueFactory, ValuePools
from qshield.labels import ALL_LABELS
from qshield.rules.patterns import normalize_number
from qshield.rules.validators import is_valid_iin
from qshield.text.script import detect_script

RES = Path(__file__).resolve().parents[3] / "resources"


def test_heldout_disjoint():
    tr, ho = ValuePools.load(RES, "train"), ValuePools.load(RES, "heldout")
    assert not set(tr.kk_surname) & set(ho.kk_surname) and len(ho.kk_surname) > 0


def test_render_labels_and_alignment():
    rng = random.Random(0)
    f = ValueFactory(ValuePools.load(RES, "train"), rng)
    t = Template(id="t1", lang="ru", split="train", is_hard_negative=False,
                 text="Клиент {p:person}, ИИН {i:iin}, тел. {t:phone}, email {e:email}, оклад {m:financial_bare}.")
    ex = render(t, f, rng)
    assert [s.label for s in ex.spans] == ["PERSON", "NUM_ID", "NUM_ID", "FINANCIAL_FIGURE"]
    iin_text = ex.text[ex.spans[1].start:ex.spans[1].end]
    assert is_valid_iin(normalize_number(iin_text))
    assert ex.source == "synthetic" and ex.is_synthetic and ex.annotated_labels == ALL_LABELS
    # The email adds Latin letters, so the script comes from detect_script over the whole text.
    assert ex.lang == "ru" and ex.script == detect_script(ex.text) and not ex.is_hard_negative


def test_email_reuses_last_person():
    rng = random.Random(2)
    f = ValueFactory(ValuePools.load(RES, "train"), rng)
    t = Template(id="t2", lang="en", split="train", is_hard_negative=False,
                 text="Contact {p:person} at {e:email} today.")
    ex = render(t, f, rng)
    person = ex.text[ex.spans[0].start:ex.spans[0].end].lower()
    email = re.search(r"\S+@\S+", ex.text).group(0)
    surname = person.split()[-1]
    assert surname in email


def test_hard_negative_has_no_spans():
    rng = random.Random(0)
    f = ValueFactory(ValuePools.load(RES, "train"), rng)
    ex = render(Template("n1", "ru", "train", "Заказ {q:quantity}, ИИН-подобный {b:bad_iin}, в {c:city}, {y:year} год, рост {pc:percent}.", True), f, rng)
    assert ex.spans == [] and ex.is_hard_negative


def test_template_names_unique_and_types_known(tmp_path):
    bad = tmp_path / "ru.yaml"
    bad.write_text("- id: x\n  split: train\n  hard_negative: false\n  text: 'А {n:person} Б {n:person}'\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_templates(tmp_path, "ru", "train")


@pytest.mark.parametrize("lang", ["kk", "ru", "en", "mixed"])
def test_template_files_valid(lang):
    tdir = RES / "templates"
    train = load_templates(tdir, lang, "train")
    heldout = load_templates(tdir, lang, "heldout")
    ts = train + heldout
    positives = [t for t in ts if not t.is_hard_negative]
    negatives = [t for t in ts if t.is_hard_negative]
    assert len(positives) >= 60 and len(negatives) >= 30
    assert any(t.split == "heldout" for t in ts)
    assert len({t.id for t in ts}) == len(ts)
    assert all(t.lang == lang for t in ts)


@pytest.mark.parametrize("lang", ["kk", "ru", "en", "mixed"])
def test_every_template_renders_aligned(lang):
    tdir = RES / "templates"
    ts = load_templates(tdir, lang, "train") + load_templates(tdir, lang, "heldout")
    for seed in range(3):
        rng = random.Random(seed)
        f = ValueFactory(ValuePools.load(RES, "train"), rng)
        for t in ts:
            ex = render(t, f, rng)
            assert len(ex.tags) == len(ex.tokens)
            for sp in ex.spans:
                assert sp.label in ALL_LABELS
            if t.is_hard_negative:
                assert ex.spans == []
            # Every labelled span starts and ends on token edges (make_example would have raised otherwise).
            offsets = {s for s, _ in ex.token_offsets} | {e for _, e in ex.token_offsets}
            for sp in ex.spans:
                assert sp.start in offsets and sp.end in offsets


def test_hard_negative_templates_have_only_negative_slots():
    negative_types = {"city", "year", "quantity", "percent", "job", "version", "bad_iin", "email"}
    tdir = RES / "templates"
    for lang in ("kk", "ru", "en", "mixed"):
        for t in load_templates(tdir, lang, "train") + load_templates(tdir, lang, "heldout"):
            if not t.is_hard_negative:
                continue
            types = set(re.findall(r"\{[^{}:]+:([a-z_]+)\}", t.text))
            assert types <= negative_types, (t.id, types)


def test_render_is_deterministic():
    tdir = RES / "templates"
    ts = load_templates(tdir, "ru", "train")[:5]

    def run():
        rng = random.Random(42)
        f = ValueFactory(ValuePools.load(RES, "train"), rng)
        return [render(t, f, rng).text for t in ts]

    assert run() == run()


def _all_templates(lang):
    tdir = RES / "templates"
    return load_templates(tdir, lang, "train") + load_templates(tdir, lang, "heldout")


def test_contract_spans_start_with_keyword_and_carry_marker():
    pools = ValuePools.load(RES, "train")
    for lang in ("kk", "ru", "en", "mixed"):
        for t in _all_templates(lang):
            keywords = re.findall(r"\{\w+:contract\|([^{}|]+)\}", t.text)
            if not keywords:
                continue
            for seed in range(5):
                rng = random.Random(seed)
                ex = render(t, ValueFactory(pools, rng), rng)
                spans = [s for s in ex.spans if s.label == "CONTRACT_ID"]
                assert len(spans) == len(keywords), t.id
                for sp, kw in zip(spans, keywords):
                    text = ex.text[sp.start:sp.end]
                    assert text.startswith(kw.strip()), (t.id, text)
                    assert re.search(r"№|No\.", text), (t.id, text)


def test_every_contract_slot_has_a_keyword():
    for lang in ("kk", "ru", "en", "mixed"):
        for t in _all_templates(lang):
            assert not re.search(r"\{\w+:contract\}", t.text), t.id


def test_keyword_prefix_on_non_contract_slot():
    rng = random.Random(4)
    f = ValueFactory(ValuePools.load(RES, "train"), rng)
    t = Template(id="k1", lang="ru", split="train", is_hard_negative=False,
                 text="Документ: {p:person|Клиент}, ИИН {i:iin}.")
    ex = render(t, f, rng)
    assert [s.label for s in ex.spans] == ["PERSON", "NUM_ID"]
    assert ex.text.startswith("Документ: Клиент ")
    assert ex.text[ex.spans[0].start:ex.spans[0].end].startswith("Клиент ")


def test_bare_financial_has_no_trailing_currency_word():
    pat = re.compile(r"\{\w+:financial(?:_bare)?\}\s*(?:тг|тенге|теңге|KZT|USD|руб|tenge)")
    for lang in ("kk", "ru", "en", "mixed"):
        for t in _all_templates(lang):
            assert not pat.search(t.text), t.id
