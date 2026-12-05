import random
import re
from pathlib import Path

from qshield.data.synth.values import ValueFactory, ValuePools
from qshield.rules.patterns import normalize_number
from qshield.rules.validators import (
    card_scheme,
    is_valid_bin,
    is_valid_iban,
    is_valid_iin,
    luhn_ok,
)

RES = Path(__file__).resolve().parents[3] / "resources"


def _pools(split="train"):
    return ValuePools.load(RES, split)


def test_heldout_disjoint():
    tr, ho = ValuePools.load(RES, "train"), ValuePools.load(RES, "heldout")
    assert not set(tr.kk_surname) & set(ho.kk_surname) and len(ho.kk_surname) > 0


def test_pools_split_is_disjoint_and_nonempty():
    tr, ho = ValuePools.load(RES, "train"), ValuePools.load(RES, "heldout")
    for name in ("kk_first_m", "kk_first_f", "kk_surname", "ru_surname", "en_surname",
                 "streets_kk", "cities_kz", "orgs", "codenames"):
        assert not set(getattr(tr, name)) & set(getattr(ho, name)), name
        assert len(getattr(ho, name)) > 0, name


def test_resource_minimum_sizes():
    pools = _pools()
    ho = ValuePools.load(RES, "heldout")
    total = lambda attr: len(getattr(pools, attr)) + len(getattr(ho, attr))  # noqa: E731
    for attr in ("kk_first_m", "kk_first_f", "kk_surname"):
        assert total(attr) >= 150, attr
    for attr in ("ru_first_m", "ru_first_f", "ru_surname", "en_first", "en_surname"):
        assert total(attr) >= 100, attr
    assert total("streets_kk") >= 150
    assert total("cities_kz") >= 40
    assert total("orgs") >= 200
    assert total("codenames") >= 200


def test_generated_values_validate():
    rng = random.Random(7)
    for heldout in (False, True):
        f = ValueFactory(ValuePools.load(RES, "heldout" if heldout else "train"), rng)
        for _ in range(200):
            assert is_valid_iin(normalize_number(f.iin()))
            assert is_valid_bin(normalize_number(f.bin()))
            assert is_valid_iban(normalize_number(f.iban()))
            c = normalize_number(f.card())
            assert luhn_ok(c) and card_scheme(c) is not None


def test_iin_serials_respect_split():
    # Serial is digits 7-10 (0-based) of the 12-digit IIN: 0-4999 for train, 5000-9999 for heldout.
    heldout = ValueFactory(ValuePools.load(RES, "heldout"), random.Random(9))
    train = ValueFactory(ValuePools.load(RES, "train"), random.Random(9))
    ho_serials = [int(normalize_number(heldout.iin())[7:11]) for _ in range(300)]
    tr_serials = [int(normalize_number(train.iin())[7:11]) for _ in range(300)]
    assert min(ho_serials) >= 5000
    assert max(tr_serials) <= 4999


def test_bad_iin_is_invalid():
    rng = random.Random(3)
    f = ValueFactory(_pools(), rng)
    for _ in range(200):
        assert not is_valid_iin(normalize_number(f.bad_iin()))


def test_phone_forms_are_kz_or_ru():
    rng = random.Random(5)
    f = ValueFactory(_pools(), rng)
    for _ in range(200):
        digits = normalize_number(f.phone("kz_mobile")).lstrip("+")
        assert digits.startswith(("87", "77")) and len(digits) == 11
        assert digits[1:2] == "7"


def test_render_helpers_return_strings():
    rng = random.Random(11)
    f = ValueFactory(_pools(), rng)
    for value in (f.person("ru", "cyrl"), f.org("kk"), f.address("ru"), f.date("en"),
                  f.financial("kk", bare=False), f.financial("ru", bare=True), f.contract_id("ru"),
                  f.project(), f.id_card(), f.passport(), f.account(), f.email("nurlan.akhmetov"),
                  f.year(), f.quantity("ru"), f.percent(), f.city(), f.job_title("en"), f.version()):
        assert isinstance(value, str) and value.strip()




def test_contract_values_carry_a_marker():
    rng = random.Random(21)
    f = ValueFactory(_pools(), rng)
    for lang in ("kk", "ru", "en"):
        for _ in range(200):
            assert re.search(r"№|No\.", f.contract_id(lang)), lang


def test_kk_name_lists_exclude_non_names():
    p = _pools()
    kk = set(p.kk_first_m) | set(p.kk_first_f) | set(p.kk_surname)
    assert not kk & {"Халық", "Ханым", "Олег"}


def test_codenames_exclude_public_brands():
    p = _pools()
    removed = {"Kaspi-2", "Marvel-1", "Samruk", "Galaxy-8", "Mustang", "Orion", "Mercury", "Vega",
               "Ridgeline", "Сарышаған", "Қорғалжын"}
    assert not set(p.codenames) & removed
