"""Seeded generators for synthetic entity values.

Every method draws from the factory's ``random.Random``, so one seed gives the same values. Values
are strings with formatting noise: digit grouping, lower-cased names, phone prefix variants.

Value pools are split 80/20 by a stable hash of each entry, so the ``heldout`` pools share no
entries with ``train``. Heldout factories also draw IIN serials from the disjoint 5000-9999 range.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from qshield.data.translit import transliterate
from qshield.rules.validators import luhn_ok, make_bin, make_iin

_DOMAINS = ("mail.ru", "gmail.com", "inbox.ru", "mail.kz", "yandex.kz", "bk.ru", "outlook.com")
_MICRODISTRICTS = (
    "Коктем-2", "Самал-1", "Аксай-3", "Жетысу-2", "Мамыр-4", "Шанырак-1", "Таугүл", "Қарасу", "Сайран",
    "Алмагүл",
)
_RU_MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)
_KK_MONTHS = (
    "қаңтар", "ақпан", "наурыз", "сәуір", "мамыр", "маусым",
    "шілде", "тамыз", "қыркүйек", "қазан", "қараша", "желтоқсан",
)
_EN_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
_ORG_FORMS = {
    "kk": ('ТОО "{n}"', "ТОО «{n}»", 'ЖШС "{n}"', 'АО "{n}"', "ИП {n}"),
    "ru": ('ТОО "{n}"', "ТОО «{n}»", 'ООО "{n}"', 'АО "{n}"', "ИП {n}"),
    "en": ("{n} LLP", "LLC {n}", "{n} JSC", "{n} Ltd."),
}
_CURRENCY_FORMS = {
    "kk": ("{n} тг", "{n} ₸", "{n} теңге", "{n} тенге"),
    "ru": ("{n} тг", "{n} ₸", "{n} руб", "{n} рублей", "{n} тенге"),
    "en": ("{n} USD", "$ {n}", "{n} KZT", "{n} tenge"),
}
_SCALE_FORMS = ("{n} млн тг", "{n} млрд тенге", "{n} млн руб", "{n} млн USD")
_CONTRACT_SUFFIXES = {"cyrl": ("ДГ", "КД", "ТД", "ДС", "ЖШ"), "latn": ("CT", "MSA", "SA", "NDA")}
_JOBS = {
    "kk": ("бухгалтер", "менеджер", "инженер", "заңгер", "жүргізуші", "кассир"),
    "ru": ("бухгалтер", "менеджер по продажам", "инженер-сметчик", "юрист", "водитель", "архитектор"),
    "en": ("accountant", "sales manager", "software engineer", "lawyer", "driver", "architect"),
}
_UNITS = {
    "kk": ("дана", "бірлік", "қорап"),
    "ru": ("шт", "штук", "единиц", "упаковок"),
    "en": ("pcs", "units", "boxes"),
}


def _in_heldout(entry: str) -> bool:
    return int(hashlib.sha1(entry.encode("utf-8")).hexdigest(), 16) % 5 == 0


def _read_list(path: Path) -> list[str]:
    """Read one entry per line, dropping blanks, comments and duplicates, keeping file order."""
    seen: dict[str, None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#"):
            seen.setdefault(entry, None)
    return list(seen)


@dataclass(frozen=True)
class ValuePools:
    """Entry lists for one split. Load with ``ValuePools.load(resources_dir, split)``."""

    split: str
    kk_first_m: tuple[str, ...]
    kk_first_f: tuple[str, ...]
    kk_surname: tuple[str, ...]
    ru_first_m: tuple[str, ...]
    ru_first_f: tuple[str, ...]
    ru_surname: tuple[str, ...]
    en_first: tuple[str, ...]
    en_surname: tuple[str, ...]
    streets_kk: tuple[str, ...]
    cities_kz: tuple[str, ...]
    orgs: tuple[str, ...]
    codenames: tuple[str, ...]
    phone_prefixes: dict[str, tuple[str, ...]]

    @classmethod
    def load(cls, resources_dir: str | Path, split: str) -> ValuePools:
        if split not in ("train", "heldout"):
            raise ValueError(f"unknown split {split!r}")
        root = Path(resources_dir)
        want_heldout = split == "heldout"

        def pick(rel: str) -> tuple[str, ...]:
            return tuple(e for e in _read_list(root / rel) if _in_heldout(e) == want_heldout)

        with (root / "phone_prefixes.yaml").open(encoding="utf-8") as fh:
            prefixes = {k: tuple(v) for k, v in yaml.safe_load(fh).items()}
        return cls(
            split=split,
            kk_first_m=pick("names/kk_first_m.txt"),
            kk_first_f=pick("names/kk_first_f.txt"),
            kk_surname=pick("names/kk_surname.txt"),
            ru_first_m=pick("names/ru_first_m.txt"),
            ru_first_f=pick("names/ru_first_f.txt"),
            ru_surname=pick("names/ru_surname.txt"),
            en_first=pick("names/en_first.txt"),
            en_surname=pick("names/en_surname.txt"),
            streets_kk=pick("streets_kk.txt"),
            cities_kz=pick("cities_kz.txt"),
            orgs=pick("orgs.txt"),
            codenames=pick("codenames.txt"),
            phone_prefixes=prefixes,
        )


def _expand_prefix(pattern: str, rng: random.Random) -> str:
    """Expand a prefix pattern such as ``70[0-8]`` into concrete digits."""
    out = []
    for m in re.finditer(r"\[(\d)-(\d)\]|(\d)", pattern):
        if m.group(3) is not None:
            out.append(m.group(3))
        else:
            out.append(str(rng.randint(int(m.group(1)), int(m.group(2)))))
    return "".join(out)


def _feminine(surname: str) -> str:
    return surname + "а" if surname.endswith(("ов", "ев", "ёв", "ин")) else surname


class ValueFactory:
    """Draws entity values from ``pools`` with ``rng``. Heldout pools also use heldout IIN serials."""

    def __init__(self, pools: ValuePools, rng: random.Random) -> None:
        self.pools = pools
        self.rng = rng
        self._heldout = pools.split == "heldout"

    # Helpers

    def _digits(self, n: int) -> str:
        return "".join(self.rng.choices("0123456789", k=n))

    def _key(self, lang: str) -> str:
        """Concrete language for a template language; ``mixed`` picks one at random."""
        return self.rng.choice(("kk", "ru", "en")) if lang == "mixed" else lang

    def _maybe_lower(self, text: str) -> str:
        return text.lower() if self.rng.random() < 0.3 else text

    # Names

    def person(self, lang: str, script: str = "cyrl") -> str:
        """A person name. ``script="latn"`` gives a Latin form (transliterated for kk and ru)."""
        r = self.rng
        p = self.pools
        if lang == "mixed":
            lang = "en" if script == "latn" else r.choice(("kk", "ru"))
        female = r.random() < 0.5
        if lang == "en":
            name = f"{r.choice(p.en_first)} {r.choice(p.en_surname)}"
        elif lang == "ru":
            first = r.choice(p.ru_first_f if female else p.ru_first_m)
            surname = r.choice(p.ru_surname)
            name = f"{first} {_feminine(surname) if female else surname}"
        elif lang == "kk":
            first = r.choice(p.kk_first_f if female else p.kk_first_m)
            surname = r.choice(p.kk_surname)
            surname = _feminine(surname) if female else surname
            if r.random() < 0.3:
                patronymic = r.choice(p.kk_first_m) + ("қызы" if female else "ұлы")
                name = f"{first} {patronymic} {surname}"
            else:
                name = f"{first} {surname}"
        else:
            raise ValueError(f"unknown language {lang!r}")
        if lang != "en" and script == "latn":
            scheme = "ru_informal" if lang == "ru" else r.choice(("kk_latin_2021", "kk_informal"))
            name = transliterate(name, scheme, r)[0]
        return self._maybe_lower(name)

    def email(self, person: str) -> str:
        """An email address built from a person name, transliterated to lowercase ASCII."""
        latin, _ = transliterate(person, "kk_informal", self.rng)
        words = [re.sub(r"[^a-z]", "", w.lower()) for w in latin.split()]
        words = [w for w in words if w]
        if len(words) >= 2:
            local = f"{words[0]}.{words[-1]}"
        else:
            local = words[0] if words else "user"
        if self.rng.random() < 0.3:
            local += str(self.rng.randint(1, 99))
        return f"{local}@{self.rng.choice(_DOMAINS)}"

    def org(self, lang: str) -> str:
        key = self._key(lang)
        name = self.rng.choice(self.pools.orgs)
        return self.rng.choice(_ORG_FORMS[key]).format(n=name)

    # Addresses and dates

    def _house(self) -> str:
        r = self.rng
        n = r.randint(1, 150)
        kind = r.random()
        if kind < 0.3:
            return str(n)
        if kind < 0.55:
            return f"{n}/{r.randint(1, 99)}"
        if kind < 0.75:
            return f"{n}/{r.randint(1, 99)}k{r.randint(1, 6)}, {r.randint(1, 200)}"
        if kind < 0.9:
            return f"{n}, {r.randint(1, 300)}"
        return f"{n}-{r.randint(1, 300)}"

    def address(self, lang: str) -> str:
        r = self.rng
        street = r.choice(self.pools.streets_kk)
        city = r.choice(self.pools.cities_kz)
        micro = r.choice(_MICRODISTRICTS)
        house = self._house()
        forms = {
            "kk": (
                f"{city} қаласы, {street} көшесі, {house}",
                f"{street} көшесі, {house}",
                f"{micro} шағын ауданы, {house}",
                f"{city} қ., {street} к., {house}",
            ),
            "ru": (
                f"г. {city}, ул. {street}, д. {house}",
                f"ул. {street}, {house}",
                f"мкр {micro}, {house}",
                f"{city}, {street} улица, {house}",
            ),
            "en": (
                f"{house} {street} Street, {city}",
                f"{street} St., {house}, {city}",
                f"{house} {street} Ave, {city}",
            ),
        }
        return r.choice(forms[self._key(lang)])

    def date(self, lang: str) -> str:
        r = self.rng
        d = r.randint(1, 28)
        m = r.randint(1, 12)
        y = r.randint(1960, 2026)
        if r.random() < 0.45:
            return r.choice((f"{d:02d}.{m:02d}.{y}", f"{d}.{m}.{y}", f"{d:02d}/{m:02d}/{y}", f"{y}-{m:02d}-{d:02d}"))
        key = self._key(lang)
        if key == "ru":
            return f"{d} {_RU_MONTHS[m - 1]} {y} г."
        if key == "kk":
            return f"{d} {_KK_MONTHS[m - 1]} {y} ж."
        return r.choice((f"{_EN_MONTHS[m - 1]} {d}, {y}", f"{d} {_EN_MONTHS[m - 1]} {y}"))

    # Financial figures and contract/project names

    def _amount(self) -> str:
        r = self.rng
        value = r.randint(100, 9_999_999)
        sep = r.choice((" ", " ", ""))
        text = f"{value:,}".replace(",", sep)
        if r.random() < 0.2:
            text += f",{r.randint(0, 99):02d}"
        return text

    def financial(self, lang: str, bare: bool = False) -> str:
        """An amount with a currency, or a bare amount when ``bare`` is True."""
        r = self.rng
        amount = self._amount()
        if bare:
            return amount
        if r.random() < 0.2:
            small = str(r.randint(1, 950)) if r.random() < 0.6 else f"{r.randint(1, 99)},{r.randint(0, 9)}"
            return r.choice(_SCALE_FORMS).format(n=small)
        return r.choice(_CURRENCY_FORMS[self._key(lang)]).format(n=amount)

    def contract_id(self, lang: str) -> str:
        r = self.rng
        n = r.randint(1, 999)
        y = r.randint(2015, 2026)
        if self._key(lang) == "en":
            suffix = r.choice(_CONTRACT_SUFFIXES["latn"])
            forms = (f"No. {suffix}-{y}/{n:03d}", f"No. CT-{y}-{n:04d}", f"No. {n}/{suffix}", f"No. {suffix}/{n}-{y}")
        else:
            suffix = r.choice(_CONTRACT_SUFFIXES["cyrl"])
            letter = r.choice("АБВГ")
            forms = (
                f"№ {n}/{y}-{suffix}", f"№{n}-{suffix}",
                f"№ {n}{letter}/{y}", f"№ {suffix}-{y}/{n}", f"№ {n}-{letter}",
            )
        return r.choice(forms)

    def project(self) -> str:
        name = self.rng.choice(self.pools.codenames)
        if self.rng.random() < 0.3:
            name = f"{name}-{self.rng.randint(1, 99)}"
        return name

    # Identifiers

    def iin(self) -> str:
        value = make_iin(self.rng, heldout=self._heldout)
        if self.rng.random() < 0.2:
            return f"{value[:6]} {value[6:]}"
        return value

    def bin(self) -> str:
        value = make_bin(self.rng)
        if self.rng.random() < 0.2:
            return f"{value[:4]} {value[4:8]} {value[8:]}"
        return value

    def phone(self, kind: str | None = None) -> str:
        """A phone number. ``kind``: kz_mobile, kz_landline, ru_mobile or intl; None picks one."""
        r = self.rng
        if kind is None:
            kind = r.choices(("kz_mobile", "kz_landline", "ru_mobile", "intl"), weights=(6, 1, 2, 1))[0]
        if kind == "intl":
            return r.choice((
                f"+1 {self._digits(3)} {self._digits(3)} {self._digits(4)}",
                f"+44 20 {self._digits(4)} {self._digits(4)}",
                f"+49 {self._digits(3)} {self._digits(7)}",
            ))
        if kind not in ("kz_mobile", "kz_landline", "ru_mobile"):
            raise ValueError(f"unknown phone kind {kind!r}")
        prefix = _expand_prefix(r.choice(self.pools.phone_prefixes[kind]), r)
        national = prefix + self._digits(10 - len(prefix))
        a, b, c, e = national[:3], national[3:6], national[6:8], national[8:10]
        return r.choice((
            f"+7 {a} {b}-{c}-{e}",
            f"+7 ({a}) {b}-{c}-{e}",
            f"8 ({a}) {b} {c} {e}",
            f"8-{a}-{b}-{c}-{e}",
            f"8 {a} {b} {c} {e}",
            f"8{national}",
            f"+7{national}",
        ))

    def iban(self) -> str:
        """A Kazakh IBAN (KZ, 20 characters) with valid mod-97 check digits."""
        r = self.rng
        bank = self._digits(3)
        account = ("KZT" + self._digits(10)) if r.random() < 0.5 else self._digits(13)
        bban = bank + account
        remainder = int("".join(str(int(ch, 36)) for ch in bban + "KZ00")) % 97
        iban = f"KZ{98 - remainder:02d}{bban}"
        if r.random() < 0.5:
            return " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))
        return iban

    def card(self) -> str:
        """A Luhn-valid card number for visa, mastercard, mir or amex."""
        r = self.rng
        brand = r.choice(("visa", "mastercard", "mir", "amex"))
        if brand == "visa":
            prefix, length = "4", 16
        elif brand == "mastercard":
            prefix, length = str(r.randint(51, 55)), 16
        elif brand == "mir":
            prefix, length = f"220{r.randint(0, 4)}", 16
        else:
            prefix, length = r.choice(("34", "37")), 15
        body = prefix + self._digits(length - len(prefix) - 1)
        pan = body + next(str(d) for d in range(10) if luhn_ok(body + str(d)))
        if r.random() < 0.5:
            if length == 16:
                return f"{pan[:4]} {pan[4:8]} {pan[8:12]} {pan[12:]}"
            return f"{pan[:4]} {pan[4:10]} {pan[10:]}"
        return pan

    def id_card(self) -> str:
        return self.rng.choice((f"№ {self._digits(9)}", self._digits(9), f"N{self._digits(8)}"))

    def passport(self) -> str:
        letters = "".join(self.rng.choices("ABCDEFGHKLMNPRSTUVXYZ", k=2))
        return self.rng.choice((f"N{self._digits(8)}", f"{letters}{self._digits(7)}"))

    def account(self) -> str:
        digits = self._digits(self.rng.randint(10, 20))
        if self.rng.random() < 0.3:
            return " ".join(digits[i:i + 4] for i in range(0, len(digits), 4))
        return digits

    # Hard negatives

    def bad_iin(self) -> str:
        """A 12-digit number with an IIN-shaped layout but a wrong checksum digit."""
        valid = make_iin(self.rng, heldout=self._heldout)
        last = (int(valid[-1]) + self.rng.randint(1, 9)) % 10
        return valid[:-1] + str(last)

    def year(self) -> str:
        return str(self.rng.randint(1950, 2030))

    def quantity(self, lang: str) -> str:
        r = self.rng
        return f"{r.randint(1, 500)} {r.choice(_UNITS[self._key(lang)])}"

    def percent(self) -> str:
        r = self.rng
        n = r.randint(1, 99)
        return r.choice((f"{n}%", f"{n} %", f"{n},{r.randint(1, 9)} %"))

    def city(self) -> str:
        return self.rng.choice(self.pools.cities_kz)

    def job_title(self, lang: str) -> str:
        return self.rng.choice(_JOBS[self._key(lang)])

    def version(self) -> str:
        r = self.rng
        a, b, c = r.randint(0, 9), r.randint(0, 20), r.randint(0, 30)
        return r.choice((f"v{a}.{b}.{c}", f"{a}.{b}.{c}", f"{a}.{b}.{c}-beta", f"v{a}.{b}"))
