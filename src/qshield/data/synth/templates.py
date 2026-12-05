"""Synthetic templates: load ``{name:TYPE}`` templates and render them into span-annotated examples."""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from qshield.data.schema import Example, Span
from qshield.data.synth.values import ValueFactory
from qshield.labels import ALL_LABELS
from qshield.text.script import detect_script
from qshield.text.tokenize import make_example

# Slot type -> model label. None marks a slot that is never labelled (a negative or rule-only value).
SLOT_LABELS: dict[str, str | None] = {
    "person": "PERSON",
    "org": "ORG",
    "address": "ADDRESS",
    "date": "DATE",
    "dob": "DATE",
    "financial": "FINANCIAL_FIGURE",
    "financial_bare": "FINANCIAL_FIGURE",
    "contract": "CONTRACT_ID",
    "project": "PROJECT",
    "iin": "NUM_ID",
    "bin": "NUM_ID",
    "phone": "NUM_ID",
    "iban": "NUM_ID",
    "card": "NUM_ID",
    "id_card": "NUM_ID",
    "passport": "NUM_ID",
    "account": "NUM_ID",
    "email": None,
    "city": None,
    "year": None,
    "quantity": None,
    "percent": None,
    "job": None,
    "version": None,
    "bad_iin": None,
}

# {name:TYPE} or {name:TYPE|keyword}. The keyword is rendered before the value, and the span covers it.
_SLOT_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*):([a-z_]+)(?:\|([^{}|]+))?\}")
_SPLITS = ("train", "heldout")
_LANGS = ("kk", "ru", "en", "mixed")


@dataclass(frozen=True)
class Template:
    id: str
    lang: str
    split: str
    text: str
    is_hard_negative: bool


def _validate(t: Template) -> None:
    if t.split not in _SPLITS:
        raise ValueError(f"template {t.id}: unknown split {t.split!r}")
    names: set[str] = set()
    labelled = 0
    for name, slot_type, keyword in _SLOT_RE.findall(t.text):
        if name in names:
            raise ValueError(f"template {t.id}: duplicate slot name {name!r}")
        names.add(name)
        if slot_type not in SLOT_LABELS:
            raise ValueError(f"template {t.id}: unknown slot type {slot_type!r}")
        if keyword and not keyword.strip():
            raise ValueError(f"template {t.id}: empty keyword in slot {name!r}")
        if slot_type == "contract" and not keyword:
            raise ValueError(f"template {t.id}: contract slot {name!r} needs a keyword prefix")
        if SLOT_LABELS[slot_type] is not None:
            labelled += 1
    if t.is_hard_negative and labelled:
        raise ValueError(f"template {t.id}: hard negatives must not contain labelled slots")
    if not t.is_hard_negative and not labelled:
        raise ValueError(f"template {t.id}: positive templates need at least one labelled slot")


def load_templates(directory: str | Path, lang: str, split: str) -> list[Template]:
    """Load ``<directory>/<lang>.yaml`` and return the templates of ``split``.

    The file is a list of mappings with keys ``id``, ``split``, ``hard_negative`` and ``text``.
    Every template is validated, whichever split it belongs to.
    """
    if lang not in _LANGS:
        raise ValueError(f"unknown language {lang!r}")
    path = Path(directory) / f"{lang}.yaml"
    with path.open(encoding="utf-8") as fh:
        items = yaml.safe_load(fh) or []
    templates = []
    for item in items:
        t = Template(
            id=str(item["id"]),
            lang=lang,
            split=str(item["split"]),
            text=str(item["text"]),
            is_hard_negative=bool(item["hard_negative"]),
        )
        _validate(t)
        if t.split == split:
            templates.append(t)
    return templates


def _script_for(lang: str, rng: random.Random) -> str:
    """Script for a generated person name in a template of language ``lang``."""
    if lang == "en":
        return "latn"
    if lang == "ru":
        return "cyrl" if rng.random() < 0.9 else "latn"
    if lang == "kk":
        return "cyrl" if rng.random() < 0.75 else "latn"
    return rng.choice(("cyrl", "latn"))


def _value(slot_type: str, factory: ValueFactory, lang: str) -> str:
    makers: dict[str, Callable[[], str]] = {
        "org": lambda: factory.org(lang),
        "address": lambda: factory.address(lang),
        "date": lambda: factory.date(lang),
        "dob": lambda: factory.date(lang),
        "financial": lambda: factory.financial(lang, bare=False),
        "financial_bare": lambda: factory.financial(lang, bare=True),
        "contract": lambda: factory.contract_id(lang),
        "project": factory.project,
        "iin": factory.iin,
        "bin": factory.bin,
        "phone": factory.phone,
        "iban": factory.iban,
        "card": factory.card,
        "id_card": factory.id_card,
        "passport": factory.passport,
        "account": factory.account,
        "city": factory.city,
        "year": factory.year,
        "quantity": lambda: factory.quantity(lang),
        "percent": factory.percent,
        "job": lambda: factory.job_title(lang),
        "version": factory.version,
        "bad_iin": factory.bad_iin,
    }
    return makers[slot_type]()


def render(template: Template, factory: ValueFactory, rng: random.Random) -> Example:
    """Fill every slot of ``template`` and return a span-annotated synthetic example.

    ``{name:email}`` reuses the most recent ``person`` value in the same template, or draws a new
    person when there is none. Labelled slots become spans; the rest are plain text.
    A ``|keyword`` prefix is rendered before the value with one space, and the span covers it.
    """
    text_template = template.text
    pieces: list[str] = []
    spans: list[Span] = []
    length = 0
    cursor = 0
    last_person: str | None = None

    def add(piece: str) -> None:
        nonlocal length
        pieces.append(piece)
        length += len(piece)

    for match in _SLOT_RE.finditer(text_template):
        add(text_template[cursor:match.start()])
        cursor = match.end()
        slot_type = match.group(2)
        if slot_type == "person":
            value = factory.person(template.lang, _script_for(template.lang, rng))
            last_person = value
        elif slot_type == "email":
            person = last_person
            if person is None:
                person = factory.person(template.lang, _script_for(template.lang, rng))
            value = factory.email(person)
        else:
            value = _value(slot_type, factory, template.lang)
        label = SLOT_LABELS[slot_type]
        start = length
        keyword = match.group(3)
        if keyword:
            add(f"{keyword.strip()} ")
        add(value)
        if label is not None:
            spans.append(Span(start, length, label))
    add(text_template[cursor:])

    text = "".join(pieces)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return make_example(
        text,
        spans,
        id=f"synthetic-{template.id}-{digest}",
        lang=template.lang,
        script=detect_script(text),
        source="synthetic",
        is_synthetic=True,
        is_augmented=False,
        annotated_labels=ALL_LABELS,
        is_hard_negative=template.is_hard_negative,
    )
