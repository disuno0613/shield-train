"""Shared fixtures for the training package tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from qshield.data.schema import Example, Span, write_jsonl
from qshield.labels import ALL_LABELS
from qshield.text.tokenize import make_example

CONLL_LABELS = frozenset({"PERSON", "ORG"})

# (text, [(substring, label), ...], lang, script, source, annotated_labels)
Row = tuple[str, list[tuple[str, str]], str, str, str, frozenset[str]]


def _row(text: str, spans: list[tuple[str, str]], lang: str, script: str,
         source: str = "llm", annotated: frozenset[str] = ALL_LABELS) -> Row:
    return (text, spans, lang, script, source, annotated)


_TRAIN: list[Row] = [
    _row("Айгүл Серікқызы Астанада жұмыс істейді.", [("Айгүл Серікқызы", "PERSON")], "kk", "cyrl"),
    _row("«Қазақ Телеком» АҚ 2024 жылғы 5 мамырда шот ашты.",
         [("Қазақ Телеком", "ORG"), ("2024 жылғы 5 мамырда", "DATE")], "kk", "cyrl"),
    _row("Жеке куәлік нөмірі 880101300123 расталды.", [("880101300123", "NUM_ID")], "kk", "cyrl"),
    _row("Ержан Тоқтаров пен Самал Әбдіқызы кездесті.",
         [("Ержан Тоқтаров", "PERSON"), ("Самал Әбдіқызы", "PERSON")], "kk", "cyrl"),
    _row("Aigul Serikqyzy works at Ortas LLP since 5 May 2024.",
         [("Aigul Serikqyzy", "PERSON"), ("Ortas LLP", "ORG"), ("5 May 2024", "DATE")], "kk", "latn"),
    _row("Jeke kuälik nomeri 880101300123 rastaldy.", [("880101300123", "NUM_ID")], "kk", "latn"),
    _row("Иван Петров работает в компании Газпром с 2020 года.",
         [("Иван Петров", "PERSON"), ("Газпром", "ORG"), ("2020 года", "DATE")], "ru", "cyrl"),
    _row("Директор Анна Смирнова подписала договор 12 марта 2023 года.",
         [("Анна Смирнова", "PERSON"), ("12 марта 2023 года", "DATE")], "ru", "cyrl"),
    _row("ИНН 7701234567 указан в реквизитах ООО Ромашка.",
         [("7701234567", "NUM_ID"), ("ООО Ромашка", "ORG")], "ru", "cyrl"),
    _row("John Smith joined Acme Corp on 3 June 2021.",
         [("John Smith", "PERSON"), ("Acme Corp", "ORG"), ("3 June 2021", "DATE")], "en", "latn"),
    _row("Passport number 123456789 was verified by Maria Garcia.",
         [("123456789", "NUM_ID"), ("Maria Garcia", "PERSON")], "en", "latn"),
    _row("Ortas LLP hired Dana Lee in March 2022.",
         [("Ortas LLP", "ORG"), ("Dana Lee", "PERSON"), ("March 2022", "DATE")], "en", "latn"),
    _row("Нұрлан Бектасов 1 қаңтар 2023 жылы Ортас ЖШС-ге келді.",
         [("Нұрлан Бектасов", "PERSON"), ("1 қаңтар 2023 жылы", "DATE"), ("Ортас ЖШС", "ORG")],
         "kk", "cyrl"),
    _row("Петр Сидоров и ООО Альфа подписали акт.", [("Петр Сидоров", "PERSON"), ("ООО Альфа", "ORG")],
         "ru", "cyrl"),
    _row("Maria Garcia resigned on 4 April 2022.", [("Maria Garcia", "PERSON"), ("4 April 2022", "DATE")],
         "en", "latn"),
    _row("Зейнеп Қасымова 7 сәуір 2024 жылы 150000 теңге аударды.",
         [("Зейнеп Қасымова", "PERSON"), ("7 сәуір 2024 жылы", "DATE")], "kk", "cyrl"),
    _row("Оплата поступила 3 мая 2024 года от Ивана Петрова.",
         [("3 мая 2024 года", "DATE"), ("Ивана Петрова", "PERSON")], "ru", "cyrl"),
    _row("The board of Beta Systems met on 1 May 2023.",
         [("Beta Systems", "ORG"), ("1 May 2023", "DATE")], "en", "latn"),
    # Zero-span negatives from source llm.
    _row("Бұл мәтінде жеке деректер жоқ.", [], "kk", "cyrl"),
    _row("Бұл құжатта ешқандай атаулар көрсетілмеген.", [], "kk", "cyrl"),
    _row("Сегодня хорошая погода в городе.", [], "ru", "cyrl"),
]

_DEV: list[Row] = [
    _row("Дәулет Омаров 2 маусым 2024 жылы хат жіберді.",
         [("Дәулет Омаров", "PERSON"), ("2 маусым 2024 жылы", "DATE")], "kk", "cyrl"),
    _row("Dauylet Omarov sent a letter to Ortas LLP.",
         [("Dauylet Omarov", "PERSON"), ("Ortas LLP", "ORG")], "kk", "latn"),
    _row("Заявку подал Сергей Крылов, ИНН 5402123456.",
         [("Сергей Крылов", "PERSON"), ("5402123456", "NUM_ID")], "ru", "cyrl"),
    _row("Acme Corp renewed the contract on 9 July 2024.",
         [("Acme Corp", "ORG"), ("9 July 2024", "DATE")], "en", "latn"),
    _row("«Ортас ЖШС» 15 қыркүйек 2023 жылы тіркелді.",
         [("Ортас ЖШС", "ORG"), ("15 қыркүйек 2023 жылы", "DATE")], "kk", "cyrl"),
    _row("There are no named entities in this sentence.", [], "en", "latn"),
]

_TEST_REALISTIC: list[Row] = [
    _row("Aida Nurlanova joined Ortas LLP on 12 February 2024.",
         [("Aida Nurlanova", "PERSON"), ("Ortas LLP", "ORG"), ("12 February 2024", "DATE")], "kk", "latn"),
    _row("Самал Әбдіқызы 2024 жылғы 3 наурызда қол қойды.",
         [("Самал Әбдіқызы", "PERSON"), ("2024 жылғы 3 наурызда", "DATE")], "kk", "cyrl"),
    _row("Юрист Олег Волков согласовал документы 20 июня 2024 года.",
         [("Олег Волков", "PERSON"), ("20 июня 2024 года", "DATE")], "ru", "cyrl"),
    _row("Ticket 55443322 was opened by Liam Brown.",
         [("55443322", "NUM_ID"), ("Liam Brown", "PERSON")], "en", "latn"),
    _row("Компания Вектор получила номер 1234567890.",
         [("Вектор", "ORG"), ("1234567890", "NUM_ID")], "ru", "cyrl"),
    _row("Quarterly plan is ready for review.", [], "en", "latn"),
]

# Source conll2003 annotates only PERSON and ORG, so every other label is unannotated.
_TEST_CONLL2003: list[Row] = [
    _row("Reuters reported that Acme Corp bought Beta Inc.",
         [("Reuters", "ORG"), ("Acme Corp", "ORG"), ("Beta Inc", "ORG")], "en", "latn", "conll2003", CONLL_LABELS),
    _row("John Smith said on Monday that the deal was closed.", [("John Smith", "PERSON")],
         "en", "latn", "conll2003", CONLL_LABELS),
    _row("Maria Garcia met the board of Ortas LLP.", [("Maria Garcia", "PERSON"), ("Ortas LLP", "ORG")],
         "en", "latn", "conll2003", CONLL_LABELS),
    _row("Dana Lee will chair the meeting in London.", [("Dana Lee", "PERSON")],
         "en", "latn", "conll2003", CONLL_LABELS),
    _row("Shares of Beta Systems rose 3 percent on Tuesday.", [("Beta Systems", "ORG")],
         "en", "latn", "conll2003", CONLL_LABELS),
    _row("Liam Brown left Acme Corp in 2019.", [("Liam Brown", "PERSON"), ("Acme Corp", "ORG")],
         "en", "latn", "conll2003", CONLL_LABELS),
]


def _build(split: str, rows: list[Row]) -> list[Example]:
    examples: list[Example] = []
    for i, (text, spans, lang, script, source, annotated) in enumerate(rows, start=1):
        resolved = []
        for sub, label in spans:
            start = text.index(sub)
            resolved.append(Span(start, start + len(sub), label))
        examples.append(make_example(
            text,
            resolved,
            id=f"{split}-{i:03d}",
            lang=lang,
            script=script,
            source=source,
            is_synthetic=False,
            is_augmented=False,
            annotated_labels=annotated,
        ))
    return examples


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    """Write a small deterministic dataset in the build.py layout and return its directory."""
    write_jsonl(tmp_path / "train.jsonl", _build("train", _TRAIN))
    write_jsonl(tmp_path / "dev.jsonl", _build("dev", _DEV))
    write_jsonl(tmp_path / "test_realistic.jsonl", _build("test_realistic", _TEST_REALISTIC))
    write_jsonl(tmp_path / "test_conll2003.jsonl", _build("test_conll2003", _TEST_CONLL2003))
    return tmp_path
