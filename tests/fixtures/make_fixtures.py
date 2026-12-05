"""Write the committed raw fixtures used by the source-loader tests.

Run once from the repo root:

    uv run python tests/fixtures/make_fixtures.py

Output goes to tests/fixtures/raw/<source>/ in each loader's raw layout. The
names are invented; no real people or organisations appear here. Re-running
must reproduce the committed bytes exactly.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

RAW = Path(__file__).resolve().parent / "raw"

CONLL_TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]

CONLL_TRAIN: list[tuple[list[str], list[str]]] = [
    (
        ["Tarvan", "Mirel", "joined", "Orbita", "Corp", "in", "Kalmara", "."],
        ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC", "O"],
    ),
    (
        ["Dorvik", "Sess", "visited", "Kalmara", "for", "the", "Zephyr", "Cup", "."],
        ["B-PER", "I-PER", "O", "B-LOC", "O", "O", "B-MISC", "I-MISC", "O"],
    ),
    (
        ["The", "Vesta", "Holding", "board", "met", "Tarvan", "Mirel", "."],
        ["O", "B-ORG", "I-ORG", "O", "O", "B-PER", "I-PER", "O"],
    ),
    (
        ["Orbita", "Corp", "signed", "a", "deal", "with", "Vesta", "Holding", "."],
        ["B-ORG", "I-ORG", "O", "O", "O", "O", "B-ORG", "I-ORG", "O"],
    ),
    (
        ["Rain", "fell", "near", "Morvale", "Bay", "."],
        ["O", "O", "O", "B-LOC", "I-LOC", "O"],
    ),
]

# Collection3 lines are "token TAG"; blank line between sentences.
COLLECTION3_TRAIN: list[list[tuple[str, str]]] = [
    [("Тарван", "B-PER"), ("Мирель", "I-PER"), ("переехал", "O"), ("в", "O"),
     ("Сарову", "B-LOC"), (".", "O")],
    [("Вика", "B-PER"), ("Нодова", "I-PER"), ("работает", "O"), ("в", "O"),
     ("ООО", "B-ORG"), ("Ветра", "I-ORG"), (".", "O")],
    [("Совет", "O"), ("ООО", "B-ORG"), ("Ветра", "I-ORG"), ("собрался", "O"), ("в", "O"),
     ("Сарове", "B-LOC"), (".", "O")],
    [("Ламир", "B-PER"), ("Варов", "I-PER"), ("подписал", "O"), ("договор", "O"),
     ("с", "O"), ("ООО", "B-ORG"), ("Лунный", "I-ORG"), (".", "O")],
    [("Утром", "O"), ("в", "O"), ("Сарове", "B-LOC"), ("прошёл", "O"),
     ("фестиваль", "O"), (".", "O")],
]

# Few-NERD lines are "token<TAB>coarse-fine" or "token<TAB>O"; IO tags.
FEWNERD_TRAIN: list[list[tuple[str, str]]] = [
    [("Tarvan", "person-other"), ("Mirel", "person-other"), ("works", "O"), ("at", "O"),
     ("Orbita", "organization-company"), ("Corp", "organization-company"), ("in", "O"),
     ("Kalmara", "location-city"), (".", "O")],
    [("Dorvik", "person-artist"), ("Sess", "person-artist"), ("sang", "O"), ("at", "O"),
     ("Zephyr", "event-sportsevent"), ("Cup", "event-sportsevent"), ("in", "O"),
     ("Kalmara", "location-city"), (".", "O")],
    [("Vesta", "organization-company"), ("Holding", "organization-company"), ("met", "O"),
     ("Tarvan", "person-other"), ("Mirel", "person-other"), (".", "O")],
]


def write_conll2003() -> None:
    tokens = [toks for toks, _ in CONLL_TRAIN]
    ner = [[CONLL_TAGS.index(t) for t in tags] for _, tags in CONLL_TRAIN]
    table = pa.table(
        {
            "tokens": pa.array(tokens, type=pa.list_(pa.string())),
            "ner_tags": pa.array(ner, type=pa.list_(pa.int64())),
        }
    )
    out = RAW / "conll2003" / "train"
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out / "train-00000-of-00001.parquet")


def _write_column_file(path: Path, sentences: list[list[tuple[str, str]]], sep: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for sentence in sentences:
        lines.extend(f"{tok}{sep}{tag}" for tok, tag in sentence)
        lines.append("")
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def write_collection3() -> None:
    _write_column_file(RAW / "collection3" / "train.txt", COLLECTION3_TRAIN, " ")


def write_fewnerd() -> None:
    _write_column_file(RAW / "fewnerd" / "train.txt", FEWNERD_TRAIN, "\t")


# KazNERD lines are "token TAG" with IOB2 tags over the KazNERD class names.
KAZNERD_TRAIN: list[list[tuple[str, str]]] = [
    [("Самал", "B-PERSON"), ("Ботаева", "I-PERSON"), ("2019", "B-DATE"), ("жылы", "I-DATE"),
     ("Жетісу", "B-ORGANISATION"), ("Холдингі", "I-ORGANISATION"), ("5", "B-MONEY"),
     ("миллион", "I-MONEY"), ("теңге", "I-MONEY"), (".", "O")],
    [("12", "B-DATE"), ("мамыр", "I-DATE"), ("2019", "I-DATE"), ("күні", "O"),
     ("Алматыда", "B-GPE"), (".", "O")],
    [("Байланыс", "O"), ("+77011234567", "B-CONTACT"), ("немесе", "O"),
     ("aidar@example.org", "B-CONTACT"), ("жобасы", "O"), ("Сириус", "B-PROJECT"), (".", "O")],
]

# NEREL: one brat document with CRLF between sentences, so offsets must be
# read with newline="" to index the file as-is. Entities are listed in the
# order they get T-ids; surfaces are located by str.index in the document.
NEREL_TEXT = (
    "Банк ЦентрКредит выдал кредит Самалу Ботаевой 12 мая 2019 года на 5 000 000 тенге."
    "\r\nДоговор подписал Ерлан Мирзаев."
)
# (type, surface, fragments) where fragments is None for a continuous span and a
# list of surface pieces for a discontinuous one.
NEREL_ENTITIES: list[tuple[str, str, list[str] | None]] = [
    ("ORGANIZATION", "Банк ЦентрКредит", None),
    ("ORGANIZATION", "ЦентрКредит", None),  # nested inside T1
    ("PERSON", "Самалу Ботаевой", ["Самалу", "Ботаевой"]),  # discontinuous: skipped
    ("DATE", "12 мая 2019 года", None),
    ("MONEY", "5 000 000 тенге", None),
    ("PERSON", "Ерлан Мирзаев", None),
]


def _brat_ann(text: str, entities: list[tuple[str, str, list[str] | None]]) -> str:
    lines: list[str] = []
    for n, (etype, surface, fragments) in enumerate(entities, 1):
        if fragments is None:
            start = text.index(surface)
            offs = f"{start} {start + len(surface)}"
        else:
            pieces = []
            cursor = 0
            for frag in fragments:
                start = text.index(frag, cursor)
                pieces.append(f"{start} {start + len(frag)}")
                cursor = start + len(frag)
            offs = ";".join(pieces)
        lines.append(f"T{n}\t{etype} {offs}\t{surface}")
    lines.append("R1\tOwner Arg1:T1 Arg2:T3")
    return "\n".join(lines) + "\n"


def _nerel_ann() -> str:
    return _brat_ann(NEREL_TEXT, NEREL_ENTITIES)


# Held-out test splits. They are separate invented sentences, so the builder's
# leakage checks have real train and test texts to compare.
COLLECTION3_TEST: list[list[tuple[str, str]]] = [
    [("Вика", "B-PER"), ("Варова", "I-PER"), ("вернулась", "O"), ("из", "O"),
     ("Сарова", "B-LOC"), (".", "O")],
    [("ООО", "B-ORG"), ("Ветра", "I-ORG"), ("открыло", "O"), ("офис", "O"), ("в", "O"),
     ("Сарове", "B-LOC"), (".", "O")],
]

FEWNERD_TEST: list[list[tuple[str, str]]] = [
    [("Kalmara", "location-city"), ("hosted", "O"), ("Orbita", "organization-company"),
     ("Corp", "organization-company"), ("summit", "O"), (".", "O")],
    [("Sess", "person-artist"), ("spoke", "O"), ("to", "O"), ("Tarvan", "person-other"), (".", "O")],
]

CONLL_TEST: list[tuple[list[str], list[str]]] = [
    (
        ["Mirel", "Dorvik", "visited", "Vesta", "Holding", "in", "Morvale", "."],
        ["B-PER", "B-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC", "O"],
    ),
    (["Orbita", "Corp", "hired", "Sess", "."], ["B-ORG", "I-ORG", "O", "B-PER", "O"]),
]

KAZNERD_TEST: list[list[tuple[str, str]]] = [
    [("Айгүл", "B-PERSON"), ("Қанатова", "I-PERSON"), ("2021", "B-DATE"), ("жылы", "I-DATE"),
     ("Сауран", "B-ORGANISATION"), ("Құрылысы", "I-ORGANISATION"), ("12", "B-MONEY"),
     ("миллион", "I-MONEY"), ("теңге", "I-MONEY"), (".", "O")],
    [("Байланыс", "O"), ("+77051234567", "B-CONTACT"), ("немесе", "O"),
     ("info@example.org", "B-CONTACT"), ("Алматыда", "B-GPE"), (".", "O")],
]

NEREL_TEST_TEXT = (
    "Компания ТоргСервис наняла Анну Белову 3 марта 2021 года за 12 000 000 рублей."
    "\r\nПротокол подписал Игорь Лаптев."
)
NEREL_TEST_ENTITIES: list[tuple[str, str, list[str] | None]] = [
    ("ORGANIZATION", "Компания ТоргСервис", None),
    ("PERSON", "Анну Белову", None),
    ("DATE", "3 марта 2021 года", None),
    ("MONEY", "12 000 000 рублей", None),
    ("PERSON", "Игорь Лаптев", None),
]


def write_test_splits() -> None:
    _write_column_file(RAW / "collection3" / "test.txt", COLLECTION3_TEST, " ")
    _write_column_file(RAW / "fewnerd" / "test.txt", FEWNERD_TEST, "\t")
    _write_column_file(RAW / "kaznerd" / "test.txt", KAZNERD_TEST, " ")
    table = pa.table(
        {
            "tokens": pa.array([toks for toks, _ in CONLL_TEST], type=pa.list_(pa.string())),
            "ner_tags": pa.array(
                [[CONLL_TAGS.index(t) for t in tags] for _, tags in CONLL_TEST],
                type=pa.list_(pa.int64()),
            ),
        }
    )
    conll_dir = RAW / "conll2003" / "test"
    conll_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, conll_dir / "test-00000-of-00001.parquet")
    nerel_dir = RAW / "nerel" / "test"
    nerel_dir.mkdir(parents=True, exist_ok=True)
    (nerel_dir / "doc1.txt").write_bytes(NEREL_TEST_TEXT.encode("utf-8"))
    (nerel_dir / "doc1.ann").write_bytes(_brat_ann(NEREL_TEST_TEXT, NEREL_TEST_ENTITIES).encode("utf-8"))


def write_kaznerd() -> None:
    _write_column_file(RAW / "kaznerd" / "train.txt", KAZNERD_TRAIN, " ")


def write_nerel() -> None:
    out = RAW / "nerel" / "train"
    out.mkdir(parents=True, exist_ok=True)
    (out / "doc1.txt").write_bytes(NEREL_TEXT.encode("utf-8"))
    (out / "doc1.ann").write_bytes(_nerel_ann().encode("utf-8"))


if __name__ == "__main__":
    write_conll2003()
    write_collection3()
    write_fewnerd()
    write_kaznerd()
    write_nerel()
    write_test_splits()
    print(f"wrote fixtures under {RAW}")
