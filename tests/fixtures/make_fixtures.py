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


def _nerel_ann() -> str:
    lines: list[str] = []
    for n, (etype, surface, fragments) in enumerate(NEREL_ENTITIES, 1):
        if fragments is None:
            start = NEREL_TEXT.index(surface)
            offs = f"{start} {start + len(surface)}"
        else:
            pieces = []
            cursor = 0
            for frag in fragments:
                start = NEREL_TEXT.index(frag, cursor)
                pieces.append(f"{start} {start + len(frag)}")
                cursor = start + len(frag)
            offs = ";".join(pieces)
        lines.append(f"T{n}\t{etype} {offs}\t{surface}")
    lines.append("R1\tOwner Arg1:T1 Arg2:T3")
    return "\n".join(lines) + "\n"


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
    print(f"wrote fixtures under {RAW}")
