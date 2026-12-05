from pathlib import Path

import pytest

from qshield.data.schema import Span
from qshield.data.sources.common import LoadStats
from qshield.data.sources.kaznerd import drop_bare_years, load_kaznerd
from qshield.data.sources.nerel import load_nerel
from qshield.labels import SOURCE_ANNOTATED

RAW = Path(__file__).resolve().parents[2] / "fixtures" / "raw"


@pytest.fixture
def fixture_kaznerd() -> Path:
    return RAW / "kaznerd"


@pytest.fixture
def fixture_nerel() -> Path:
    return RAW / "nerel"


def span_texts(ex) -> list[tuple[str, str]]:
    return [(ex.text[s.start : s.end], s.label) for s in ex.spans]


def test_kaznerd_mapping(fixture_kaznerd):
    exs = list(load_kaznerd(fixture_kaznerd, "train"))
    labels = {s.label for e in exs for s in e.spans}
    assert (
        labels <= {"PERSON", "ORG", "FINANCIAL_FIGURE", "DATE"}
        and "GPE" not in labels
    )


def test_kaznerd_example_fields(fixture_kaznerd):
    exs = list(load_kaznerd(fixture_kaznerd, "train"))
    assert [ex.id for ex in exs] == [
        "kaznerd-train-0",
        "kaznerd-train-1",
        "kaznerd-train-2",
    ]
    for ex in exs:
        assert ex.lang == "kk"
        assert ex.script == "cyrl"
        assert ex.source == "kaznerd"
        assert ex.is_synthetic is False and ex.is_augmented is False
        assert ex.annotated_labels == SOURCE_ANNOTATED["kaznerd"]


def test_kaznerd_bare_year_and_full_date(fixture_kaznerd):
    exs = list(load_kaznerd(fixture_kaznerd, "train"))
    # "2019 жылы" is a bare year and is dropped; the full date stays.
    assert span_texts(exs[0]) == [
        ("Самал Ботаева", "PERSON"),
        ("Жетісу Холдингі", "ORG"),
        ("5 миллион теңге", "FINANCIAL_FIGURE"),
    ]
    assert span_texts(exs[1]) == [("12 мамыр 2019", "DATE")]


def test_kaznerd_contact_is_o_not_num_id(fixture_kaznerd):
    # KazNERD CONTACT is not an identifier annotation (R41): the 11-digit phone and the email stay O.
    exs = list(load_kaznerd(fixture_kaznerd, "train"))
    assert span_texts(exs[2]) == []
    assert "NUM_ID" not in exs[2].annotated_labels
    assert all(s.label != "NUM_ID" for ex in exs for s in ex.spans)


def test_kaznerd_gpe_and_project_are_o(fixture_kaznerd):
    exs = list(load_kaznerd(fixture_kaznerd, "train"))
    all_texts = [t for ex in exs for t, _ in span_texts(ex)]
    assert "Алматыда" not in all_texts and "Сириус" not in all_texts


def test_bare_year_dropped():
    assert drop_bare_years("2019 жылы", [Span(0, 9, "DATE")]) == []
    assert drop_bare_years("12 мамыр 2019", [Span(0, 13, "DATE")]) == [
        Span(0, 13, "DATE")
    ]


def test_bare_year_variants_dropped_and_non_date_kept():
    assert drop_bare_years("2019", [Span(0, 4, "DATE")]) == []
    assert drop_bare_years("2019 ж.", [Span(0, 7, "DATE")]) == []
    assert drop_bare_years("2019", [Span(0, 4, "ORG")]) == [Span(0, 4, "ORG")]


def test_nerel_nested_flattened(fixture_nerel):
    ex = next(load_nerel(fixture_nerel, "train"))
    # fixture: ORGANIZATION "Банк ЦентрКредит" containing PERSON-free nested ORGANIZATION "ЦентрКредит"
    assert [ex.text[s.start : s.end] for s in ex.spans if s.label == "ORG"] == [
        "Банк ЦентрКредит"
    ]


def test_nerel_sentences_and_ids(fixture_nerel):
    exs = list(load_nerel(fixture_nerel, "train"))
    assert [ex.id for ex in exs] == ["nerel-train-doc1-0", "nerel-train-doc1-1"]
    for ex in exs:
        assert ex.lang == "ru"
        assert ex.script == "cyrl"
        assert ex.source == "nerel"
        assert ex.annotated_labels == SOURCE_ANNOTATED["nerel"]


def test_nerel_discontinuous_span_skipped(fixture_nerel):
    first, _ = list(load_nerel(fixture_nerel, "train"))
    assert all(label != "PERSON" for _, label in span_texts(first))


def test_nerel_mapping_and_bare_years(fixture_nerel):
    first, second = list(load_nerel(fixture_nerel, "train"))
    assert span_texts(first) == [
        ("Банк ЦентрКредит", "ORG"),
        ("12 мая 2019 года", "DATE"),
        ("5 000 000 тенге", "FINANCIAL_FIGURE"),
    ]
    assert span_texts(second) == [("Ерлан Мирзаев", "PERSON")]


def test_nerel_crlf_offsets_index_file_as_is(fixture_nerel):
    # The second sentence follows a CRLF; offsets must count both characters.
    _, second = list(load_nerel(fixture_nerel, "train"))
    assert second.text.startswith("Договор")
    assert span_texts(second) == [("Ерлан Мирзаев", "PERSON")]


def test_nerel_validation_split_reads_dev_directory(tmp_path):
    dev = tmp_path / "dev"
    dev.mkdir()
    (dev / "doc9.txt").write_bytes("Ерлан Мирзаев работает.".encode("utf-8"))
    (dev / "doc9.ann").write_bytes("T1\tPERSON 0 13\tЕрлан Мирзаев\n".encode("utf-8"))
    exs = list(load_nerel(tmp_path, "validation"))
    assert [ex.id for ex in exs] == ["nerel-validation-doc9-0"]
    assert span_texts(exs[0]) == [("Ерлан Мирзаев", "PERSON")]


def test_crossing_span_does_not_suppress_in_sentence_span(tmp_path):
    # ORG "открыл счёт. Ерлан Мирзаев" crosses the sentence boundary and is longer
    # than PERSON "Ерлан Мирзаев", which lies wholly inside the second sentence.
    # The crossing span must be dropped before flattening, so PERSON survives.
    (tmp_path / "train").mkdir()
    text = "Банк открыл счёт. Ерлан Мирзаев подписал договор."
    org = (text.index("открыл"), text.index("Мирзаев") + len("Мирзаев"))
    per = (text.index("Ерлан"), text.index("Мирзаев") + len("Мирзаев"))
    (tmp_path / "train" / "doc3.txt").write_bytes(text.encode("utf-8"))
    ann = (
        f"T1\tORGANIZATION {org[0]} {org[1]}\tоткрыл счёт. Ерлан Мирзаев\n"
        f"T2\tPERSON {per[0]} {per[1]}\tЕрлан Мирзаев\n"
    )
    (tmp_path / "train" / "doc3.ann").write_bytes(ann.encode("utf-8"))
    _, second = list(load_nerel(tmp_path, "train"))
    assert span_texts(second) == [("Ерлан Мирзаев", "PERSON")]


def test_nerel_misaligned_sentence_is_skipped_and_counted(tmp_path):
    # The DATE span [1, 3) cuts through the token "Первый", so the first
    # sentence cannot be aligned and is skipped; the second sentence is kept.
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "doc2.txt").write_bytes("Первый.  Второй.".encode("utf-8"))
    (tmp_path / "train" / "doc2.ann").write_bytes("T1\tDATE 1 3\tер\n".encode("utf-8"))
    stats = LoadStats()
    exs = list(load_nerel(tmp_path, "train", stats=stats))
    assert [ex.id for ex in exs] == ["nerel-train-doc2-1"]
    assert stats.kept == 1
    assert stats.skipped == 1
