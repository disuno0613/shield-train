# QShield Plan 1 — Data Foundation & Dataset Builder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local, reproducible pipeline that turns KazNERD, NEREL, Collection3, CoNLL-2003, Few-NERD, synthetic data,
transliteration and LLM-generated prompts into a versioned, sampled QShield NER dataset. It also delivers the rule
engine that types digit-based entities.

**Architecture:** A `src/qshield` package. Shared core: label vocabulary, pre-tokeniser, example schema. Rule engine
for numbers and emails. Per-source loaders that map labels into our schema. A seeded synthetic generator with
train/heldout value splits. Transliteration augmentation. A Bedrock prompt generator behind an injectable client.
A sampler that builds the final mix. One CLI entry point, `qshield build-dataset <config.yaml>`, writes JSONL splits
plus a dataset card.

**Tech Stack:** Python 3.12, uv, pytest, pyyaml, huggingface_hub, pyarrow, boto3 (Bedrock Runtime Converse API),
typer (CLI).

**Spec:** `docs/superpowers/specs/2026-12-05-multilingual-pii-ner-design.md` (sections 4, 5, 7). Plan 2 (AWS MLOps) and
plan 3 (trainers, evaluation, benchmark) follow and consume this plan's interfaces.

## Global Constraints

- Python pinned to **3.12** in `.python-version`; `requires-python = ">=3.11,<3.13"`. Plan 3's libraries (flair,
  python-crfsuite, gliner) lack 3.13 wheels.
- Model labels, exactly: `PERSON, ORG, ADDRESS, DATE, FINANCIAL_FIGURE, CONTRACT_ID, PROJECT, NUM_ID`. There is no `MONEY`.
- Rule types, exactly: `IIN` (with `is_bin`), `PHONE`, `IBAN`, `BANK_ACCOUNT`, `CARD`, `DOC_NUMBER`, `EMAIL`, `NUM_ID`.
- Tagging scheme: BIO (IOB2) over pre-tokeniser words.
- Every random operation takes an explicit `random.Random` or seed. The same config + seed must produce byte-identical output.
- **No real personal data in the repo.** Fixtures and tests use generated values only (e.g. IIN `990621412497`).
- Do not use HF loading scripts and do not pin an old `datasets`. Loaders read raw files or the Hub parquet conversion
  (`refs/convert/parquet`).
- Character offsets are Python `str` indices into `text`. `end` is exclusive.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Numbers glued to punctuation, letters or keywords**: `ИИН:990621412497,`, `+7(701)123-45-67`, `тел.87011234567`.
   The rules must find and type them with correct span boundaries (tests in Task 4/5).
2. **Dates and addresses that look like numbers**: `01.02.1985`, `6/45k3, 30`. They must never become PHONE or IIN.
   A model span labelled DATE or ADDRESS is never retyped by the rules (Task 5).
3. **Mixed or odd Unicode**: Latin lookalike letters inside Cyrillic words, NBSP or thin spaces inside digit groups,
   combining characters. The tokeniser and transliteration must not crash and must keep offsets exact (Tasks 2, 9).
4. **Empty, whitespace-only and very long (>2,000 char) texts** through the tokeniser, the rules and the builder
   (Tasks 2, 5, 13).
5. **LLM output edge cases**: an embedded value appears twice, contains regex-special characters (`+`, `(`, `.`), or is
   altered by the LLM. All occurrences are labelled, specials match literally, and altered prompts are dropped (Task 11).

---

## File Structure

```
pyproject.toml                         # deps, [project.scripts] qshield = "qshield.cli:app"
src/qshield/
  labels.py                            # label vocab, BIO tag list, per-source annotated labels
  text/tokenize.py                     # pretokenize, spans<->BIO
  data/schema.py                       # Example dataclass, JSONL io, text hash
  rules/validators.py                  # IIN/BIN/IBAN/Luhn/card scheme
  rules/patterns.py                    # phone/doc/account/email regexes, loaded from resources
  rules/engine.py                      # classify_number, apply_rules, candidate union, dob_context
  data/sources/common.py               # detokenize, bio->spans mapping helper
  data/sources/{kaznerd,nerel,collection3,conll2003,fewnerd}.py
  data/fetch.py                        # download raw sources to data/raw/
  data/translit.py                     # schemes + offset-preserving transliteration
  data/synth/values.py                 # value generators, train/heldout split
  data/synth/templates.py              # template loading + rendering to Examples
  data/llm_gen.py                      # Bedrock realistic-prompt generator
  data/unlabeled.py                    # Wikipedia corpus prep
  data/filters.py                      # unannotated-pattern prefilter
  data/sampling.py                     # mix builder
  data/build.py                        # orchestration + dataset card
  cli.py                               # typer app
resources/
  keywords.yaml  phone_prefixes.yaml
  names/{kk_first_m,kk_first_f,kk_surname,ru_first_m,ru_first_f,ru_surname,en_first,en_surname}.txt
  streets_kk.txt cities_kz.txt orgs.txt codenames.txt
  templates/{kk,ru,en,mixed}.yaml      # incl. hard-negative templates
configs/dataset/default.yaml  configs/dataset/smoke.yaml
tests/ (mirrors src) + tests/fixtures/
```

---

### Task 1: Project setup + label vocabulary + example schema

**Files:**
- Modify: `pyproject.toml`, `.python-version`; delete `main.py`
- Create: `src/qshield/__init__.py`, `src/qshield/labels.py`, `src/qshield/data/__init__.py`, `src/qshield/data/schema.py`
- Test: `tests/test_labels.py`, `tests/data/test_schema.py`

**Interfaces:**
- Produces:
  - `MODEL_LABELS: tuple[str, ...]` (order as in Global Constraints)
  - `BIO_TAGS: tuple[str, ...]` = `("O", "B-PERSON", "I-PERSON", ...)`
  - `TAG2ID: dict[str,int]`, `ID2TAG: dict[int,str]`
  - `RULE_TYPES: tuple[str, ...]`
  - `ALL_LABELS = frozenset(MODEL_LABELS)`
  - `SOURCE_ANNOTATED: dict[str, frozenset[str]]` = `{"kaznerd": {PERSON,ORG,DATE,FINANCIAL_FIGURE,NUM_ID}, "nerel": {PERSON,ORG,DATE,FINANCIAL_FIGURE}, "collection3": {PERSON,ORG}, "conll2003": {PERSON,ORG}, "fewnerd": {PERSON,ORG}, "synthetic": ALL_LABELS, "llm": ALL_LABELS}`
  - `schema.Span(start:int, end:int, label:str)` (frozen dataclass)
  - `schema.Example` dataclass with fields `id, text, tokens: list[str], token_offsets: list[tuple[int,int]], tags: list[str], spans: list[Span], lang: str ("kk"|"ru"|"en"|"mixed"), script: str ("cyrl"|"latn"|"mixed"), source: str, is_synthetic: bool, is_augmented: bool, annotated_labels: frozenset[str], is_hard_negative: bool = False`
  - `Example.to_json() -> dict`, `Example.from_json(d) -> Example`
  - `write_jsonl(path, examples)`, `read_jsonl(path) -> Iterator[Example]`
  - `text_hash(text) -> str`: sha1 of NFKC-lowercased text with whitespace collapsed

- [ ] **Step 1: Update `pyproject.toml`.** Use a `src/` layout via hatchling. Dependencies: `pyyaml, huggingface_hub, pyarrow, boto3, typer, tqdm`; dev group: `pytest`. Keep `gliner` out of base deps; it moves to plan 3. Set `.python-version` to `3.12`. Add `[project.scripts] qshield = "qshield.cli:app"`. Run `uv sync`.
- [ ] **Step 2: Write failing tests**

```python
def test_labels_exact():
    assert MODEL_LABELS == ("PERSON","ORG","ADDRESS","DATE","FINANCIAL_FIGURE","CONTRACT_ID","PROJECT","NUM_ID")
    assert "MONEY" not in MODEL_LABELS
    assert len(BIO_TAGS) == 17 and BIO_TAGS[0] == "O"
    assert ID2TAG[TAG2ID["B-ORG"]] == "B-ORG"

def test_source_annotated_subset():
    for labs in SOURCE_ANNOTATED.values(): assert labs <= ALL_LABELS

def test_jsonl_roundtrip(tmp_path):
    ex = Example(id="x1", text="Ali", tokens=["Ali"], token_offsets=[(0,3)], tags=["B-PERSON"],
                 spans=[Span(0,3,"PERSON")], lang="kk", script="latn", source="synthetic",
                 is_synthetic=True, is_augmented=False, annotated_labels=ALL_LABELS)
    write_jsonl(tmp_path/"a.jsonl", [ex]); assert list(read_jsonl(tmp_path/"a.jsonl")) == [ex]

def test_text_hash_normalises():
    assert text_hash("Ali  Bek") == text_hash("ali bek")
```

- [ ] **Step 3: Run `uv run pytest tests/test_labels.py tests/data/test_schema.py -v`.** Expected: FAIL (ImportError).
- [ ] **Step 4: Implement** `labels.py` and `schema.py` per Interfaces.
- [ ] **Step 5: Run the tests again.** Expected: PASS.
- [ ] **Step 6: Commit** with message `feat: project setup, label vocab, example schema`.

---

### Task 2: Pre-tokeniser and span↔BIO conversion

**Files:**
- Create: `src/qshield/text/__init__.py`, `src/qshield/text/tokenize.py`
- Test: `tests/text/test_tokenize.py`

**Interfaces:**
- Produces:
  - `Token(text:str, start:int, end:int)`
  - `pretokenize(text:str) -> list[Token]`
  - `spans_to_bio(tokens:list[Token], spans:list[Span]) -> list[str]`: raises `SpanAlignmentError` if a span boundary falls inside a token
  - `bio_to_spans(tokens, tags) -> list[Span]`: tolerates `I-` without a preceding `B-` (treats it as `B-`)
  - `make_example(text, spans, **meta) -> Example`: fills tokens, offsets and tags

Tokenisation rule: Unicode letters/marks run, or a run of digits, or any single other non-space character. Each is a
separate token: `№`, `@`, `+`, `(`, `)`, `/`, `-`, `.`, `,`. Whitespace (including NBSP ` ` and thin space
` `) separates tokens and is never part of one. The regex is
`[^\W\d_]+|\d+|[^\w\s]|_` with `re.UNICODE`, which treats combining marks as word characters.

- [ ] **Step 1: Write failing tests**

```python
def test_digits_and_punct_split():
    toks = pretokenize("ИИН:990621412497, тел +7(701)123-45-67")
    assert [t.text for t in toks] == ["ИИН",":","990621412497",",","тел","+","7","(","701",")","123","-","45","-","67"]

def test_offsets_exact_with_nbsp():
    text = "99 06 21"; toks = pretokenize(text)
    assert [(t.start,t.end) for t in toks] == [(0,2),(3,5),(6,8)]
    assert all(text[t.start:t.end] == t.text for t in toks)

def test_empty_and_whitespace():
    assert pretokenize("") == [] and pretokenize(" \n\t ") == []

def test_long_text():
    assert len(pretokenize("Ali Bek " * 500)) == 1000

def test_bio_roundtrip():
    text = "мен Aidar Nurlanov, ТОО Альфа"
    spans = [Span(4,18,"PERSON"), Span(20,29,"ORG")]
    toks = pretokenize(text); tags = spans_to_bio(toks, spans)
    assert tags == ["O","B-PERSON","I-PERSON","O","B-ORG","I-ORG"]
    assert bio_to_spans(toks, tags) == spans

def test_misaligned_span_raises():
    with pytest.raises(SpanAlignmentError): spans_to_bio(pretokenize("Almaty"), [Span(0,3,"ORG")])
```

- [ ] **Step 2: Run `uv run pytest tests/text -v`.** Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces. Span end offsets snap to token ends: `bio_to_spans` returns `Span(first.start, last.end, label)`.
- [ ] **Step 4: Run the tests again.** Expected: PASS.
- [ ] **Step 5: Commit** with message `feat: pre-tokeniser and BIO conversion`.

---

### Task 3: Number validators (IIN, BIN, IBAN, Luhn, card scheme)

**Files:**
- Create: `src/qshield/rules/__init__.py`, `src/qshield/rules/validators.py`
- Test: `tests/rules/test_validators.py`

**Interfaces:**
- Produces:
  - `iin_checksum_digit(first11:str) -> int | None`: `None` when both passes give 10
  - `is_valid_iin(d:str) -> bool`
  - `is_valid_bin(d:str) -> bool`
  - `is_valid_iban(s:str) -> bool`
  - `luhn_ok(d:str) -> bool`
  - `card_scheme(d:str) -> str | None`: returns `"visa"|"mastercard"|"mir"|"amex"|"unionpay"`, or `None` when no prefix+length match or Luhn fails
  - `make_iin(rng, heldout: bool=False) -> str` and `make_bin(rng) -> str`: generators, used by Task 10

Rules (spec 5.1 step 4):
- **IIN**: 12 digits; `YYMMDD` is a valid date; digit 7 ∈ 1–6 (1/2 → 1800s, 3/4 → 1900s, 5/6 → 2000s); checksum.
- **BIN**: 12 digits; `YYMM` is valid (MM 01–12); digit 5 ∈ {4,5,6}; checksum.
- **Checksum**: `s = Σ d_i·w_i mod 11` with w=1..11; if `s==10`, recompute with w=(3,4,5,6,7,8,9,10,11,1,2); if
  still 10 the number is invalid.
- **IBAN**: `KZ` + 18 alphanumerics (20 chars total) for KZ; generic IBAN length per country is out of scope, so
  any `[A-Z]{2}\d{2}[A-Z0-9]{11,30}` passing mod-97 == 1 also counts.
- **Card prefixes and lengths**:
  - visa: `4`, lengths {13,16,19}
  - mastercard: 51–55 or 2221–2720, length {16}
  - mir: 2200–2204, lengths 16–19
  - amex: 34/37, length {15}
  - unionpay: 62, lengths 16–19

- [ ] **Step 1: Write failing tests**

```python
def test_iin_worked_example():
    assert iin_checksum_digit("99062141249") == 7 and is_valid_iin("990621412497")
def test_iin_bad_checksum(): assert not is_valid_iin("990621412498")
def test_iin_bad_date(): assert not is_valid_iin("991321412497")
def test_bin_not_iin():
    rng = random.Random(1); b = make_bin(rng)
    assert is_valid_bin(b) and not is_valid_iin(b) and b[4] in "456"
def test_generated_iins_valid():
    rng = random.Random(0); assert all(is_valid_iin(make_iin(rng)) for _ in range(500))
def test_iban(): assert is_valid_iban("KZ86125KZT5004100100") and not is_valid_iban("KZ87125KZT5004100100")
def test_cards():
    assert card_scheme("4111111111111111") == "visa"
    assert card_scheme("2200000000000004") == "mir"
    assert card_scheme("4111111111111112") is None      # Luhn fails
    assert card_scheme("9111111111111110") is None      # Luhn-valid, unknown prefix
```

- [ ] **Step 2: Run `uv run pytest tests/rules/test_validators.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces. The test vectors were checked independently: the IBAN mod-97 is 1 (and 2
  for the altered one), and the card Luhn results are as asserted.
- [ ] **Step 4: Run the tests again.** Expected: PASS.
- [ ] **Step 5: Commit** with message `feat: IIN/BIN/IBAN/card validators`.

---

### Task 4: Pattern resources + `classify_number`

**Files:**
- Create: `resources/keywords.yaml`, `resources/phone_prefixes.yaml`, `src/qshield/rules/patterns.py`
- Test: `tests/rules/test_classify.py`

**Interfaces:**
- Consumes: Task 3 validators.
- Produces:
  - `normalize_number(raw:str) -> str`: strips whitespace (all Unicode spaces), `-`, `.`, `(`, `)`; keeps a leading `+`; uppercases letters
  - `NumberType = Literal["IBAN","CARD","IIN","PHONE","DOC_NUMBER","BANK_ACCOUNT","NUM_ID"]`
  - `classify_number(raw:str, context:str="") -> tuple[NumberType, dict]`: dict holds `is_bin` for IIN and `scheme` for CARD; `context` is the ±5-token window text
  - `load_keywords() -> dict[str, list[str]]`: keys `iin, phone, doc, account, card, iban, dob, contract`, values in kk/ru/en (Cyrillic + Latin translit), lower-case
  - `EMAIL_RE: re.Pattern`

`phone_prefixes.yaml` holds the spec 5.1 step 4.5 lists:
- KZ mobile: `70[0-8], 747, 75[0-9], 76[0-4], 771, 77[5-8]`
- KZ landline: `7[12]`
- RU mobile: `9`

Classification order, first match wins:
1. IBAN
2. CARD
3. BIN (returns type `IIN`, `is_bin=True`)
4. IIN
5. PHONE
6. DOC_NUMBER: needs a doc keyword in context; `\d{9}`, `N\d{8}`, or `\d{10}` RU passport
7. BANK_ACCOUNT: needs an account keyword; 10–20 digits
8. NUM_ID

Bare `\d{12}` with a valid IIN checksum is IIN even without a keyword. A phone given as `7\d{10}` or `8\d{10}` needs no
keyword. Generic `+\d{10,15}` counts as PHONE only if the raw text starts with `+` or a phone keyword is in context.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("raw,ctx,want", [
    ("99 06 21 412 497", "", "IIN"),
    ("87 781 278 397", "", "PHONE"),           # notebook example: 8 + operator 778 + 7 digits
    ("8 777 123 45 67", "", "PHONE"),
    ("+7 (701) 123-45-67", "", "PHONE"),
    ("+7 727 250 00 00", "", "PHONE"),
    ("+44 20 7946 0958", "", "PHONE"),
    ("4111 1111 1111 1111", "", "CARD"),
    ("KZ86 125K ZT50 0410 0100", "", "IBAN"),
    ("N12345678", "паспорт", "DOC_NUMBER"),
    ("012345678", "удостоверение личности", "DOC_NUMBER"),
    ("012345678", "", "NUM_ID"),
    ("1234567890123", "номер счёта", "BANK_ACCOUNT"),
    ("990621412498", "", "NUM_ID"),            # bad checksum, no keyword
    ("2024", "", "NUM_ID"),
])
def test_classify(raw, ctx, want): assert classify_number(raw, ctx)[0] == want
```

```python
def test_bin_flag():
    t, meta = classify_number(make_bin(random.Random(3))); assert t == "IIN" and meta["is_bin"]
def test_email_re(): assert EMAIL_RE.search("write to a.b-c@corp.kz now").group() == "a.b-c@corp.kz"
```

- [ ] **Step 2: Run `uv run pytest tests/rules/test_classify.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement** `patterns.py` and the two YAML files per Interfaces. Keyword lists must contain at least:
  - iin: иин, ЖСН, iin, ИИН/БИН, бин
  - phone: тел, телефон, номер, моб, phone, call, ұялы
  - doc: удостоверение, уд.л, паспорт, жеке куәлік, passport, id card
  - account: счёт, счет, есеп шот, шот, account, IBAN
  - dob: родился, родилась, дата рождения, д.р., туған, туылған, date of birth, DOB, born
  - contract: договор, келісімшарт, contract, agreement, №
- [ ] **Step 4: Run the tests again.** Expected: PASS.
- [ ] **Step 5: Commit** with message `feat: number classification patterns and keywords`.

---

### Task 5: Rule engine (`apply_rules`): email, candidate union, retyping, dob_context

**Files:**
- Create: `src/qshield/rules/engine.py`
- Test: `tests/rules/test_engine.py`

**Interfaces:**
- Consumes: Task 2 `pretokenize`, Task 4 `classify_number`, `EMAIL_RE`, `load_keywords`.
- Produces:
  - `Entity(start:int, end:int, type:str, text:str, source:str ("model"|"rule"), meta:dict)`
  - `apply_rules(text:str, model_spans:list[Span], candidate_union:bool=True) -> list[Entity]`

Behaviour:
- Model spans of label `NUM_ID` are retyped with `classify_number(text[s:e], context)`. The context is the text of
  the 5 tokens on each side.
- Other model labels pass through unchanged as `type=label`.
- `DATE` gets `meta["dob_context"]=True` when a dob keyword appears within 5 tokens.
- Emails come from `EMAIL_RE` (`source="rule"`).
- **Candidate union**: candidate regex `(?:\+|KZ\d{2}|N)?\s?\d[\d\s\-\.\(\)]{6,30}[\dA-Z]` (case-insensitive). Trim
  trailing separators. A candidate is kept only if:
  - it does not overlap any model span or email, and
  - `classify_number` returns IBAN, CARD, IIN, PHONE, DOC_NUMBER or BANK_ACCOUNT (never NUM_ID).
- The output is sorted by start, with no overlaps. On overlap, a model span wins over a rule candidate.

- [ ] **Step 1: Write failing tests**

```python
TEXT = ("мен aidar nurlanov, айлык 250000 тг. наберите 87 781 278 397 или a.b@corp.kz. "
        "мой иин 99 06 21 412 497, туған күнім 01.02.1985, адрес: Altyn Orda 6/45k3, 30")

def test_union_finds_phone_and_iin_without_model():
    ents = apply_rules(TEXT, model_spans=[])
    types = {e.text: e.type for e in ents}
    assert types["87 781 278 397"] == "PHONE" and types["99 06 21 412 497"] == "IIN"
    assert types["a.b@corp.kz"] == "EMAIL"
    assert "01.02.1985" not in types and "6/45k3, 30" not in types   # dates/addresses never become numbers

def test_model_spans_win_and_are_retyped():
    s = TEXT.index("99 06"); d = TEXT.index("01.02"); a = TEXT.index("Altyn")
    ents = apply_rules(TEXT, [Span(s, s+16, "NUM_ID"), Span(d, d+10, "DATE"), Span(a, len(TEXT), "ADDRESS")])
    by = {e.type: e for e in ents}
    assert by["IIN"].source == "model" and by["DATE"].meta["dob_context"] is True
    assert by["ADDRESS"].text == "Altyn Orda 6/45k3, 30"
    assert not any(e.type == "PHONE" and e.start >= a for e in ents)

def test_glued_punctuation():
    ents = apply_rules("ИИН:990621412497, тел.87011234567", [])
    assert [(e.type, e.text) for e in ents] == [("IIN","990621412497"), ("PHONE","87011234567")]

def test_union_off_and_empty():
    assert apply_rules("наберите 87011234567", [], candidate_union=False) == []
    assert apply_rules("", []) == [] and apply_rules("x " * 2000, []) == []
```

- [ ] **Step 2: Run `uv run pytest tests/rules/test_engine.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement** `apply_rules` per Interfaces.
- [ ] **Step 4: Run the tests again.** Expected: PASS.
- [ ] **Step 5: Commit** with message `feat: rule engine with candidate union and dob context`.

---

### Task 6: Source-loader helpers + CoNLL-style loaders (CoNLL-2003, Collection3, Few-NERD)

**Files:**
- Create: `src/qshield/data/sources/__init__.py`, `common.py`, `conll2003.py`, `collection3.py`, `fewnerd.py`
- Test: `tests/data/sources/test_conll_like.py`, plus fixtures `tests/fixtures/conll2003.parquet` (5 rows written by
  the test's setup via pyarrow), `tests/fixtures/collection3.txt`, `tests/fixtures/fewnerd.txt`

**Interfaces:**
- Consumes: Task 1 schema and `SOURCE_ANNOTATED`; Task 2 `make_example`.
- Produces:
  - `detokenize(tokens:list[str]) -> tuple[str, list[tuple[int,int]]]`: joins with spaces, except none before `, . ; : ! ? ) ]` and closing quotes, and none after `( [` and opening quotes
  - `tagged_tokens_to_example(tokens, tags, mapping:dict[str,str|None], *, source, lang, id) -> Example | None`: maps source BIO labels through `mapping` (`None` → O), detokenises, rebuilds with `make_example`, and returns `None` when the spans don't survive re-tokenisation (round-trip check)
  - `load_conll2003(raw_dir, split) -> Iterator[Example]`
  - `load_collection3(raw_dir, split) -> Iterator[Example]`
  - `load_fewnerd(raw_dir, split) -> Iterator[Example]`

Each `Example` has `annotated_labels=SOURCE_ANNOTATED[source]` and `is_synthetic=False`. Script is `"cyrl"` for
Collection3 and `"latn"` for the others.

Mappings:
- CoNLL-2003: PER→PERSON, ORG→ORG, others→None. Tag ids 0..8 = O,B-PER,I-PER,B-ORG,I-ORG,B-LOC,I-LOC,B-MISC,I-MISC.
- Collection3: PER→PERSON, ORG→ORG, LOC→None.
- Few-NERD: coarse `person`→PERSON, `organization`→ORG, others→None. The file format is `token\tcoarse-fine` per line
  with blank lines between sentences; Few-NERD uses IO tags, so treat consecutive identical labels as one span.

- [ ] **Step 1: Write failing tests**

```python
def test_detokenize(): assert detokenize(["Hello", ",", "Ali", "(", "KZ", ")", "."])[0] == "Hello, Ali (KZ)."
def test_conll_mapping(fixture_conll):
    ex = next(load_conll2003(fixture_conll, "train"))
    assert {s.label for s in ex.spans} <= {"PERSON","ORG"} and ex.annotated_labels == frozenset({"PERSON","ORG"})
def test_fewnerd_io_merge(tmp_path):
    (tmp_path/"train.txt").write_text("Ali\tperson-other\nBek\tperson-other\nworks\tO\nat\tO\nKaspi\torganization-company\n\n", encoding="utf-8")
    ex = next(load_fewnerd(tmp_path, "train"))
    assert [(ex.text[s.start:s.end], s.label) for s in ex.spans] == [("Ali Bek","PERSON"),("Kaspi","ORG")]
def test_collection3_loc_dropped(fixture_c3):
    assert all(s.label != "LOC" for ex in load_collection3(fixture_c3, "train") for s in ex.spans)
```

- [ ] **Step 2: Run `uv run pytest tests/data/sources/test_conll_like.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces.
- [ ] **Step 4: Run the tests again.** Expected: PASS.
- [ ] **Step 5: Commit** with message `feat: CoNLL-2003, Collection3, Few-NERD loaders`.

---

### Task 7: KazNERD and NEREL loaders

**Files:**
- Create: `src/qshield/data/sources/kaznerd.py`, `nerel.py`
- Test: `tests/data/sources/test_kaznerd_nerel.py`, fixtures `tests/fixtures/kaznerd_train.txt` (CoNLL 2002
  `token tag` lines), `tests/fixtures/nerel/train/doc1.txt` + `doc1.ann` (brat)

**Interfaces:**
- Consumes: Task 6 `tagged_tokens_to_example`, Task 2 `make_example`.
- Produces:
  - `load_kaznerd(raw_dir, split) -> Iterator[Example]`, `KAZNERD_MAP: dict[str,str|None]`
  - `load_nerel(raw_dir, split) -> Iterator[Example]`, `NEREL_MAP`
  - `drop_bare_years(text, spans) -> list[Span]`: removes DATE spans matching `^\d{4}(\s*(ж\.?|жыл\w*|г\.?|год\w*))?$`

KazNERD mapping: PERSON→PERSON, ORGANISATION→ORG, MONEY→FINANCIAL_FIGURE, DATE→DATE, CONTACT→NUM_ID when the span has
≥7 digits (otherwise O). All other 20 classes, including PROJECT, map to O. Script `"cyrl"`.

NEREL: parse `T<id>\t<TYPE> <start> <end>[;<start> <end>]\t<text>` lines, skipping discontinuous (`;`) spans. Map
PERSON→PERSON, ORGANIZATION→ORG, MONEY→FINANCIAL_FIGURE, DATE→DATE. Flatten by keeping outermost mapped spans; on
overlap keep the longer one. Split each document into sentences on `(?<=[.!?])\s+(?=[A-ZА-ЯЁ])` and drop spans that
cross sentence boundaries. NEREL offsets index the `.txt` file as-is: open with `newline=""` so CRLF counts.

- [ ] **Step 1: Write failing tests**

```python
def test_kaznerd_mapping(fixture_kaznerd):
    exs = list(load_kaznerd(fixture_kaznerd, "train"))
    labels = {s.label for e in exs for s in e.spans}
    assert labels <= {"PERSON","ORG","FINANCIAL_FIGURE","DATE","NUM_ID"} and "GPE" not in labels
def test_bare_year_dropped():
    assert drop_bare_years("2019 жылы", [Span(0,9,"DATE")]) == []
    assert drop_bare_years("12 мамыр 2019", [Span(0,13,"DATE")]) == [Span(0,13,"DATE")]
def test_nerel_nested_flattened(fixture_nerel):
    ex = next(load_nerel(fixture_nerel, "train"))
    # fixture: ORGANIZATION "Банк ЦентрКредит" containing PERSON-free nested ORGANIZATION "ЦентрКредит"
    assert [ex.text[s.start:s.end] for s in ex.spans if s.label == "ORG"] == ["Банк ЦентрКредит"]
```

- [ ] **Step 2: Run the tests.** Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces.
- [ ] **Step 4: Run the tests again.** Expected: PASS.
- [ ] **Step 5: Commit** with message `feat: KazNERD and NEREL loaders`.

---

### Task 8: Raw data fetcher

**Files:**
- Create: `src/qshield/data/fetch.py`
- Test: `tests/data/test_fetch.py`

**Interfaces:**
- Produces:
  - `SOURCES: dict[str, SourceSpec]`, where `SourceSpec(repo_id:str, repo_type="dataset", revision:str, allow_patterns:list[str], gated:bool)`
  - `fetch(source:str, raw_root:Path, token:str|None) -> Path`: wraps `huggingface_hub.snapshot_download` and returns `raw_root/source`

Revisions: `refs/convert/parquet` for conll2003 and fewnerd; `main` for kaznerd (gated, token required), NEREL and
Collection3 raw files. The implementer inspects each repo's file listing (`HfApi().list_repo_files`) once and pins
`allow_patterns`. If a repo has neither raw files nor parquet, the fallback is the source's GitHub release URL
(NEREL: github.com/nerel-ds/NEREL; KazNERD: github.com/IS2AI/KazNERD). Loader input formats from Tasks 6–7 must match
what is fetched; adapt the loader's file reading, not its mapping.

- [ ] **Step 1: Write a failing test** that monkeypatches `snapshot_download` and asserts it is called with each
  `SourceSpec`'s fields, and that `fetch("kaznerd", p, token=None)` raises `ValueError("kaznerd is gated: HF token required")`.
- [ ] **Step 2: Run the test.** Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces.
- [ ] **Step 4: Run the test again.** Expected: PASS. Then run a manual check with a real token:
  `uv run python -c "from qshield.data.fetch import fetch; from pathlib import Path; [fetch(s, Path('data/raw'), token) for s in ['conll2003','fewnerd','collection3','nerel','kaznerd']]"`,
  then load 3 examples from each loader. Expected: no exceptions, and the label sets match Tasks 6–7.
- [ ] **Step 5: Commit** with message `feat: raw dataset fetcher`. Add `data/` to `.gitignore`.

---

### Task 9: Transliteration augmentation

**Files:**
- Create: `src/qshield/data/translit.py`
- Test: `tests/data/test_translit.py`

**Interfaces:**
- Produces:
  - `SCHEMES = ("kk_latin_2021", "kk_informal", "ru_gost", "ru_informal")`
  - `transliterate(text:str, scheme:str, rng:random.Random) -> tuple[str, list[int]]`: returns the new text and `offset_map` of length `len(text)+1`, mapping each old index to a new index
  - `translit_example(ex:Example, scheme:str, rng, entity_only:bool=False) -> Example`: remaps spans through `offset_map`, re-tokenises, sets `script="latn"` (or `"mixed"` if entity_only), `is_augmented=True`, and appends `id + f"#tl-{scheme}{'-ent' if entity_only else ''}"`
  - `lowercase_example(ex) -> Example`

Tables:
- `kk_latin_2021`: ә→ä, ғ→ğ, қ→q, ң→ñ, ө→ö, ұ→ū, ү→ü, һ→h, і→ı, ш→ş, ч→ç, ж→j, й→i, у→u, ы→y, х→h, ц→ts, щ→şş,
  я→ia, ю→iu, ё→io, ъ/ь→"". Preserve capitalisation of the first output char.
- `kk_informal`: same letters as spec 7.3, with each multi-option letter (ғ→g|gh, қ→k|q, ң→n|ng, ж→zh|j, х→kh|h,
  я→ya|ia, ю→yu|iu, ё→yo|e; й→i fixed) chosen **once per sentence** via `rng`.
- `ru_gost`: GOST 7.79-2000 system B.
- `ru_informal`: like kk_informal for Russian letters, with е→e and э→e.
- Any char not in the table (Latin, digits, punctuation, lookalikes) passes through unchanged.

- [ ] **Step 1: Write failing tests**

```python
def test_kk_informal_name():
    rng = random.Random(0)
    ex = make_example("Мен Айдар Нұрланов, Алматы.", [Span(4,18,"PERSON")], lang="kk", script="cyrl",
                      source="kaznerd", is_synthetic=False, is_augmented=False, annotated_labels=ALL_LABELS, id="k1")
    out = translit_example(ex, "kk_informal", rng)
    assert out.text[out.spans[0].start:out.spans[0].end] == "Aidar Nurlanov" and out.script == "latn"
def test_offsets_with_expansion():
    t, m = transliterate("Шұғыла", "kk_latin_2021", random.Random(0))
    assert t == "Şūğyla" and len(m) == 7 and m[-1] == len(t)
def test_entity_only_mixed():
    ex = make_example("Мен Айдар келдім", [Span(4,9,"PERSON")], lang="kk", script="cyrl", source="kaznerd",
                      is_synthetic=False, is_augmented=False, annotated_labels=ALL_LABELS, id="k2")
    out = translit_example(ex, "kk_informal", random.Random(0), entity_only=True)
    assert out.text.startswith("Мен Aidar") and out.script == "mixed"
def test_passthrough_lookalikes(): assert transliterate("Kaspi Банк 2024", "ru_gost", random.Random(0))[0] == "Kaspi Bank 2024"
```

- [ ] **Step 2: Run the tests.** Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces.
- [ ] **Step 4: Run the tests again.** Expected: PASS.
- [ ] **Step 5: Commit** with message `feat: offset-preserving transliteration`.

---

### Task 10: Synthetic value generators + templates

**Files:**
- Create: `src/qshield/data/synth/__init__.py`, `values.py`, `templates.py`
- Create resources: `resources/names/*.txt` (≥150 entries each kk list, ≥100 each ru/en), `streets_kk.txt` (≥150),
  `cities_kz.txt` (≥40), `orgs.txt` (≥200 base names), `codenames.txt` (≥200), `resources/templates/{kk,ru,en,mixed}.yaml`
  (≥60 positive and ≥30 hard-negative templates per language; mixed ≥60 positive), each template tagged `split: train|heldout` (~80/20)
- Test: `tests/data/synth/test_values.py`, `tests/data/synth/test_templates.py`

**Interfaces:**
- Consumes: Task 3 `make_iin`, `make_bin`; Task 2 `make_example`.
- Produces:
  - `ValuePools.load(resources_dir, split:"train"|"heldout") -> ValuePools`: each list is split deterministically
    80/20 by `sha1(entry) % 5 == 0 → heldout`
  - `ValueFactory(pools, rng)` with methods `person(lang, script) -> str`, `org(lang)`, `address(lang)`, `date(lang)`,
    `financial(lang, bare:bool)`, `contract_id(lang)`, `project()`, `iin()`, `bin()`, `phone(kind)`, `iban()`,
    `card()`, `id_card()`, `passport()`, `account()`, `email(person:str)`, plus hard-negative helpers
    `bad_iin()`, `year()`, `quantity(lang)`, `percent()`, `city()`, `job_title(lang)`, `version()`. Each returns a
    `str` with formatting noise drawn from `rng`: digit-group spacing variants, lower-casing names at p=0.3,
    `+7`/`8` phone prefixes.
  - `Template` with fields `id, lang, split, text, is_hard_negative`. The text uses `{slot:TYPE}` placeholders.
    Slot TYPE → label:
    - person→PERSON, org→ORG, address→ADDRESS, date/dob→DATE, financial/financial_bare→FINANCIAL_FIGURE,
      contract→CONTRACT_ID, project→PROJECT
    - iin/bin/phone/iban/card/id_card/passport/account→NUM_ID
    - email→no model label (emails are rule-only, kept as plain text)
    - city/year/quantity/percent/job/version/bad_iin→no label (negatives)
  - `load_templates(dir, lang, split) -> list[Template]`
  - `render(template, factory, rng) -> Example`: `source="synthetic"`, `is_synthetic=True`, `annotated_labels=ALL_LABELS`,
    `is_hard_negative=template.is_hard_negative`

- [ ] **Step 1: Write failing tests**

```python
def test_heldout_disjoint():
    tr, ho = ValuePools.load(RES, "train"), ValuePools.load(RES, "heldout")
    assert not set(tr.kk_surname) & set(ho.kk_surname) and len(ho.kk_surname) > 0
def test_render_labels_and_alignment():
    rng = random.Random(0); f = ValueFactory(ValuePools.load(RES, "train"), rng)
    t = Template(id="t1", lang="ru", split="train", is_hard_negative=False,
                 text="Клиент {p:person}, ИИН {i:iin}, тел. {t:phone}, email {e:email}, оклад {m:financial_bare}.")
    ex = render(t, f, rng)
    assert [s.label for s in ex.spans] == ["PERSON","NUM_ID","NUM_ID","FINANCIAL_FIGURE"]
    iin_text = ex.text[ex.spans[1].start:ex.spans[1].end]
    assert is_valid_iin(normalize_number(iin_text))
def test_hard_negative_has_no_spans():
    rng = random.Random(0); f = ValueFactory(ValuePools.load(RES, "train"), rng)
    ex = render(Template("n1","ru","train","Заказ {q:quantity}, ИИН-подобный {b:bad_iin}, в {c:city}, {y:year} год, рост {pc:percent}.", True), f, rng)
    assert ex.spans == [] and ex.is_hard_negative
def test_template_files_valid():
    for lang in ("kk","ru","en","mixed"):
        ts = load_templates(RES/"templates", lang, "train") + load_templates(RES/"templates", lang, "heldout")
        assert len(ts) >= 60 and any(t.split == "heldout" for t in ts)
```

- [ ] **Step 2: Run the tests.** Expected: FAIL.
- [ ] **Step 3: Write the resource files.** Hand-curate them:
  - Kazakh names with gendered surname endings (-ов/-ова/-ев/-ева, -ұлы/-қызы).
  - Templates in chat, document, HR, invoice and CV styles, per spec 7.2.
  - Mixed templates that switch language inside one sentence.
  No real people's personal data: use common names only, combined at random.
- [ ] **Step 4: Implement** `values.py` and `templates.py` per Interfaces.
- [ ] **Step 5: Run the tests again.** Expected: PASS.
- [ ] **Step 6: Commit** with message `feat: synthetic value generators and templates`.

---

### Task 11: LLM realistic-prompt generator (Bedrock)

**Files:**
- Create: `src/qshield/data/llm_gen.py`
- Test: `tests/data/test_llm_gen.py`

**Interfaces:**
- Consumes: Task 10 `ValueFactory`; Task 2 `make_example`.
- Produces:
  - `LLMClient` protocol with `complete(system:str, user:str) -> str`
  - `BedrockClient(model_id:str, region:str)` implementing it via `boto3.client("bedrock-runtime").converse`, with
    exponential backoff on `ThrottlingException`
  - `PromptSpec(lang, style, topic, values: list[tuple[str,str]])`: values are (label, value) pairs; `label=None`
    for email and negatives
  - `build_request(spec) -> tuple[str,str]`: the system and user prompt. It instructs the model to write one
    realistic user message to an AI assistant in `lang`/`style` about `topic`, to include **every value verbatim**,
    and to return only JSON `{"text": "..."}`.
  - `recover_spans(text, values) -> list[Span] | None`: `re.escape` literal match; labels **all** occurrences;
    returns `None` if any value is missing; drops overlaps in favour of the longer value
  - `generate(client, specs, rng, *, source="llm") -> Iterator[Example]`: skips unparsable JSON and `None` recoveries,
    counting them in `generate.stats`
  - `make_specs(factory, n, langs, styles, topics, rng, negative_share=0.2) -> list[PromptSpec]`

Styles and topics are lists in the config; train and test use disjoint lists (spec 7.5). `model_id` is a config value
with no default. The plan-2 operator sets it from `aws bedrock list-inference-profiles --region eu-central-1` (an
`eu.anthropic.*` Sonnet profile).

- [ ] **Step 1: Write failing tests** (with a fake client)

```python
class Fake:
    def __init__(self, out): self.out = out
    def complete(self, system, user): return self.out
def test_recover_all_occurrences_and_specials():
    text = "Позвоните +7 (701) 123-45-67, повторяю: +7 (701) 123-45-67"
    spans = recover_spans(text, [("NUM_ID", "+7 (701) 123-45-67")])
    assert len(spans) == 2 and all(text[s.start:s.end] == "+7 (701) 123-45-67" for s in spans)
def test_altered_value_dropped():
    assert recover_spans("Мой ИИН 990621412497", [("NUM_ID","99 06 21 412 497")]) is None
def test_generate_skips_bad_json():
    spec = PromptSpec("ru","chat","hr",[("PERSON","Айгерим Сапарова")])
    good = list(generate(Fake('{"text": "Напиши письмо для Айгерим Сапарова"}'), [spec], random.Random(0)))
    bad = list(generate(Fake("not json"), [spec], random.Random(0)))
    assert len(good) == 1 and good[0].source == "llm" and bad == []
```

- [ ] **Step 2: Run the tests.** Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces. Strip Markdown code fences before `json.loads`.
- [ ] **Step 4: Run the tests again.** Expected: PASS.
- [ ] **Step 5: Commit** with message `feat: Bedrock realistic prompt generator`.

---

### Task 12: Sampling (mix builder) + unannotated-pattern prefilter

**Files:**
- Create: `src/qshield/data/sampling.py`, `src/qshield/data/filters.py`
- Test: `tests/data/test_sampling.py`, `tests/data/test_filters.py`

**Interfaces:**
- Consumes: Task 1 `Example`, `text_hash`, `SOURCE_ANNOTATED`.
- Produces:
  - `MixConfig` dataclass, loaded from YAML:
    - `total:int`
    - `lang_mix: dict[str,float]`, keys `kk-cyrl, kk-latn, ru, en, mixed`
    - `alpha=0.5`
    - `source_cap=0.6`: max share of one source within a language bucket
    - `min_label_mentions=5000`, `max_upsample=5.0`
    - `negative_share=0.25`
    - `synthetic_cap=0.40`
    - `seed`
  - `InfeasibleMixError(ValueError)`, whose message lists the computed shares
  - `bucket_of(ex) -> str`: lang+script → mix key; `lang=="mixed"` → `"mixed"`
  - `build_mix(real:list[Example], synthetic:list[Example], cfg:MixConfig, exclude_hashes:set[str]) -> list[Example]`
  - `has_unannotated_pattern(ex) -> bool` (filters.py): True if the text matches a high-precision date regex, a
    money regex or an address-marker regex for a label **not** in `ex.annotated_labels`

`build_mix` algorithm (the tests don't fully determine it):

```
1. drop any example whose text_hash ∈ exclude_hashes (dev/test leakage), then dedup by text_hash
2. targets[b] = round(cfg.total * lang_mix[b])
3. for each bucket b:
     syn_b = synthetic examples in b (negatives included); real_b = real examples in b
     n_syn_b = min(len(syn_b), targets[b] if b == "mixed" else round(targets[b] * cfg.synthetic_cap))
     n_real_b = targets[b] - n_syn_b
     if n_real_b > 0 and not real_b: n_syn_b = min(len(syn_b), targets[b]); n_real_b = 0
     real draw: per-source weights w_s = n_s^alpha / Σ n^alpha, capped at source_cap and renormalised;
                draw round(n_real_b * w_s) per source without replacement
                (with replacement only once the source is exhausted)
     synthetic draw: hard negatives and other negatives so that negatives make up negative_share of the bucket
                (half hard), the rest positives, without replacement
4. total synthetic share > synthetic_cap + 0.01 → raise InfeasibleMixError(shares)
   (code-switched is fully synthetic and counts toward the cap)
5. upsample: for each real-annotated label (PERSON, ORG, DATE, FINANCIAL_FIGURE) with mentions < min_label_mentions,
   duplicate real examples containing it (random choice) until reaching the minimum or len×max_upsample.
   Labels only in synthetic data are never upsampled.
6. shuffle with Random(seed) and return
```

- [ ] **Step 1: Write failing tests** with tiny synthetic example factories (`mk(lang, script, source, labels,
  synthetic, hard_neg=False)`).

```python
def test_mix_respects_language_targets(): ...      # total=1000 → bucket sizes within ±1% of lang_mix
def test_temperature_reduces_dominance():
    # en: fewnerd 9000 ex, conll 1000 ex → share(conll) ≈ sqrt(1000)/(sqrt(1000)+sqrt(9000)) = 0.25 ± 0.03
def test_synthetic_cap_infeasible_raises():
    # mixed bucket 50% of total and synthetic_cap 0.4 → InfeasibleMixError, message contains "mixed"
def test_negative_share(): ...                     # zero-span examples ≈ 25% ±3% of synthetic portion
def test_exclude_hashes(): ...                     # an example with a text in exclude_hashes never appears
def test_deterministic(): assert build_mix(*args) == build_mix(*args)
def test_prefilter():
    ex = mk_text("Signed on 12 March 2021 by Ali", annotated={"PERSON","ORG"})
    assert has_unannotated_pattern(ex) and not has_unannotated_pattern(mk_text("Ali met Bek", annotated={"PERSON","ORG"}))
```

Write each `...` test with concrete fixtures and assertions matching its comment.

- [ ] **Step 2: Run the tests.** Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces and the algorithm.
- [ ] **Step 4: Run the tests again.** Expected: PASS.
- [ ] **Step 5: Commit** with message `feat: dataset mix sampling and prefilter`.

---

### Task 13: Builder orchestration, dataset card, unlabeled corpus, CLI

**Files:**
- Create: `src/qshield/data/build.py`, `src/qshield/data/unlabeled.py`, `src/qshield/cli.py`,
  `configs/dataset/default.yaml`, `configs/dataset/smoke.yaml`
- Test: `tests/data/test_build.py` (end-to-end on fixtures with the fake LLM client)

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `BuildConfig` (YAML) with fields:
    - `version`, `raw_root`, `out_root`, `resources_dir`, `seed`
    - `sources: list[str]`
    - `translit: {kk_share: 0.35, ru_share: 0.1, entity_only_share: 0.3, lowercase_share: 0.1}`
    - `synthetic: {per_label_mentions: 8000, negatives: int}`
    - `llm: {enabled, model_id, region, n_train, n_test, train_styles, train_topics, test_styles, test_topics}`
    - `mix: MixConfig`
    - `dev_fraction: 0.05`
  - `build_dataset(cfg, llm_client: LLMClient | None = None) -> Path`: writes `<out_root>/<version>/` with
    `train.jsonl`, `dev.jsonl`, `test_<source>.jsonl` per real source, `test_kk_latn.jsonl`, `test_synthetic.jsonl`,
    `test_realistic.jsonl`, `stats.json`, `README.md`
  - `build_unlabeled(langs, out_path, chars_per_lang:int, exclude_hashes:set[str], rng) -> Path`: streams
    `wikimedia/wikipedia` (`20231101.kk`/`.ru`/`.en`) via `huggingface_hub` parquet files, splits sentences,
    excludes hashes, and adds a kk_informal transliterated copy of kk text
  - CLI:
    - `qshield build-dataset CONFIG [--no-llm]`
    - `qshield build-unlabeled CONFIG`
    - `qshield check-rules "text"`: prints the `apply_rules(text, [])` output, for manual inspection

Order inside `build_dataset` (keeps dev and test free of leakage):
1. Load the real sources. Each source's own test split becomes `test_<source>`. Dev is `dev_fraction` of the train
   split, taken by hash.
2. Build `test_kk_latn` by transliterating `test_kaznerd`.
3. Render synthetic dev and test data from **heldout** pools and templates. Render synthetic train data from **train**
   pools and templates, with volume set by `per_label_mentions`.
4. LLM data: test prompts use heldout values, `test_styles` and `test_topics`; the train pool uses train values and
   train styles. With `--no-llm` or `llm.enabled: false`, skip this step and omit `test_realistic`.
5. Augment **train only**: transliteration and lowercasing.
6. `exclude_hashes` = hashes of all dev and test texts.
7. `build_mix(real_train + augmented, synthetic_train + llm_train, cfg.mix, exclude_hashes)`.
8. Write the JSONL files and `stats.json`: counts per split × label × lang × script × source, translit round-trip
   drops, LLM drop counts, the config, the seed, `git rev-parse HEAD`, and a sha256 of each file.
   `README.md` renders the stats as tables.

`smoke.yaml` uses the fixture directories, `total: 400` and `llm.enabled: false`. `default.yaml` uses the real raw
data, `total: 300000`, the spec's mix defaults and `llm.enabled: true`.

- [ ] **Step 1: Write failing tests**

```python
def test_smoke_build(tmp_path):
    cfg = load_build_config("configs/dataset/smoke.yaml", out_root=tmp_path)
    out = build_dataset(cfg, llm_client=FakeLLM())
    names = {p.name for p in out.iterdir()}
    assert {"train.jsonl","dev.jsonl","test_kk_latn.jsonl","test_synthetic.jsonl","stats.json","README.md"} <= names
    train = list(read_jsonl(out/"train.jsonl")); test_h = {text_hash(e.text) for f in out.glob("test_*.jsonl") for e in read_jsonl(f)}
    assert not {text_hash(e.text) for e in train} & test_h               # no leakage
    assert all(e.tags == spans_to_bio(pretokenize(e.text), e.spans) for e in train)   # tags consistent
    assert any(e.script == "latn" and e.lang == "kk" for e in train)    # transliteration applied
def test_deterministic(tmp_path):
    a = build_dataset(load_build_config("configs/dataset/smoke.yaml", out_root=tmp_path/"a"), llm_client=FakeLLM())
    b = build_dataset(load_build_config("configs/dataset/smoke.yaml", out_root=tmp_path/"b"), llm_client=FakeLLM())
    assert (a/"train.jsonl").read_bytes() == (b/"train.jsonl").read_bytes()
def test_cli_check_rules():
    r = CliRunner().invoke(app, ["check-rules", "иин 990621412497"]); assert "IIN" in r.output
```

- [ ] **Step 2: Run `uv run pytest tests/data/test_build.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces and the order above. Sort output by `id` before writing so the output is
  deterministic.
- [ ] **Step 4: Run the full suite: `uv run pytest -q`.** Expected: all PASS.
- [ ] **Step 5: Run a real local build without the LLM** after Task 8's fetch:
  `uv run qshield build-dataset configs/dataset/default.yaml --no-llm`. Expected: completes, and the label counts in
  `stats.json` show every one of the 8 labels > 0 in train and kk-latn > 0. Record the run time and output size in
  the commit message; plan 2 sizes the Processing instance from them.
- [ ] **Step 6: Commit** with message `feat: dataset builder orchestration, card, CLI`.

---

## Self-review notes (resolved inline)

- Spec 7.1 per-source masks → `SOURCE_ANNOTATED` (T1) plus the `annotated_labels` field. Loss masking itself is
  plan 3. The prefilter is in T12.
- Spec 7.2 held-out values → T10 hash split. Spec 7.3 → T9. Spec 7.4 → T12. Spec 7.5 → T11 and T13. Spec 7.6 → T13
  `build_unlabeled`. Spec 7.7 → T1 schema and T13.
- Spec 5 → T3–T5. Spec 8.1 tokeniser and detokenisation → T2 and T6. The spaCy and GLiNER tokenizer adapters are plan 3.
- Spec 9 regression set: the `apply_rules` tests in T5 seed it. Plan 3 adds the model-level regression fixtures.
