# QShield detector: output format and golden set

For the engineer who builds the evaluation harness. Every model (CRF, perceptron, transformers) is evaluated through
the same function, so the harness does not depend on the model.

## 1. Detector

```
detect(text: str) -> list[Entity]
```

Reference implementation (run from the repo root, so `resources/` is found):

```python
from dataclasses import asdict
from pathlib import Path
from qshield.train.registry import load_predictor
from qshield.text.tokenize import pretokenize, bio_to_spans
from qshield.rules.engine import apply_rules

predictor = load_predictor(Path("models/<job-name>"))

def detect(text: str) -> list[dict]:
    tokens = pretokenize(text)
    tags = predictor.predict([[t.text for t in tokens]])[0]
    return [asdict(e) for e in apply_rules(text, bio_to_spans(tokens, tags))]
```

## 2. Output

```json
[
  {"start": 0, "end": 11, "type": "PERSON", "text": "Тестов Тест", "source": "model", "meta": {}},
  {"start": 17, "end": 29, "type": "IIN", "text": "990621412497", "source": "rule", "meta": {"is_bin": false}}
]
```

(For the input `Тестов Тест, ИИН 990621412497`. It shows the shape; a given model may answer differently.)

| Field | Meaning |
|---|---|
| `start`, `end` | Character offsets into the original text, `end` exclusive. Offsets count Unicode code points (Python), not bytes or UTF-16 units. |
| `type` | One of the types in section 3. |
| `text` | `text[start:end]`. |
| `source` | `model` or `rule`. Diagnostic only; do not score it. |
| `meta` | `IIN`: `is_bin`. `CARD`: `scheme`. A model-found `DATE`: `dob_context`. Otherwise `{}`. |

Entities are sorted by `start` and never overlap. There are no confidence scores.

## 3. Types

| Type | What to annotate |
|---|---|
| `PERSON` | Personal names, full or partial. Not job titles. |
| `ORG` | Companies, legal entities, government bodies. |
| `ADDRESS` | Street-level address, with city or postcode when part of it. Not a lone city or country. |
| `DATE` | Calendar dates. Not bare years or "yesterday". |
| `FINANCIAL_FIGURE` | Money amounts, including the currency. Not percentages. |
| `CONTRACT_ID` | Contract or document number **with its marker word**: `договор №123/45-К`. |
| `PROJECT` | Internal project or product codenames. |
| `IIN` | 12-digit IIN or BIN with a valid checksum. |
| `IBAN` | IBAN with a valid checksum. |
| `CARD` | Payment card number with a valid checksum. |
| `PHONE` | Phone number. |
| `DOC_NUMBER` | ID card or passport number. |
| `BANK_ACCOUNT` | Account number that is not an IBAN. |
| `EMAIL` | Email address. |
| `NUM_ID` | Any other identifier (including a 12-digit code with a bad checksum). |

The rules decide `DOC_NUMBER`, `BANK_ACCOUNT` and some `PHONE` values from nearby keywords. Without such a keyword the
answer is `NUM_ID`.

## 4. Golden set

JSONL, UTF-8, one example per line:

```json
{"id": "g-0001", "text": "Тестов Тест, ИИН 990621412497", "lang": "ru", "script": "cyrl", "entities": [{"start": 0, "end": 11, "type": "PERSON"}, {"start": 17, "end": 29, "type": "IIN"}]}
```

- `lang`: `kk`, `ru`, `en` or `mixed`. `script`: `cyrl`, `latn` or `mixed`.
- Offsets follow section 2. Entities must not overlap or include surrounding spaces.
- Boundaries must fall on token boundaries (`pretokenize`: letter runs, digit runs, single other characters), or no
  model can match them. Check every entity with `qshield.text.tokenize.spans_to_bio`, which raises on a bad boundary.
- Annotate every entity of every type in each text; an unlabelled one counts as a false positive.
- Include texts with no entities, with look-alikes (amounts, timestamps, order codes).
- Use invented people and numbers, not real personal data. Generate valid IIN values with
  `qshield.rules.validators.make_iin`.
- Do not copy texts from the training data.

## 5. Scoring

- **Strict:** a prediction is correct when `start`, `end` and `type` all match.
- **Leak recall (report it too):** the share of gold entities whose characters are all covered by predictions of any
  type. For a masking gateway this matters more than the exact type or boundary.
- Report precision, recall and F1 per type, micro-averaged, and sliced by `lang` and `script`.
- Report false positives per 1,000 tokens on the texts with no entities.

The training metrics in `metrics.json` score the model's own 8 labels (`NUM_ID` not yet split), so they are not
directly comparable with this harness.

## 6. Long texts

Transformer models read at most 256 subwords at a time. The predictor cuts longer input into consecutive windows, so
every word is read, but an entity that crosses a window edge may be split. Include a few long texts in the golden set.
