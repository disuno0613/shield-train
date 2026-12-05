# QShield: multilingual PII NER for the LLM gateway — design

Date: 2026-12-05
Status: draft, awaiting approval

## 1. Intent

QShield masks PII and corporate-sensitive data in prompts **before** they reach an LLM through the company's
LLM gateway. Prompts are in Kazakh, Russian, English, and frequently a mix of the three in one sentence, with
Kazakh written in both Cyrillic and Latin script.

The current solution (a third-party GLiNER checkpoint, `ardakshalkar/kazakh-trilingual-gliner-small`, plus regex)
has three problems:

- **Misses** Kazakh full names written in Latin script (e.g. "dias izdibayev").
- **Too many false positives**: it tags job titles as `contact`, single numbers like "30" as `contact`, cities, etc.
- **Digit types get confused**: phone numbers are tagged as IIN; the IIN regex `(?<!\d)\d{12}(?!\d)` misses
  IINs written with spaces (`99 06 21 412 497`); the model labels both phone and IIN as generic `contact`.

This project builds our own training pipeline so we control what the model is taught, and compares a broad set of
architectures on quality **and CPU latency**, since inference runs on CPU and latency is the key constraint.

## 2. Goals, non-goals, anti-goals

**Goals**
- A reproducible dataset builder (kk/ru/en + synthetic) with explicit label mapping and sampling.
- Training/experiment code for every candidate architecture (section 6), all evaluated identically.
- A rule engine for digit-based and pattern-based types (section 5) that, combined with the model, fixes the
  IIN/phone confusion.
- AWS MLOps: versioned data and artifacts, tracked experiments, one-command launching of each experiment.
- A comparison report: per-label/per-language F1, false-positive rate, CPU latency, model size.

**Non-goals**
- Developer/IT secrets (API keys, tokens, passwords, connection strings, IPs). Explicitly out of scope.
- Production serving of the gateway itself. We produce models + rules + benchmarks, not the gateway service.
- Fine-tuning existing NER checkpoints (GLiNER-pretrained, WikiNEuRal models, etc.). Transformers start from a
  **pretrained language encoder** with a freshly initialised NER head. Non-transformer models train from random init
  (optionally with static word vectors).

**Anti-goals** (would make this a failure even if it "works")
- Masking things that are not PII (standalone cities, percentages, years, job titles) at a high rate: the LLM
  becomes useless to users.
- A model that is accurate but too slow on CPU to sit in the gateway's request path.
- Labeling any number as IIN without a valid checksum.

## 3. Constraints

- Languages: Kazakh (Cyrillic + Latin), Russian, English, code-switched mixtures.
- Inference: CPU only. **Quality first**: a model is acceptable up to ~200 ms p95 for a 128-token prompt on the
  benchmark CPU instance (4 threads). Under that ceiling, quality decides. Latency only breaks ties and drives later
  optimisation (distillation, int8).
- Deliverable: **one recommended model + rule configuration**, backed by the full quality-vs-latency comparison.
- Deployment target: QShield runs as its own REST service (separate container/node). The runtime is Python, so the
  rule engine, pre-tokeniser and CRF decoding can be Python; the latency benchmark measures model + rules inside a
  Python process (the HTTP overhead itself is out of scope).
- No real gateway traffic is available for training or evaluation (see 7.5).
- Usage: **internal research**, so research-only licensed datasets (CoNLL-2003, NEREL) are allowed. Re-check licenses
  before any production use.
- Compute: AWS, EU region with GPU availability. Dataset building on CPU instances; training on GPU.
- Local project: `uv`-managed, Python package `qshield-train`.

## 4. Label schema

### 4.1 Model labels (BIO-tagged)

| Label | Covers | Not covered |
|---|---|---|
| `PERSON` | Personal names, full or partial, any script | Titles/positions ("ml engineer") |
| `ORG` | Companies, legal entities, government bodies | |
| `ADDRESS` | Street-level addresses: street, house, apt, optionally with city/postcode when part of the address | A standalone city/country/region ("I live in Almaty" → not tagged) |
| `DATE` | Calendar dates in any format | Bare years, relative time ("yesterday") |
| `FINANCIAL_FIGURE` | Any monetary amount: with currency ("250000 тг", "$5M") or a bare number in a clearly financial context ("выручка 5 млрд", "оклад 450 000") | Percentages; quantities that aren't money |
| `CONTRACT_ID` | Contract / internal document numbers with their contextual marker, e.g. "договор №123/45-К", "contract No. A-2024/17" | |
| `PROJECT` | Internal project / product codenames | Public, widely known product names |
| `NUM_ID` | Any number-like or alphanumeric identifier span (phones, IIN/BIN, IBAN, card, ID card, passport, account numbers), spaces/dashes/brackets included | Numbers that are quantities, years, prices |

`MONEY` is deliberately **not** a label; `FINANCIAL_FIGURE` replaces it.

`DATE` is tagged generically. Whether a date is masked (all dates vs. only birth dates) is a gateway policy
setting, not a model decision. To support a "birth dates only" policy, the rule engine adds a `dob_context` flag when
a birth keyword ("родился", "туған", "date of birth", "д.р.", "DOB", …) is within a small window.

### 4.2 Rule-engine types (section 5)

`IIN` (also BIN, flagged `is_bin`), `PHONE`, `IBAN`, `BANK_ACCOUNT`, `CARD`, `DOC_NUMBER` (ID card / passport),
`EMAIL`. Unclassified `NUM_ID` spans remain `NUM_ID`; whether they are masked is a policy setting (default: mask).

### 4.3 Final masked types

Table from the requirements + additions: ФИО→`PERSON`, ИИН→`IIN`, document number→`DOC_NUMBER`, phone→`PHONE`,
date of birth→`DATE`(+`dob_context`), address→`ADDRESS`, bank account→`IBAN`/`BANK_ACCOUNT`/`CARD`,
organisation→`ORG`, email→`EMAIL`, plus `FINANCIAL_FIGURE`, `CONTRACT_ID`, `PROJECT`.

## 5. Digit-based detection (approach A, chosen)

**Approach chosen: A** — the model detects text entities and a generic `NUM_ID` span; deterministic rules decide the
type of each number. Considered and rejected:
- **B** (model learns every digit type, rules only filter): encoders split long digit strings into arbitrary
  subwords and cannot compute checksums; IIN vs phone becomes a length-counting problem the model does badly.
- **C** (rules only, model never sees numbers): fastest, but loses recall on unusual formatting and loses context.

### 5.1 Pipeline

1. **Model** predicts spans, including `NUM_ID`.
2. **Candidate union** (recall safety net, builder may toggle): a regex candidate finder also proposes separator-tolerant
   runs: `(?:\+|KZ\d{2}|N)?\s?\d[\d\s\-\.\(\)]{6,30}[\dA-Z]` (prefixes are part of the pattern, case-insensitive for
   `KZ`/`N`). A candidate not proposed by the model is accepted **only if a strict check passes**. Strict checks are:
   - a checksum: IIN/BIN, IBAN, or card (Luhn plus scheme prefix plus length);
   - a strict phone format from step 4.5 (explicit operator prefixes);
   - a doc/account format with a matching keyword in context.
   A bare digit run with none of these is never added.
3. **Normalise**: strip spaces, dashes, dots, brackets; keep `+` and letter prefixes.
4. **Classify** in priority order, first match wins:
   1. `IBAN`: `KZ` + 18 alphanumerics (20 chars total), ISO 13616 mod-97 == 1. Also generic IBAN for other countries.
   2. `CARD`: Luhn-valid **and** a scheme prefix with that scheme's length:
      - Visa `4`, 13/16/19 digits
      - Mastercard `51–55` and `2221–2720`, 16 digits
      - Mir `2200–2204`, 16–19 digits
      - Amex `34/37`, 15 digits
      - UnionPay `62`, 16–19 digits
      Luhn alone passes ~10% of random strings, so it is never sufficient.
   3. `BIN` (checked **before** IIN): exactly 12 digits; digits 1–4 a valid `YYMM`; digit 5 in {4,5,6} (legal-entity
      type); no date or century check on digits 5–7; same checksum as IIN. Output type `IIN` with `is_bin=true`.
      Digit 5 ∈ {4,5,6} can never be a valid day-tens digit of an IIN, so the BIN and IIN branches cannot collide.
   4. `IIN`: exactly 12 digits; digits 1–6 a valid `YYMMDD`; digit 7 in 1–6 (century+sex); checksum valid
      (weights 1..11, sum mod 11; if 10, second pass with weights 3,4,5,6,7,8,9,10,11,1,2; if still 10 → invalid).
   5. `PHONE`, with **explicit prefixes** kept in a versioned resource file. Default list:
      - KZ mobile: `(?:\+?7|8)?(70[0-8]|747|75[0-9]|76[0-4]|771|77[5-8])\d{7}`
      - KZ landline: `(?:\+?7|8)7[12]\d{8}`
      - RU mobile: `(?:\+?7|8)9\d{9}`
      - generic E.164 `\+\d{10,15}`, only when the original text had `+` or a phone keyword
      The builder verifies the operator list against the current KZ numbering plan.
   6. `DOC_NUMBER`: KZ ID card `\d{9}`, KZ passport `N\d{8}`, RU passport `\d{4}\s?\d{6}`, **only with document keyword
      context** (удостоверение, паспорт, жеке куәлік, ID card, passport, №, …).
   7. `BANK_ACCOUNT`: 10–20 digits with account keyword context (счёт, есеп шот, account).
   8. Otherwise stays `NUM_ID`.
5. **Context keywords** (kk/ru/en, Cyrillic + Latin translit) within a ±5-token window raise or lower confidence and
   break ties, e.g. a 12-digit Luhn-valid and IIN-valid number next to "иин" → `IIN`.
6. `EMAIL`: RFC-5322-lite regex, independent of the model.

### 5.2 Worked example (from the existing notebook)

"87 781 278 397" → normalised `87781278397` (11 digits) → not IIN (length) → `PHONE` (8 + 778…).
"99 06 21 412 497" → `990621412497` → digit 5 = 2, so not a BIN → valid date 99-06-21, digit 7 = 4, checksum
260 mod 11 = 7 = last digit → `IIN`. The old `\d{12}` regex missed this IIN entirely.

## 6. Models (all compared)

All models consume the **same pre-tokenisation** (section 8.1) and emit BIO tags over the label set in 4.1.

**Statistical**
1. **CRF** (`sklearn-crfsuite`): features = lowercase word, prefix/suffix 1–4 chars, shape (Xxxx, dddd, X.d), script
   (Cyrillic/Latin/mixed/digit), length, gazetteer flags (name lists, org suffixes like ТОО/АО/LLP/LLC, street
   markers), ±2 window.
2. **Averaged structured perceptron** with the same features: a speed/quality floor baseline.

**Neural, non-transformer** (random init; optional static subword vectors)
3. **BiLSTM-CRF + char-CNN** (Ma & Hovy).
4. **BiGRU-CRF + char-BiLSTM** (Lample et al.): a lighter variant.
5. **ID-CNN-CRF** (Strubell et al., iterated dilated convolutions): built for speed.
6. **spaCy-style transition-based CNN with hash embeddings** (spaCy `ner` with blank multilingual pipeline, no
   pretrained vectors).
7. **Flair-style contextual string embeddings + BiLSTM-CRF**: character LM trained by us on an **unlabeled corpus**
   (section 7.6). This is the strongest non-transformer candidate.

Static word vectors for 3–5 (optional ablation): fastText trained on the same unlabeled corpus, with subword n-grams so
Latin/Cyrillic and inflected forms share representations.

**Pretrained encoder + new token-classification head** (each with a softmax head and a CRF head)
8. `microsoft/mdeberta-v3-base` (backbone of gliner-multi-v2.1)
9. `FacebookAI/xlm-roberta-base`
10. `jhu-clsp/mmBERT-small` and `jhu-clsp/mmBERT-base` (multilingual ModernBERT, 2025, 1800+ languages incl. Kazakh)
11. `microsoft/Multilingual-MiniLM-L12-H384`. Known loading quirk: it uses the XLM-R tokenizer
    (`XLMRobertaTokenizer`) with a `BertModel` class, so load them explicitly.
12. `distilbert/distilbert-base-multilingual-cased`. Expected to be weak on Kazakh-specific letters
    (ә ғ қ ң ө ұ ү һ і). The builder checks its tokenizer's unknown-token rate on kk text in round 1; if it is
    high, the model is dropped early.

Encoder export notes: mmBERT/ModernBERT ONNX export needs recent `transformers`/`optimum` with unpadding and
flash-attention disabled. Dynamic int8 quantisation of DeBERTa-family models can lose noticeable F1, so **F1 is
re-measured on every quantised variant**, not only latency.

**Other architectures**
13. **GLiNER** (`gliner` library) with `microsoft/mdeberta-v3-base` as encoder, **initialised from the encoder only**
    (no GLiNER-pretrained weights), trained on our labels with our label names as prompts.
14. **Biaffine span-based NER** (Yu et al. 2020) on the best encoder, used as a **flat** span classifier for better
    span boundaries. Gold data is flat BIO; nesting is out of scope (builder's call, recorded here).
15. **Knowledge distillation**: the best transformer (teacher) labels a large pool with soft targets. The pool is the
    unlabeled corpus (7.6) plus the synthetic and LLM train pools, never dev/test text.
    Students = BiLSTM-CRF (3), ID-CNN (5), and a 4-layer, 384-hidden transformer initialised from the first 4
    layers of MiniLM (11).

**Deployment variants for the benchmark:** every transformer is exported to ONNX, plain and dynamically quantised to
int8 (`onnxruntime` quantisation). The CRF-head variants decode with Viterbi outside ONNX.

## 7. Datasets

### 7.1 Sources and label mapping

| Source | Lang | Size | Mapping into our labels | Everything else |
|---|---|---|---|---|
| `issai/kaznerd` (gated, CC BY 4.0) | kk | 112.7k sentences, 25 OntoNotes-style classes | PERSON→PERSON, ORGANISATION→ORG, MONEY→FINANCIAL_FIGURE, DATE→DATE (bare years dropped by rule), CONTACT→NUM_ID only for phone-like spans (else O) | → O. These sentences act as negatives for GPE, LOCATION, POSITION, PERCENTAGE, CARDINAL, etc. KazNERD `PROJECT` (state programmes) → O, since it's not our codename meaning. |
| NEREL (`iluvvatar/NEREL`) | ru | ~900 Wikinews articles, 29 nested types | PERSON→PERSON, ORGANIZATION→ORG, MONEY→FINANCIAL_FIGURE, DATE→DATE. Flatten nesting: keep the outermost span of a mapped type. | → O |
| Collection3 (`RCC-MSU/collection3`) | ru | ~13k sentences, PER/LOC/ORG | PER→PERSON, ORG→ORG | LOC → O |
| CoNLL-2003 (`eriktks/conll2003`) | en | ~20k sentences, PER/ORG/LOC/MISC | PER→PERSON, ORG→ORG | LOC, MISC → O |
| Few-NERD supervised (`DFKI-SLT/few-nerd`) | en | 188k sentences, 66 fine types | person-*→PERSON, organization-*→ORG (sub-sampled) | → O. Used to add EN volume and diversity beyond Reuters news. |
| Synthetic (ours) | kk/ru/en/mixed | generated | all labels, especially ADDRESS, CONTRACT_ID, PROJECT, FINANCIAL_FIGURE (bare-number financial), NUM_ID subtypes, DATE with birth context | hard negatives |

Caveats the builder must handle:
- **Loading scripts.** NEREL, Collection3, CoNLL-2003 (`eriktks/conll2003`) and Few-NERD all use HF loading scripts,
  which `datasets>=4` no longer runs. Each loader reads the raw files or the Hub's parquet conversion
  (`refs/convert/parquet`) directly. Do not pin an old `datasets` for the whole project.
- **NEREL's license** is not stated on the HF page; check the original GitHub release. Internal research use only.
- Original test splits are preserved per source (section 9).

**Partial annotation: per-source label masks.** The real sources do not annotate all our labels. CoNLL-2003,
Collection3 and Few-NERD have no DATE or FINANCIAL_FIGURE, and none of the real sources has ADDRESS, CONTRACT_ID,
PROJECT or NUM_ID. A date in a CoNLL sentence tagged `O` would teach the model that dates are not entities.
Therefore:
- Every sentence carries `annotated_labels`: the set of our labels its source annotates. For example, CoNLL:
  {PERSON, ORG}; KazNERD/NEREL: {PERSON, ORG, DATE, FINANCIAL_FIGURE}; synthetic/LLM: all.
- **Training**: token positions are excluded from the loss for every unannotated label. Concretely, for a softmax head,
  `O` and B-/I- of unannotated labels are merged into one "unknown" target via marginal (partial-label) loss. For a CRF
  head, use a partial-CRF that marginalises over unannotated tags. For CRF-suite, perceptron and spaCy, which can't
  mask, drop real sentences that contain a high-precision date/money/address pattern (regex pre-filter) for labels
  the source doesn't annotate.
- **Negatives**: a real sentence counts as a negative only for its annotated labels. The 25% negative target and the
  FP metric use only synthetic/LLM negatives plus real sentences of fully-annotating sources (none qualify today).
- **Per-source test F1** is computed only over each source's `annotated_labels`.

Dataset gaps: real datasets have no ADDRESS, CONTRACT_ID, PROJECT or NUM_ID subtypes. Those come from synthetic data,
which is the biggest risk to real-world quality (section 11).

### 7.2 Synthetic generator

- **Entity value generators**, all seeded:
  - Names: Kazakh (curated first-name, surname and patronymic lists with gendered endings -ов/-ова, -ұлы/-қызы),
    Russian, English.
  - IIN: valid date + century digit + serial + correct checksum. Invalid-checksum twins are generated as hard negatives.
  - Phones (KZ mobile/landline, RU, intl).
  - KZ IBAN with valid mod-97, cards with valid Luhn, ID card / passport numbers.
  - Addresses: KZ cities, streets (улица/көшесі/str.), microdistricts (мкр/шағын аудан), house/apt formats like
    "6/45k3, 30".
  - Organisations: ТОО/АО/ИП/LLP/JSC plus a name.
  - Contract IDs: №, /, -, letter suffixes.
  - Project codenames: short capitalised or mixed tokens, Latin and Cyrillic.
  - Financial figures: amounts in тг/₸/тенге/теңге/руб/$/USD/млн/млрд, plus bare amounts after financial keywords.
  - Dates: numeric, textual kk/ru/en month names.
- **Templates**: per language, chat-prompt style ("Мне нужно составить письмо клиенту …", "Write an email to …"),
  documents (contracts, HR, invoices, CVs), and **code-switched** templates mixing kk/ru/en in one sentence (like the
  notebook example). Formatting noise: spacing inside numbers, lower-casing names, missing punctuation, typos.
- **Hard negatives**: years, quantities, prices without financial context ("3 шт"), invalid-checksum 12-digit numbers,
  order numbers, standalone cities/countries, job titles, percentages, well-known public brands, and dates as
  versions ("v1.2.3").
- Output: span-annotated text, converted to tokens + BIO by the same pre-tokeniser as real data.
- **Held-out values.** Every value list (first names, surnames, streets, cities, org names, codenames, contract
  formats, phone and number formatting variants) is split ~80/20 into `train` and `heldout` parts. Dev/test
  synthetic and LLM data use only `heldout` values and held-out templates. This prevents test recall from
  measuring memorised values. The split is stored in `resources/` and versioned.

### 7.3 Transliteration augmentation (fixes Latin-script Kazakh misses)

A fraction of kk (and ru) sentences are converted to Latin script, entity labels preserved by character alignment:
- Official Kazakh Latin alphabet (2021 version: ä, ğ, ı, ñ, ö, ş, ū, ü…).
- **Informal ASCII transliteration**, the way people actually type: ә→a, ғ→g/gh, қ→k/q, ң→n/ng, ө→o, ұ/ү→u, һ→h,
  і→i, ш→sh, ж→zh/j, ч→ch, ц→ts, х→kh/h, я→ya/ia, ю→yu/iu, ё→yo/e, -ев/-ов→-ev/-ov/-yev/-yeva.
- Russian GOST and informal transliteration.
- Each transliterated sentence picks one scheme at random. A variant is also produced where **only the entity**
  is transliterated (mixed-script sentences).
- Case augmentation: some sentences lower-cased entirely, since chat users often don't capitalise names.

### 7.4 Sampling

Implemented in the builder as an explicit, seeded, config-driven step:
- **Language/script target mix** (configurable; default): kk-Cyrillic 30%, kk-Latin 15%, ru 25%, en 20%,
  code-switched 10%.
- **Source mixing within a language**: temperature sampling, `p_i ∝ n_i^α` with α=0.5, so large sources (Few-NERD,
  KazNERD) don't drown small ones; per-source cap.
- **Label targets differ by origin.**
  - **Real-data labels** (PERSON, ORG, DATE, FINANCIAL_FIGURE): sentences containing a rare label are upsampled
    until it reaches the minimum count (default ≥ 5k train mentions) or the max upsample factor (default ×5).
  - **Synthetic-only labels** (ADDRESS, CONTRACT_ID, PROJECT, NUM_ID): never upsampled. The generator is asked for
    a target **volume** per label × language (default 8k mentions each), and it produces fresh examples instead.
- **Where each language/script comes from**:
  - kk-Latin: transliterated KazNERD plus transliterated kk synthetic/LLM data.
  - code-switched: synthetic/LLM only.
  - everything else: real data plus synthetic/LLM data.
- **Negative ratio**: target share of sentences with zero entities (default 25%), half of them hard negatives, drawn
  only from synthetic/LLM data (see the partial-annotation rule in 7.1).
- **Real vs synthetic cap**: synthetic + LLM ≤ 40% of the train mix by default. The builder **checks feasibility** and
  fails loudly with the computed shares if the language mix, label volumes and the cap cannot all be met. The
  code-switched 10% counts toward the cap, so the defaults leave 30% for other synthetic data.
- Dedup by normalised text hash; dev/test drawn **before** augmentation, from held-out source splits and held-out
  synthetic templates, so nothing leaks.
- The builder emits a **dataset card** (`stats.json` + markdown): counts per label × language × script × source,
  config, seed, git commit, and content hash.

### 7.5 LLM-generated realistic prompts (substitute for real traffic)

No real gateway prompts exist, so an LLM (Claude via Amazon Bedrock, EU inference profile) generates realistic
chat-style prompts in kk / kk-Latin / ru / en / code-switched. The generator is told which PII values to embed:
values come from the synthetic value generators (7.2), so the span positions are known exactly and no LLM labelling
is needed. It also generates PII-free prompts on business topics as negatives.
- **Eval set** (`test_realistic`): ~3k prompts, generated with prompt styles and topics **disjoint** from the train
  pool. A human spot-checks a sample of ~300 for label correctness before it is trusted. This is the primary set for
  model selection and the false-positive measurement.
- **Train pool**: a separate, larger set (~20–30k) added to the train mix, counting toward the synthetic cap. It
  reduces the risk of overfitting to templates.
- Span recovery: embedded values are located by exact string match. A prompt where a value was altered or not found
  is dropped, not guessed.
- Eval prompts embed only `heldout` values (7.2). The human spot-check sample is **stratified by script**
  (kk-Cyrillic, kk-Latin, ru, en, mixed), since LLM quality on Latin-script Kazakh is a risk.
- `test_realistic` is still generated data, so its scores are an **optimistic upper bound**. The hand-written
  regression set (section 9) is the only fully human-authored check.

### 7.6 Unlabeled corpus (char LM, fastText, distillation)

Wikipedia dumps (`wikimedia/wikipedia`, kk/ru/en), optionally CC-100 kk/ru/en, sub-sampled to ~300M characters per
language. The kk portion also gets a transliterated kk-Latin copy (7.3). Exact-match dedup removes every sentence
that appears in any dev/test split.

### 7.7 Output format

JSONL, one sentence per line: `{id, text, tokens, token_offsets, tags (BIO), spans [{start,end,label}], lang, script,
source, is_synthetic, is_augmented}`. Splits: `train`, `dev`, and per-source `test_*` files. Versioned in S3 as
`s3://<bucket>/datasets/qshield-ner/<version>/` with the dataset card.

## 8. Training & experiment code

### 8.1 Shared components
- **Pre-tokeniser**: regex word/punct splitter with character offsets (Unicode-aware; keeps `№`, `@`, digit groups
  separate) used by every model and by evaluation. Transformers align subword pieces to these words (first-subword
  labelling).
  - Pre-tokenised sources (CoNLL, Collection3, Few-NERD, KazNERD) are **detokenised** to text with tracked offsets,
    then re-tokenised. Any sentence whose entity spans don't survive the round trip exactly is dropped and counted in
    the dataset card.
  - spaCy gets a custom tokenizer that wraps the pre-tokeniser, so its tokens match the gold tokens.
  - GLiNER: the GLiNER word splitter is replaced by the pre-tokeniser. `max_width` is raised (default 12 → 20)
    so spaced phones and IBANs fit inside one span.
- **Label vocab** single source of truth (`labels.py`).
- **Evaluation module**: entity-level P/R/F1 (`seqeval`, strict), plus the pipeline eval in section 9.
- **Experiment config**: one YAML per experiment, covering model family, hyperparameters, dataset version and
  instance type. A single entry point `qshield train <config>` works locally and inside SageMaker.

### 8.2 Per-family trainers
- `crf/`: sklearn-crfsuite, L-BFGS, c1/c2 grid search.
- `rnn/`: PyTorch BiLSTM/BiGRU/ID-CNN + CRF layer (`pytorch-crf` or own implementation), char encoders, optional
  fastText init.
- `spacy/`: spaCy config-based training from converted DocBin.
- `flair/`: char LM pretraining on corpus text, then a SequenceTagger.
- `hf/`: HuggingFace `Trainer` token classification (+ optional CRF head), bf16 on GPU.
- `gliner/`: `gliner` training from an mdeberta-initialised GLiNER config.
- `span/`: biaffine span classifier on top of the HF encoder.
- `distill/`: teacher soft-labelling job + student training with KL + CE loss.

## 9. Evaluation & benchmark

- **Primary selection set**: `test_realistic` (7.5). The per-source test sets are secondary.
- **Model metrics**: strict entity F1 per label, per language, per script (kk-Cyrillic vs kk-Latin reported
  separately), per source test set, macro and micro.
- **Pipeline metrics** (model + rules): F1 per *final* type (section 4.3), plus a confusion matrix for
  IIN/PHONE/DOC/CARD/IBAN/NUM_ID.
- **False positives**: spans predicted per 1,000 tokens on the hard-negative test set and on PII-free sentences;
  FP rate per label.
- **Regression set**: a small hand-written fixture set of tricky cases (the notebook example, spaced IINs, Latin names,
  lowercase names, job titles, cities) as pytest-style assertions on the pipeline.
- **CPU latency benchmark** on a fixed CPU instance (default `ml.c7i.2xlarge`, with 1 and 4 threads):
  - input lengths of 32, 128 and 512 tokens, batch size 1;
  - p50/p95/p99 latency, throughput, peak RSS, model size on disk;
  - PyTorch eager vs ONNX fp32 vs ONNX int8 for transformers.
- Every run logs all of the above to MLflow. A final notebook/report script builds the Pareto chart (F1 vs p95
  latency).

## 10. AWS MLOps

- **Region**: `eu-central-1` (Frankfurt) primary; `eu-west-1` (Ireland) fallback if GPU quota or capacity is short.
  The builder verifies quotas for the chosen instance types before launching. It also checks that each instance type is
  offered for Training/Processing in the region (`get_regional_availability`). New accounts often have 0 default quota
  for GPU and spot training; quotas are separate per instance type and per spot/on-demand.
- **Storage**: one S3 bucket (versioning on, SSE-S3) with prefixes `raw/`, `datasets/`, `runs/`, `models/`,
  `benchmarks/`.
- **Containers**: ECR images, `qshield-cpu` and `qshield-gpu` (PyTorch + CUDA), built from the repo; Python pinned to
  a version all libraries support (likely 3.11/3.12, because `python-crfsuite`, `flair` and `gliner` may lack 3.13
  wheels).
- **Dataset build**: SageMaker Processing job on a CPU instance (`ml.m7i.4xlarge`) that writes the versioned dataset to S3.
- **Training**: SageMaker Training jobs. GPU on `ml.g5.xlarge` / `ml.g6.xlarge` for transformers, GLiNER, Flair and
  RNNs; CPU for CRF and perceptron (`ml.c7i.4xlarge`). Managed **spot** training with S3 checkpointing.
- **Benchmark**: SageMaker Processing job on the fixed CPU instance type (section 9).
- **Tracking & registry**: SageMaker managed MLflow tracking server. Every run logs config, git SHA, dataset version
  and hash, metrics and artifacts. The best models are registered in the MLflow model registry.
- **Infrastructure as code**: AWS CDK (Python) stack for the bucket, ECR repos, IAM execution role, MLflow tracking
  server, and a budget alarm.
- **Launcher**: `qshield launch <config> [--local]` submits the SageMaker job, or runs locally for smoke tests.
  `qshield sweep` launches the full model matrix.
- **Bedrock**: Claude model access enabled in the EU region for the 7.5 generator. That job runs as a SageMaker
  Processing job (or locally) and calls Bedrock with the execution role.
- **Secrets**: the Hugging Face token (KazNERD is gated) lives in Secrets Manager and is read by jobs at runtime.

## 11. Risks

- Synthetic data drives ADDRESS/CONTRACT_ID/PROJECT/NUM_ID. Models may learn the templates rather than the concept.
  Mitigations: template diversity, held-out templates for test, and the hand-written regression set.
- PROJECT is inherently ambiguous; expect the lowest F1 and highest FP. It may end up gateway-configurable, e.g. a
  dictionary of known codenames.
- KazNERD is broadcast news; chat-style prompts differ. Only synthetic chat templates cover this gap.

## 11a. Experiment staging (builder's call, recorded here)

Experiments run as a staged funnel, not one full sweep:
- **Round 1**: every family, 1 seed, default hyperparameters, softmax head only.
- **Round 2**: the Pareto-front survivors of round 1 get CRF heads, a small hyperparameter search, and ONNX fp32/int8.
- **Round 3**: finalists get 3 seeds plus distillation students.

## 12. Left to the builder

- Exact hyperparameters and search ranges; early stopping; number of seeds per experiment (≥1, 3 for finalists).
- Repo layout details, CLI library, config library.
- The ordering of experiments (suggested: CRF + one HF model first for an end-to-end smoke run, then the rest).
- Whether candidate union (5.1 step 2) is on by default, decided from dev-set results.
- Exact keyword lists and name lists (curated in versioned files under `resources/`).
