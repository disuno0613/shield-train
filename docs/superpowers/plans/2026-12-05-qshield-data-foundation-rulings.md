# Plan 1 controller rulings (data foundation)

Decisions made on the user's behalf while executing plan 1, each with what it costs if wrong. Spec remains the authority.

## From the ledger

- | T2 self | regex comment says combining marks are word chars | FALSE in Python re (Mn not \w) → R1 |
- | T3→T10 | make_iin(rng, heldout) heldout semantics undefined | R2 |
- | T4 self | "1234567890123"+"номер счёта" → phone kw "номер" triggers E.164? E.164 needs + anyway only if keyword... | conflict → R3 |
- | T4 self | patterns must full-match normalized digits | R4 |
- | T6/T7→T13 | fixtures: T6 generates conll parquet in test setup; T13 smoke needs on-disk raw layout | conflict → R5 |
- | T10 self | email(person) arg source in render | R6 |
- | T10→T11 | script detection needed for LLM/synth examples, no interface | R7 |
- | T12 self | bucket for kk script "mixed" (entity-only translit), ru latn | R8 |
- | T13 self | load_build_config used in test, not in interfaces | R9 |
- ## Rulings
- R1: Ruling: drop the combining-marks claim; combining marks become their own single-char tokens via `[^\w\s]`; offsets stay exact; no normalization (would shift offsets) — spec needs exact offsets — cost if wrong: odd tokens on decomposed text, rare.
- R2: Ruling: make_iin(rng, heldout=False): train draws serial (digits 8–11) 0000–4999, heldout 5000–9999 — gives disjoint value spaces per spec 7.2 — cost: none.
- R3: Ruling: remove "номер" from phone keywords (too generic: номер счёта/договора); generic E.164 still requires leading "+" or remaining phone keyword — cost: a few missed keyword-only intl phones.
- R4: Ruling: all number patterns are full matches against the normalized string — cost: none.
- R5: Ruling: fixtures are committed files under `tests/fixtures/raw/<source>/...` in each loader's real raw layout (conll2003/fewnerd parquet or txt produced once by `tests/fixtures/make_fixtures.py`, committed); T13 smoke uses raw_root=tests/fixtures/raw — cost: none.
- R6: Ruling: `{e:email}` uses the last rendered person value in the template, else a fresh random person — cost: none.
- R7: Ruling: Task 10 adds `detect_script(text)->"cyrl"|"latn"|"mixed"` in `src/qshield/text/script.py` (minority letter share ≥0.2 → mixed; no letters → "latn"); T11 reuses it — cost: none.
- R8: Ruling: bucket_of: lang kk + script cyrl → "kk-cyrl"; kk + latn/mixed → "kk-latn"; ru/en any script → "ru"/"en"; lang mixed → "mixed" — cost: none.
- R9: Ruling: `load_build_config(path, **overrides) -> BuildConfig` in build.py; overrides replace top-level fields — cost: none.
- R10: Ruling: haiku for every subagent incl. final review per user instruction (skill prefers stronger reviewers) — cost: possibly weaker review; controller spot-checks key logic.
- Task 1 review: Approved. Important (plan-mandated) dangling qshield.cli entry point — Ruling: accept; Task 13 creates cli.py — cost: `uv run qshield` unusable until T13. Minors parked.
- R12: User instruction: after each task completes, fast-forward main to that task's head and push main + feat/data-foundation.
- Task 2 review: Needs fixes. Important: whitespace-edge span boundaries rejected (Ruling: trim whitespace at span edges then require token edges — rules/LLM spans may carry spaces — cost: none); thin-space test used U+202F vs brief  .
- Task 2: parked — test chars are literal (U+00A0/U+2009/U+0301) not escapes — Ruling: values match brief exactly; editor tooling rewrites escapes; cosmetic
- Task 4 review: Needs fixes. Important: substring keyword matching (получатель→тел etc). Ruling: word-start match; keywords ≤3 chars whole-word — cost: some inflected short stems missed.
- Task 4: ⚠️ bare 7/8+10 digits requires known prefix or keyword — Ruling: correct per spec 5.1 step 4.5 (explicit prefixes)
- R13: Ruling: candidate prefix (KZ\d{2}|N) must not start inside a word (lookbehind) — "IIN 9906…" swallowed the N — cost: none.
- R14: Ruling: second candidate pattern for IBANs with letters in body; strict IBAN validation — plan regex couldn't reach letter-bearing IBANs — cost: none.
- Task 5: amendment dispatched pre-review (R13, R14)
- R15: Ruling: base candidate pattern ends with \d; R14 covers letter IBANs; R14 uses \s? (Review Focus #3) — cost: none.
- R16: Ruling: failed IBAN candidates retried shorter at whitespace boundaries (longest first, min 15 alnum) — cost: none.
- R17: Ruling: make_example stores canonical spans = bio_to_spans(tokens,tags); tagged_tokens_to_example compares entity (label, token-text) lists — cost: none.
- R18: Ruling: tagged_tokens_to_example keeps required kw `script`; Task 7 passes script="cyrl" — cost: none.
- Task 8: ⚠️ KazNERD normalizer unverified vs real files (no token) — Ruling: accept; user runs fetch with token later; flagged in final summary
- Task 9: ⚠️ ru_gost deviates from strict GOST 7.79-B (ъ/ь dropped instead of ``/`, ы→y', э→e') — Ruling: accept; augmentation needs realistic Latin spellings, not standard-exact; cost: none for training.
- R19: Ruling: CONTRACT_ID span includes its document keyword as written (spec 4.1 "договор №123/45-К"). Implement via slot prefix syntax `{c:contract|<keyword text>}` whose literal prefix is inside the span; every contract value carries a marker (№/No./#), marker-less form removed — cost if wrong: re-render templates.
- R20: Ruling: PROJECT codenames must not derive from public brands/state entities (spec 4.1 exclusion); remove Kaspi-2, Marvel-1, Samruk and similar — cost: none.
- R21: Ruling: PROJECT codename exclusion (spec 4.1) = names whose primary sense is a brand/product/company or a specific place/state entity. Dictionary/mythology/nature words (Delta, Helix, Cobalt, Cascade, Meridian, Saiga, Caldera, Pelican...) stay — real internal codenames are such words, and an incidental brand homonym doesn't make them public product names. Remove Ridgeline, Сарышаған, Қорғалжын and any other proper place names — cost if wrong: small label noise on PROJECT.
- R22–R24 recorded in globals.md (LLM contract keyword; no real AWS in tests; no model_id default).
- Task 11: implementer DONE 6064e02 (196 tests). Concerns resolved: trailer Opus 5.5 is correct (session attribution); is_synthetic=True for LLM — Ruling R25: correct, spec 7.4 counts synthetic+LLM toward the cap; generate rng unused — left to reviewer.
- R26: Ruling: brief's "drop overlaps in favour of the longer value" applies only when the shorter occurrence is fully contained in a longer occurrence of a value with the SAME label (or both labelled). If a labelled occurrence partially overlaps anything, or is contained in an unlabelled (label None) value, recover_spans returns None (sample dropped, counted as `overlap`) — cost: a few lost samples.
- Task 11: ⚠️ spec 7.5 disjoint style/topic lists — Ruling: covered by Task 13 config (train_/test_styles, train_/test_topics); carry to Task 13 dispatch: builder must assert disjointness.
- Task 11: minor (deferred): unlabelled email fully inside a labelled value is absorbed (R26-consistent; email has no model label anyway)
- R26: recover_spans overlap rule (see Task 11 review).
- R27: build_mix doesn't call prefilter; Task 13 builder applies has_unannotated_pattern to real examples first.
- R28: negatives = synthetic zero-span; shortages filled from the other pool, never raise.
- R29: upsample counts mentions over whole mix; duplicates real only; id suffix #up<k>.
- R30: short real draws don't raise; with-replacement only after exhaustion.
- Task 12: implementer DONE_WITH_CONCERNS 06038eb (223 tests). Rulings: R31 upsample cap = pool of label-containing real examples may grow to len×max_upsample (implementer reading accepted); temperature test uses source_cap=1.0 (default 0.6 cap would bind and contradict brief's 0.25 expectation) — accepted, cap has own test; exhausted-source shortfall accepted per R30 (Task 13 should log bucket sizes vs targets).
- Task 12 review: Needs fixes. Important: (1) source cap breached + bucket undershoot after shortfall (no redistribution / with-replacement); (2) R31 upsample cap not counted across co-occurring labels; (3) prefilter lacks Latin-Kazakh months/currency/street markers.
- R32: Ruling: source_cap is a soft target (kk has a single real source, so a hard cap is infeasible anyway). Real draw: (i) per capped weights, largest-remainder rounding so counts sum to n_real; (ii) shortfall redistributed without replacement to sources with unused examples, first those under cap, then over cap; (iii) only when every source in the bucket is exhausted, draw with replacement, no example used more than ceil(max_upsample) times; (iv) any remaining shortfall undershoots. Every cap breach/undershoot is logged (logging.warning with actual shares) and recorded in a returned/attached stats dict — cost if wrong: bucket composition skew, visible in logs.
- Task 12: minor (deferred): cap fallback silent (covered by R32 warnings); unknown buckets dropped silently; "Main Street 3 people" FP; step-4 check pre-upsample (conservative)
- Task 12: fix concerns: #up<k> ids for R32 reuse accepted; global stats minor (deferred); post-hoc tests noted
- R31 clarification: upsample pool counts real examples only — accepted (synthetic not upsampled).
- R33: LLM train/test styles+topics must be disjoint (ValueError). R34: default.yaml llm.model_id null; enabled+null → ValueError. R35: build_unlabeled source injectable; no network in tests. R36: stats.json includes build_mix.stats + prefilter drops; git rev fallback "unknown". R37: real local --no-llm build after tests; 0-count labels → concerns, infeasible → BLOCKED; no config fudging.
- R38: Ruling: accept mixed undershoot for v1 (LLM step adds mixed prompts when enabled; templates bounded by per_label_mentions) — flag to user; cost: lower code-switch share in v1.
- R39: Ruling: spec leakage requirement overrides plan order — compute dev+test hash set before augmentation, drop real_train rows in it, then augment; count drops in stats (`train_eval_overlap_drops`) — cost: none.
- R40: Ruling: controller escalates minor #4 (unbounded `while True` in synthetic rendering) to Important — a hang in a paid Processing job; cap attempts and raise — cost: none.
- Task 13: minor (deferred): dev∩test unchecked; config validation KeyError/TypeError; unlabeled budget ignores copies; check-rules no header/escape; R27 train-only test missing; translit stat naming; eval synthetic volume 1/8 (implementer choice)
- R41: Ruling: KazNERD does not annotate NUM_ID — map CONTACT→O and drop NUM_ID from SOURCE_ANNOTATED["kaznerd"]; spec 7.1 "no real source has NUM_ID" wins over the table row, because KazNERD's CONTACT coverage is incomplete and would teach O on identifiers — cost: fewer real-context NUM_ID examples (synthetic/LLM cover it).
- R42: Ruling: final-review Important 4 (LLM reproducibility) is delivered by plan 2 Task 4 (content-addressed cache replay + cache sha in stats.json), before any real LLM run — cost: none if plan 2 Task 4 lands first (it precedes the cloud build).
- R43: Ruling: final-review MUST "resources/ path only from source checkout" is handled by plan 2 Task 5 (image copies resources/ at /app/resources; configs use relative resources_dir) — cost: none.
- Final fix wave re-review: clean. R41 note: annotated_labels masking happens in plan 3 loss, so kaznerd NUM_ID becomes masked (not O) once plan 3 lands.

## Global constraints summary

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

## Controller rulings (binding)
- R1: Ruling: drop the combining-marks claim; combining marks become their own single-char tokens via `[^\w\s]`; offsets stay exact; no normalization (would shift offsets) — spec needs exact offsets — cost if wrong: odd tokens on decomposed text, rare.
- R2: Ruling: make_iin(rng, heldout=False): train draws serial (digits 8–11) 0000–4999, heldout 5000–9999 — gives disjoint value spaces per spec 7.2 — cost: none.
- R3: Ruling: remove "номер" from phone keywords (too generic: номер счёта/договора); generic E.164 still requires leading "+" or remaining phone keyword — cost: a few missed keyword-only intl phones.
- R4: Ruling: all number patterns are full matches against the normalized string — cost: none.
- R5: Ruling: fixtures are committed files under `tests/fixtures/raw/<source>/...` in each loader's real raw layout (conll2003/fewnerd parquet or txt produced once by `tests/fixtures/make_fixtures.py`, committed); T13 smoke uses raw_root=tests/fixtures/raw — cost: none.
- R6: Ruling: `{e:email}` uses the last rendered person value in the template, else a fresh random person — cost: none.
- R7: Ruling: Task 10 adds `detect_script(text)->"cyrl"|"latn"|"mixed"` in `src/qshield/text/script.py` (minority letter share ≥0.2 → mixed; no letters → "latn"); T11 reuses it — cost: none.
- R8: Ruling: bucket_of: lang kk + script cyrl → "kk-cyrl"; kk + latn/mixed → "kk-latn"; ru/en any script → "ru"/"en"; lang mixed → "mixed" — cost: none.
- R9: Ruling: `load_build_config(path, **overrides) -> BuildConfig` in build.py; overrides replace top-level fields — cost: none.
- R10: Ruling: haiku for every subagent incl. final review per user instruction (skill prefers stronger reviewers) — cost: possibly weaker review; controller spot-checks key logic.

- R11: Ruling: .venv locked by user's process (likely notebook kernel); all subagents run with UV_PROJECT_ENVIRONMENT=C:/Users/izdib/AppData/Local/uv-envs/qshield-train-312 — cost: none; user deletes stale .venv later.
- R14: Ruling: second candidate pattern for IBANs with letters in body; strict IBAN validation — plan regex couldn't reach letter-bearing IBANs — cost: none.
Task 5: amendment dispatched pre-review (R13, R14)
- R15: Ruling: base candidate regex ends with \d (not [\dA-Z]); R14 IBAN pattern uses \s? — cost: none.
- R16: Ruling: R14 IBAN candidates failing validation are retried shorter at whitespace boundaries (longest first, ≥15 alnum).
- R17: Ruling: make_example stores canonical spans = bio_to_spans(tokens,tags); tagged_tokens_to_example compares entity (label, token-text) lists — cost: none.
- R18: Ruling: tagged_tokens_to_example keeps required kw `script`; Task 7 passes script="cyrl" — cost: none.
- R19: CONTRACT_ID span includes its document keyword as written; templates use `{c:contract|<keyword>}`; every value carries №/No./#.
- R20/R21: PROJECT codenames exclude names whose primary sense is a brand/product/company or a specific place/state entity; dictionary/mythology/nature words allowed.
- R22: LLM-gen CONTRACT_ID values include the keyword ("договор №123/45-К").
- R23: no real AWS calls in tests; fake clients; injectable sleep.
- R24: Bedrock model_id has no default; never hardcoded in src.
- R26: recover_spans: labelled-in-longer-labelled → longer wins; partial overlap or labelled-inside-unlabelled → None (stat `overlap`).
- R27–R30: see progress.md (sampling rulings); Task 13 builder must apply has_unannotated_pattern to real examples before build_mix and assert train/test LLM style+topic lists are disjoint.
