# QShield Training, Evaluation and Benchmark Core Implementation Plan (plan 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train, evaluate and CPU-benchmark the statistical models and every pretrained-encoder model on SageMaker, then
produce the round-1 quality-vs-latency report.

**Architecture:**
- **One entry point.** `qshield train <experiment.yaml>` trains one model and writes a self-describing model
  directory (`qshield_model.json`). It then evaluates every split and logs to MLflow. The same command runs locally
  and inside a SageMaker Training job.
- **Families as plug-ins.** Each family module exposes `train(...)` and `load(...) -> Predictor`. Evaluation,
  benchmark and report only ever see the `Predictor` interface.
- **Shared pieces.**
  - Partial-label loss for softmax and CRF heads, driven by each example's `annotated_labels`.
  - Strict entity metrics.
  - Pipeline metrics through the existing rule engine.
  - ONNX export and int8 quantisation.
  - A latency benchmark that times pre-tokenise + model + rules.
- **Launching.** `qshield sweep` turns experiment configs into Training jobs through the plan 2 launcher. It spreads
  GPU jobs over the three GPU types the account has quota for.

**Tech Stack:**
- Python 3.12;
- PyTorch, HF `transformers` and `tokenizers`;
- `sklearn-crfsuite`, `seqeval` (cross-check only);
- `onnx`, `onnxruntime` (with its quantisation tools);
- `psutil`, matplotlib;
- MLflow 3.0 with SageMaker managed MLflow;
- SageMaker Training and Processing jobs via the plan 2 `qshield.aws` package.

**Spec:** `docs/superpowers/specs/2026-12-05-multilingual-pii-ner-design.md`, sections 6, 7.1 (partial annotation),
8, 9, 10 and 11a. Builds on plans 1 and 2, both merged to `main`. Work on a new branch, `feat/training-core`, cut from
`main`.

## Scope

**In plan 3:**
- shared training, eval and benchmark infrastructure;
- models 1–2 (CRF, averaged perceptron);
- models 8–12 (mdeberta, xlm-r, mmBERT small and base, MiniLM, distil-mBERT), each with a softmax head and a CRF head;
- ONNX fp32 and int8 variants;
- the round-1 sweep and its report.

**Deferred to plan 4,** written after the round-1 report exists:
- models 3–7 (RNN family, spaCy, Flair);
- 13 (GLiNER), 14 (biaffine span) and 15 (distillation);
- fastText;
- rounds 2 and 3.

Ruling P3-R1: one plan for all 15 families would put ~25 tasks in one branch. The second half also depends on round-1
results: biaffine and distillation use "the best encoder", and Flair and distillation need the unlabeled corpus
(`v1-unlabeled`, not built yet). If this split is wrong, plan 4 is simply larger.

Ruling P3-R4: registering models in the MLflow registry (spec 10) moves to plan 4. Only the round-3 finalists are
worth registering. Round 1 keeps every model as `model.tar.gz` under `runs/`.

## Global Constraints

- **Labels:** `qshield.labels` (`BIO_TAGS`, `TAG2ID`, `MODEL_LABELS`) is the only label vocabulary. A model
  directory stores its tag list, and `load` refuses a directory whose tags differ from `BIO_TAGS`.
- **Tokens:** every model consumes `Example.tokens` from `qshield.text.tokenize.pretokenize`. No family re-tokenises
  words. Transformers label the **first subword** of each word; the other subwords are ignored in loss and decode.
- **Partial annotation (spec 7.1):** a token's allowed tags are:
  - its gold tag, when the gold tag is `B-X`/`I-X`;
  - when the gold tag is `O`: `O` plus `B-Y`/`I-Y` for every label Y **not** in `annotated_labels`.

  Softmax loss is the negative log of the summed probability of the allowed tags. CRF loss marginalises over paths
  through the allowed sets. `sklearn-crfsuite` cannot mask, so it relies on the builder's prefilter (ruling R27):
  real train sentences with an unannotated date, money or address pattern are already dropped.
- **Metrics:** strict entity match (same start token, end token and label). Scoring of an example counts only the
  gold and predicted spans whose label is in that example's `annotated_labels`.
- **MLflow:**
  - experiment `qshield-ner` for training runs, `qshield-bench` for benchmark runs;
  - metric keys exactly as in Task 3 and Task 10;
  - tags `family`, `head`, `model_name`, `round`, `dataset_version`;
  - logging goes through `qshield.tracking.start_run`.
- **Training defaults (spec 12, builder's call):**
  - transformers: AdamW, lr 3e-5 for the encoder and 1e-3 for the head, 5 epochs, batch 32, linear warmup 10%,
    max 256 subwords;
  - early stopping on `dev/f1_micro` with patience 2;
  - bf16 when CUDA supports it, else fp32;
  - seed 13 for round 1.
- **Instances (quotas checked 2026-12-05, eu-central-1):**
  - GPU training: `ml.g6.xlarge`, `ml.g5.xlarge`, `ml.g6e.xlarge`, one instance each, on-demand and spot;
  - CPU training: `ml.c7i.4xlarge`, 4;
  - benchmark Processing: `ml.c7i.2xlarge`, 2.

  All training is spot with S3 checkpoints.
- **Images:**
  - `qshield-cpu` installs extras `ml` and `torch-cpu`;
  - `qshield-gpu` installs `ml` and `torch-gpu`.

  The two torch extras conflict (uv `conflicts`). Tag = 12-character git SHA, as in plan 2.
- **Tests:**
  - No network and no real AWS.
  - HF tests use a tiny model and tokenizer built in `tmp_path` (Task 8 helper), never a Hub download.
  - Docker only under `@pytest.mark.docker`.
- **Unchanged from plan 2:**
  - secrets never in logs, MLflow or job requests;
  - explicit `git add` paths;
  - never stage `test_kz_gliner.ipynb`, `data/` or `configs/aws.local.yaml`;
  - commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Long sentences.** A sentence longer than 256 subwords must not crash. Truncated words are predicted `O`, and
   their gold spans count as misses. Test in Task 8.
2. **Words with no subwords.** A word the tokenizer maps to zero pieces (e.g. a lone zero-width or control
   character) is predicted `O`, and word alignment stays correct for the words after it. Test in Task 8.
3. **Spot interruption.** A restarted job resumes from the checkpoint in `--checkpoints`; it does not start over.
   It logs into the same MLflow run: the run id is stored in the checkpoint dir. Tests in Tasks 5 and 8.
4. **Empty slices.** A split, label, language or script with zero gold and zero predicted spans emits no metric for
   that slice; it is neither 0 nor NaN. A label with gold spans but no predictions emits F1 0. Test in Task 3.
5. **Empty input.** A zero-token example (empty or whitespace text) gives `[]` from every predictor and from the
   benchmark's pipeline call. Tests in Tasks 5 and 10.

---

### Task 1: Training dependencies and the GPU image

**Files:**
- Modify: `pyproject.toml`, `uv.lock`, `docker/Dockerfile.cpu`, `src/qshield/aws/image.py` (`KINDS`), `.dockerignore`
  if needed
- Create: `docker/Dockerfile.gpu`
- Test: `tests/aws/test_image.py`, `tests/docker/test_images.py`

**Interfaces:**
- Produces: `KINDS == ("cpu", "gpu")`. `qshield image build gpu` and `qshield image push gpu` work unchanged
  otherwise. Image `gpu` builds from `docker/Dockerfile.gpu`.

- [ ] **Step 1: Write the failing tests.**
  - `test_gpu_kind_accepted`: `build_image("gpu", tag, run=fake)` calls docker with `-f docker/Dockerfile.gpu`.
  - `test_unknown_kind_rejected`: kind `"tpu"` raises `ValueError`.
  - Docker-marked `test_cpu_image_imports_ml_stack`: `docker run qshield-cpu:<tag> python -c "import torch,
    transformers, onnxruntime, sklearn_crfsuite, seqeval; assert not torch.cuda.is_available()"` exits 0.
- [ ] **Step 2: Run** `uv run pytest tests/aws/test_image.py -q`. Expected: FAIL on the gpu kind.
- [ ] **Step 3: Add the dependencies in `pyproject.toml`.**
  - Extras:
    - `ml`: `transformers>=4.53`, `tokenizers`, `accelerate`, `safetensors`, `sentencepiece`, `protobuf`,
      `sklearn-crfsuite>=0.5`, `seqeval`, `onnx`, `onnxruntime>=1.20`, `psutil`, `matplotlib`;
    - `torch-cpu`: `torch>=2.6` from index `https://download.pytorch.org/whl/cpu`;
    - `torch-gpu`: `torch>=2.6` from index `https://download.pytorch.org/whl/cu126`.
  - Indexes: both indexes declared with `explicit = true`.
  - Conflicts: declare `[tool.uv] conflicts = [[{extra="torch-cpu"},{extra="torch-gpu"}]]`.
  - Lock: `uv lock`.
  - Local dev: `uv sync --extra ml --extra torch-cpu`.
- [ ] **Step 4: Update the images.**
  - `Dockerfile.cpu`: both `uv sync` lines get `--extra ml --extra torch-cpu`.
  - `Dockerfile.gpu`: same layout as `Dockerfile.cpu` with `--extra ml --extra torch-gpu`. The base stays
    `python:3.12-slim`; the cu126 torch wheels bundle the CUDA runtime, and SageMaker GPU hosts supply the driver.
  - `KINDS = ("cpu", "gpu")`.
- [ ] **Step 5: Run** `uv run pytest -q`, then `uv run pytest -m docker --run-docker tests/docker -q`. Expected: all
  pass. Record the image sizes in the report.
- [ ] **Step 6: Commit.**
  ```bash
  git add pyproject.toml uv.lock docker/Dockerfile.cpu docker/Dockerfile.gpu src/qshield/aws/image.py tests/aws/test_image.py tests/docker/test_images.py
  git commit -m "build: add the ml extras and the GPU image"
  ```

### Task 2: Dataset loading and allowed tags

**Files:**
- Create: `src/qshield/train/__init__.py`, `src/qshield/train/data.py`, `tests/train/conftest.py`
- Test: `tests/train/test_data.py`

**Interfaces:**
- Consumes: `qshield.data.schema.Example`, `read_jsonl` (or the existing reader in `schema.py`),
  `qshield.labels`.
- Produces:
  - `list_splits(root: Path) -> list[str]`: split names from `<split>.jsonl` files, sorted, with `train` and `dev`
    first. The dataset layout is the one `build.py` writes; check its file names.
  - `load_split(root: Path, split: str) -> list[Example]`.
  - `allowed_tags(ex: Example) -> list[frozenset[str]]`: one set per token.
  - Fixture `tiny_dataset(tmp_path) -> Path`, in `tests/train/conftest.py`. It writes `train.jsonl`, `dev.jsonl`,
    `test_realistic.jsonl` and `test_conll2003.jsonl` built with `make_example`. Contents: ~40 examples covering
    PERSON, ORG, DATE and NUM_ID in kk, ru and en (kk in both scripts), plus 5 zero-span negatives from source `llm`.
    The conll examples carry `annotated_labels={"PERSON","ORG"}`.

- [ ] **Step 1: Write the failing tests.**
  - `test_allowed_tags_full_annotation`: an `llm` example with `tags=["B-PERSON","I-PERSON","O"]` gives
    `[{"B-PERSON"},{"I-PERSON"},{"O"}]`.
  - `test_allowed_tags_partial`: a conll example's `O` token allows exactly `{"O"}` plus B-/I- of ADDRESS, DATE,
    FINANCIAL_FIGURE, CONTRACT_ID, PROJECT and NUM_ID (13 tags). Its `B-ORG` token allows `{"B-ORG"}`.
  - `test_list_splits_order`: for `tiny_dataset`, gives `["train","dev","test_conll2003","test_realistic"]`.
  - `test_load_split_missing`: a missing split raises `FileNotFoundError` naming the path.
- [ ] **Step 2: Run** `uv run pytest tests/train/test_data.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the three functions in `src/qshield/train/data.py`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: load dataset splits and compute partial-label allowed tags`.

### Task 3: Entity metrics

**Files:**
- Create: `src/qshield/eval/__init__.py`, `src/qshield/eval/metrics.py`
- Test: `tests/eval/test_metrics.py`

**Interfaces:**
- Consumes: `bio_to_spans`, `Example`, `SOURCE_ANNOTATED` (only for the negative rule below).
- Produces `split_metrics(split: str, examples: list[Example], pred_tags: list[list[str]]) -> dict[str, float]` with
  keys:
  - `<split>/f1_micro`, `<split>/f1_macro`, `<split>/precision_micro`, `<split>/recall_micro`;
  - `<split>/f1/<LABEL>`;
  - `<split>/f1_lang/<lang>`;
  - `<split>/f1_script/<lang>-<script>`, e.g. `kk-cyrl` and `kk-latn`;
  - `<split>/f1_source/<source>`;
  - `<split>/fp_per_1k` and `<split>/fp_per_1k/<LABEL>`. Only for negatives: examples with no gold spans whose
    `annotated_labels` is all of `MODEL_LABELS`. The value is predicted spans per 1,000 tokens.

  Macro = mean of per-label F1 over labels that appear in the gold data.

- [ ] **Step 1: Write the failing tests.**
  - `test_strict_match`: a predicted span with the right label but a wrong end token counts as one FP and one FN.
  - `test_unannotated_labels_ignored`: a conll example with a predicted DATE span leaves precision unchanged.
  - `test_matches_seqeval_when_fully_annotated`: on `tiny_dataset` `llm` examples with perturbed predictions,
    `f1_micro` equals `seqeval.metrics.f1_score(..., mode="strict", scheme=IOB2)` to 1e-9.
  - `test_empty_slice_omitted` (Review Focus 4): no `f1/PROJECT` key when PROJECT is absent from gold and
    predictions. `f1/ADDRESS == 0.0` when ADDRESS has gold but no predictions.
  - `test_fp_per_1k`: 2 predicted spans over 400 negative tokens gives `fp_per_1k == 5.0`.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** `split_metrics`. Use own span matching over `bio_to_spans`, with seqeval only in the
  test.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: strict entity metrics with per-source label masks`.

### Task 4: Pipeline metrics and the regression set

**Files:**
- Create: `src/qshield/eval/pipeline.py`, `src/qshield/eval/regression.py`, `resources/regression/cases.yaml`
- Test: `tests/eval/test_pipeline.py`, `tests/eval/test_regression.py`

**Interfaces:**
- Consumes: `qshield.rules.engine.apply_rules(text, model_spans, candidate_union) -> list[Entity]`, `bio_to_spans`.
- Produces:
  - `DIGIT_TYPES = ("IIN","PHONE","DOC_NUMBER","CARD","IBAN","BANK_ACCOUNT","NUM_ID")`.
  - `pipeline_metrics(split, examples, pred_tags, candidate_union: bool = True) -> tuple[dict[str, float],
    dict[str, dict[str, int]]]`.
    - Gold final entities are `apply_rules(text, gold_spans, candidate_union=False)`; predicted ones are
      `apply_rules(text, pred_spans, candidate_union)`.
    - Metric keys: `<split>/pipe_f1/<TYPE>` and `<split>/pipe_f1_micro`, strict on character offsets plus type.
    - Confusion matrix: `gold_type -> pred_type -> count` over `DIGIT_TYPES`, plus `"MISSED"` and `"SPURIOUS"`,
      on character-exact span matches.
  - `Case` dataclass: `id`, `text`, `expect: list[{text, type}]`, `forbid: list[str]`, `rules_only: bool`.
  - `load_cases(path) -> list[Case]`.
  - `run_regression(predictor: Predictor | None, cases) -> list[str]`: one failure message per broken case.
    `predictor=None` runs the rules with no model spans and only applies to `rules_only` cases.

- [ ] **Step 1: Write `resources/regression/cases.yaml`.** At least these cases:
  - Notebook example (rules only): `"87 781 278 397"` → PHONE.
  - Notebook example (rules only): `"99 06 21 412 497"` → IIN.
  - Rules only: a 12-digit run with a bad checksum gives no IIN.
  - Rules only: an email → EMAIL.
  - `"dias izdibayev"` (lower-case Latin) → PERSON.
  - `"Мен ml engineer болып жұмыс істеймін"`: forbid `"ml engineer"`.
  - `"I live in Almaty"`: forbid `"Almaty"`.
  - `"скидка 30%"`: forbid `"30"`.
  - `"in 2024"`: forbid `"2024"`.
- [ ] **Step 2: Write the failing tests.**
  - `test_pipeline_phone_vs_iin_confusion`: a gold spaced IIN that the model tags NUM_ID lands in
    `confusion["IIN"]["IIN"]`. A model that misses it lands in `confusion["IIN"]["MISSED"]`.
  - `test_rules_only_cases_pass`: `run_regression(None, [c for c in cases if c.rules_only]) == []`.
  - `test_regression_reports_forbidden`: a fake predictor that tags "Almaty" as ADDRESS yields exactly one failure
    naming the case id.
- [ ] **Step 3: Run** the tests. Expected: FAIL.
- [ ] **Step 4: Implement** `pipeline.py` and `regression.py`.
- [ ] **Step 5: Run** the tests. Expected: PASS.
- [ ] **Step 6: Commit** with `feat: pipeline metrics, digit-type confusion and the regression set`.

### Task 5: Experiment config, predictor contract and `qshield train`

**Files:**
- Create: `src/qshield/train/config.py`, `src/qshield/train/registry.py`, `src/qshield/train/runner.py`
- Modify: `src/qshield/cli.py` (commands `train` and `eval regression`)
- Test: `tests/train/test_runner.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: Tasks 2–4, `qshield.tracking.start_run`, `tracking_uri`, `AwsSettings.from_env`.
- Produces:
  - `ExperimentConfig`, a frozen dataclass:
    - `name`, `family`, `dataset_version`;
    - `seed: int = 13`, `head: str = "softmax"`, `round: int = 1`;
    - `model: dict`, `train: dict`;
    - `job: JobConfig`, which holds `instance_types: list[str]`, `max_runtime_s: int = 43200`,
      `volume_gb: int = 100`, `spot: bool = True`.

    `load_experiment(path) -> ExperimentConfig` rejects unknown keys and a `head` outside `{"softmax","crf"}`.
  - `Predictor` Protocol: `predict(self, batch: list[list[str]]) -> list[list[str]]`. It returns one tag per input
    token and `[]` for an empty token list.
  - `Family` Protocol, one module per family, registered in `registry.FAMILIES: dict[str, str]` (family →
    module path):
    - `train(cfg, data_root: Path, model_dir: Path, ckpt_dir: Path) -> None`;
    - `load(model_dir: Path) -> Predictor`.
  - `write_model_meta(model_dir, cfg)` writes `qshield_model.json` with `{family, head, tags: BIO_TAGS, config}`.
    `load_predictor(model_dir) -> Predictor` reads it, checks the tags, and dispatches.
  - `run_training(cfg_path, data_root, model_dir, ckpt_dir) -> dict[str, float]`. It trains, writes the meta, and
    predicts every split from `list_splits` in batches of 64. Then:
    - It merges `split_metrics` and `pipeline_metrics` for all splits except `train`.
    - For `dev`, it also logs `dev/pipe_f1_micro_nounion`, from `pipeline_metrics(..., candidate_union=False)`. That
      is the evidence for the spec 12 decision on whether candidate union is on by default.
    - It writes `model_dir/metrics.json` and `model_dir/confusion.json`.
    - It logs params, metrics and `confusion.json` to MLflow experiment `qshield-ner`. The run name is `cfg.name`,
      with the tags in Global Constraints.
    - MLflow run id persistence (Review Focus 3): the run id is saved to `ckpt_dir/mlflow_run_id`. A restart reuses
      that run instead of creating a new one. Add `run_id: str | None` support to `start_run` for this.
  - CLI:
    - `qshield train CONFIG --data DIR --out DIR --checkpoints DIR`;
    - `qshield eval regression MODEL_DIR [--cases PATH]`, which exits 1 if any case fails.

- [ ] **Step 1: Write the failing tests.** All use a test-only family `tests.train.fake_family`, registered through
  monkeypatch, that predicts gold tags for `dev` and all-`O` otherwise.
  - `test_run_training_writes_metrics`: `metrics.json` has `dev/f1_micro == 1.0` and a `test_realistic/f1_micro`
    key, and has no `train/` keys.
  - `test_load_predictor_rejects_other_tags`: edit `tags` in `qshield_model.json`; `load_predictor` raises
    `ValueError`.
  - `test_resume_reuses_mlflow_run` (marked `mlflow`, local file store): two calls with the same `ckpt_dir` create
    one run.
  - `test_predict_empty_tokens` (Review Focus 5): `load_predictor(...).predict([[]]) == [[]]`.
  - `test_cli_train_smoke`: `CliRunner` with the fake family exits 0.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** `config.py`, `registry.py`, `runner.py`, the `start_run(run_id=...)` support and the CLI
  commands.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: experiment configs, predictor contract and qshield train`.

### Task 6: CRF and averaged perceptron family

**Files:**
- Create: `src/qshield/train/features.py`, `src/qshield/train/families/__init__.py`,
  `src/qshield/train/families/crfsuite.py`, `configs/experiments/round1/crf.yaml`,
  `configs/experiments/round1/perceptron.yaml`
- Test: `tests/train/test_features.py`, `tests/train/test_crfsuite.py`

**Interfaces:**
- Consumes: Task 5 contracts, `detect_script`, the resources (`names/*.txt`, `orgs.txt`, `streets_kk.txt`,
  `keywords.yaml`).
- Produces:
  - `Gazetteers.load(resources_dir) -> Gazetteers`.
  - `sentence_features(tokens: list[str], gaz: Gazetteers) -> list[dict[str, object]]`. Features per spec 6.1, with a
    ±2 window:
    - lower-cased word;
    - prefixes and suffixes of 1–4 characters;
    - shape (`Xxxx`, `dddd`, `X.d`, collapsed runs);
    - script;
    - length bucket;
    - flags `in_first_names`, `in_surnames`, `org_suffix` (ТОО/АО/ИП/LLP/LLC/JSC), `street_marker`.
  - Family `crfsuite`, which serves both the `crf` and `perceptron` experiments. Its `model` keys:
    - `algorithm`: `lbfgs` or `ap`;
    - `c1_grid` (default `[0.05, 0.1, 0.25]`) and `c2_grid` (default `[0.01, 0.05, 0.1]`), for `lbfgs`;
    - `max_iterations` (default 200, or 50 for `ap`).

    The grid picks the pair with the best `dev/f1_micro` and refits on train with it. The model is saved as
    `model_dir/crf.crfsuite`.
  - Configs: `crf.yaml` and `perceptron.yaml`, both `family: crfsuite` with `job.instance_types:
    [ml.c7i.4xlarge]`, `dataset_version: v1`.

- [ ] **Step 1: Write the failing tests.**
  - `test_shape_and_script`: `"Иван"` gets shape `Xxxx` and script `cyrl`; `"87781278397"` gets shape `dddd`.
  - `test_window_features`: token 0 has no `-1:` features and has `+1:lower`.
  - `test_crf_learns_tiny`: `run_training` on `tiny_dataset` with `crf.yaml` (grids of one value) gives
    `dev/f1_micro > 0`.
  - `test_crf_predictor_roundtrip`: a loaded predictor reproduces its in-training predictions.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** `features.py`, the `crfsuite` family and the two configs.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: CRF and averaged perceptron family`.

### Task 7: Partial-label losses and a constrained CRF layer (PyTorch)

**Files:**
- Create: `src/qshield/train/torch_crf.py`, `src/qshield/train/decode.py`
- Test: `tests/train/test_torch_crf.py`

**Interfaces:**
- Produces:
  - `allowed_mask(sets: list[frozenset[str]], length: int) -> torch.BoolTensor`, of shape `[length, num_tags]`,
    padded rows all-True.
  - `partial_softmax_nll(logits [B,T,K], allowed [B,T,K], mask [B,T]) -> Tensor`. This is the mean over masked
    positions of `-(logsumexp(logits[allowed]) - logsumexp(logits))`.
  - `PartialCRF(num_tags)`, an `nn.Module` with `transitions`, `start`, `end`:
    - `nll(emissions, allowed, mask) -> Tensor`, equal to `logZ(all paths) - logZ(paths through allowed)`, batch
      mean. Both terms come from the forward algorithm; the constrained one sets disallowed emissions to `-inf`.
    - `decode(emissions, mask) -> list[list[int]]`.
  - `bio_transition_mask() -> np.ndarray [K,K]`, and `viterbi_np(emissions: np.ndarray [T,K], transitions, start,
    end) -> list[int]`. These are used by both torch decode and ONNX decode. Invalid BIO moves get `-inf`: `O → I-X`,
    `B-X → I-Y` and `I-X → I-Y` for Y ≠ X, and start → `I-*`.

- [ ] **Step 1: Write the failing tests** on K=5, T=3, with brute-force enumeration over all K^T paths.
  - `test_crf_nll_full_allowed_is_zero_gap`: all-True `allowed` gives `nll == 0` to 1e-5.
  - `test_crf_nll_one_hot_matches_bruteforce`: one-hot `allowed` equals the brute-force gold-path NLL to 1e-5.
  - `test_crf_nll_partial_matches_bruteforce`: a mixed `allowed` equals the brute-force marginal.
  - `test_softmax_partial`: one-hot `allowed` equals `F.cross_entropy`.
  - `test_decode_valid_bio`: random emissions, 200 trials; decoding never produces an invalid BIO move.
    `viterbi_np` equals `PartialCRF.decode`.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** the module (log-space forward algorithm; no external CRF package).
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: partial-label softmax and CRF losses with BIO-constrained decoding`.

### Task 8: Pretrained-encoder family (`hf`)

**Files:**
- Create: `src/qshield/train/families/hf.py`, `tests/train/hf_helpers.py`, and one file per model in
  `configs/experiments/round1/`: `mdeberta.yaml`, `xlmr.yaml`, `mmbert-small.yaml`, `mmbert-base.yaml`,
  `minilm.yaml`, `distilmbert.yaml`
- Test: `tests/train/test_hf.py`

**Interfaces:**
- Consumes: Tasks 2, 5 and 7.
- Produces:
  - `load_backbone(name: str) -> tuple[PreTrainedTokenizerFast, PreTrainedModel]`:
    - `microsoft/Multilingual-MiniLM-L12-H384` loads `XLMRobertaTokenizer` (converted to fast) with `BertModel`;
    - names containing `mmBERT` or `ModernBERT` load with `attn_implementation="sdpa"` for training and
      `"eager"` for export;
    - anything else loads `AutoTokenizer` + `AutoModel`.
  - `TokenTagger(nn.Module)` = encoder + dropout 0.1 + `Linear(hidden, K)` + optional `PartialCRF`.
    `forward(input_ids, attention_mask) -> logits [B,S,K]`.
  - `align(words: list[str], tokenizer, max_length=256) -> Encoded`, carrying `input_ids`, `attention_mask` and
    `first_subword: list[int | None]` (one per word; `None` when the word was truncated or produced no pieces).
  - Family `hf`, `train(...)`:
    - hyperparameters from Global Constraints, overridable in `cfg.train`;
    - the loss is `partial_softmax_nll` or `PartialCRF.nll` on first-subword positions;
    - checkpoints go to `ckpt_dir/last/` after every epoch, holding model, optimizer, scheduler, epoch, best dev F1
      and RNG state; resume when it exists;
    - the best-dev weights are saved to `model_dir/` as `model.safetensors`, `tagger.json` (backbone name, head,
      hidden, K) and the tokenizer files;
    - the metric `dev/kk_unk_rate` is the share of kk dev words whose first piece is the UNK id (spec 6: drop
      distil-mBERT early if high);
    - logs `train/loss` and `dev/f1_micro` per epoch.
  - `load(model_dir) -> Predictor`. It runs torch on CPU, `torch.set_num_threads` is left to the caller, and words
    without a first subword get `O`.
  - Six round-1 configs:
    - `family: hf`, `head: softmax`, `model.name` set to the spec's HF id;
    - `job.instance_types: [ml.g6.xlarge, ml.g5.xlarge, ml.g6e.xlarge]`, `job.spot: true`;
    - mmBERT-base, mdeberta and xlmr get `train.batch_size: 16` with `train.grad_accum: 2`.

    Ruling P3-R2: CRF-head variants are round 2 (spec 11a). The `head: crf` path is still tested here.
- `tests/train/hf_helpers.py`: `tiny_backbone(tmp_path) -> str` builds a `BertConfig` (hidden 32, 2 layers, 2 heads)
  and a WordPiece `PreTrainedTokenizerFast` trained with `tokenizers` on the `tiny_dataset` texts, and saves both to
  a directory. That directory is used as `model.name`.

- [ ] **Step 1: Write the failing tests.**
  - `test_align_first_subword`: `["Иван", "Petrov"]` gives two non-`None` indices, increasing.
  - `test_align_truncation` (Review Focus 1): 400 words with `max_length=32` gives `first_subword[k] is None` for
    every word after the cut, and `predict` returns 400 tags with `O` there.
  - `test_align_zero_piece_word` (Review Focus 2): `["a", "​", "b"]` gives `None` for the middle word, and
    `b` still maps to its own piece.
  - `test_hf_softmax_trains_tiny` and `test_hf_crf_trains_tiny`: `run_training` with the tiny backbone, 2 epochs,
    gives a finite loss and writes `model.safetensors` and `metrics.json`.
  - `test_hf_resume` (Review Focus 3): stop after epoch 1 by monkeypatching epochs to 1, then rerun with 2 epochs and
    the same `ckpt_dir`. The log shows a resume from epoch 1, and only one epoch is trained.
  - `test_minilm_loader_branch`: monkeypatch the `from_pretrained` functions and assert `XLMRobertaTokenizer` and
    `BertModel` are used for the MiniLM name.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** the `hf` family and the six configs.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: pretrained-encoder token classification family with partial-label heads`.

### Task 9: ONNX export and int8 quantisation

**Files:**
- Create: `src/qshield/export/__init__.py`, `src/qshield/export/onnx.py`
- Modify: `src/qshield/train/families/hf.py` (call export at the end of `train` when `cfg.train.export_onnx`,
  default true)
- Test: `tests/export/test_onnx.py`

**Interfaces:**
- Consumes: `TokenTagger`, `load_backbone`, `viterbi_np`.
- Produces:
  - `export_onnx(model_dir: Path) -> dict[str, Path]`:
    - writes `model.onnx` (inputs `input_ids` and `attention_mask`, dynamic batch and sequence, output `logits`,
      opset 17, `torch.onnx.export` with `dynamo=False`, eager attention);
    - writes `model.int8.onnx` via `onnxruntime.quantization.quantize_dynamic(weight_type=QInt8)`;
    - writes `crf.npz` (transitions, start, end) when the head is CRF.
  - `OnnxPredictor(model_dir, variant: Literal["fp32","int8"], threads: int)`, which implements `Predictor`. It sets
    `intra_op_num_threads=threads` and `inter_op_num_threads=1`, and decodes with argmax or `viterbi_np`.
  - `load_predictor(model_dir, variant="torch"|"fp32"|"int8", threads=4)`. This extends Task 5's function, and
    `variant` defaults to `"torch"`.

- [ ] **Step 1: Write the failing tests** with the tiny backbone.
  - `test_onnx_matches_torch`: fp32 logits equal torch logits within 1e-4 on 3 sentences.
  - `test_int8_runs`: the int8 predictor returns valid BIO tags of the right length.
  - `test_crf_onnx_decode`: for a CRF-head model, ONNX fp32 tags equal torch tags.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** `export/onnx.py` and the hook in `hf.train`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: export taggers to ONNX fp32 and dynamic int8`.

### Task 10: CPU latency and variant-quality benchmark

**Files:**
- Create: `src/qshield/bench/__init__.py`, `src/qshield/bench/latency.py`, `src/qshield/bench/run.py`
- Modify:
  - `src/qshield/cli.py`: `qshield bench`;
  - `src/qshield/aws/jobs.py`: input alias `run:<training-job-name>` → `s3://<bucket>/runs/<name>/<name>/output/`
    (check the real layout against `OutputDataConfig`), and output alias `benchmarks` →
    `s3://<bucket>/benchmarks/`.
- Test: `tests/bench/test_latency.py`, `tests/bench/test_run.py`, `tests/aws/test_jobs.py`

**Interfaces:**
- Consumes: `load_predictor`, `pretokenize`, `apply_rules`, `split_metrics`, `pipeline_metrics`.
- Produces:
  - `make_inputs(texts: list[str], n_tokens: int, count: int = 50) -> list[str]`. It concatenates
    `test_realistic` texts until ≥ `n_tokens` pre-tokens, then cuts at exactly `n_tokens`, giving `count` distinct
    inputs. "128-token prompt" means 128 pre-tokens; this is ruling P3-R3.
  - `pipeline_call(predictor) -> Callable[[str], list[Entity]]`, which runs pretokenize → `predict` →
    `bio_to_spans` → `apply_rules`. Empty text returns `[]`.
  - `measure(call, inputs, warmup=20, iters=200) -> dict[str, float]` with keys `p50_ms`, `p95_ms`, `p99_ms` and
    `throughput_per_s`, measured with `time.perf_counter_ns` at batch size 1.
  - `bench_model(model_dir, data_root, threads: list[int], lengths: list[int]) -> dict`:
    - Variants are `torch` (hf only), `native` (crfsuite), `fp32` and `int8` (hf only).
    - Each (variant, threads) pair runs in a fresh subprocess. It reports the latency for every length and its own
      peak RSS (`psutil.Process().memory_info().rss` max, sampled after each call).
    - It also computes `test_realistic/f1_micro` and `test_realistic/pipe_f1_micro` per variant.
    - It reports the on-disk size per variant in MB.
    - Metric keys: `bench/<variant>/t<threads>/len<L>/p95_ms` (likewise p50, p99, throughput),
      `bench/<variant>/t<threads>/rss_mb`, `bench/<variant>/size_mb`, `bench/<variant>/test_realistic/f1_micro`.
  - `qshield bench --models DIR --data DIR --out DIR [--threads 1,4] [--lengths 32,128,512]`:
    - extracts every `model.tar.gz` under `--models`;
    - benches each model;
    - writes `out/<model-name>.json`;
    - logs one MLflow run per model to `qshield-bench`, tagged with `train_job` and the training run's tags read from
      `qshield_model.json`.

- [ ] **Step 1: Write the failing tests.**
  - `test_make_inputs_exact_length`: every input pre-tokenises to exactly 32 tokens.
  - `test_measure_keys`: a fake call that sleeps 1 ms gives `p50_ms` ≈ 1 (between 0.9 and 5).
  - `test_pipeline_call_empty` (Review Focus 5): `pipeline_call(pred)("") == []`.
  - `test_bench_crf_tiny`: `bench_model` on a tiny CRF model, threads `[1]`, lengths `[32]`, iters patched to 5,
    has the keys `bench/native/t1/len32/p95_ms` and `bench/native/test_realistic/f1_micro`.
  - `test_run_alias_resolves`: in `tests/aws/test_jobs.py`, `inputs: {m0: "run:qshield-xlmr-2026..."}` resolves to
    the runs output prefix, and preflight treats an empty prefix as a problem.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** the bench modules, the CLI command and the job aliases.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: CPU latency benchmark of model plus rules, with per-variant F1`.

### Task 11: Experiment launching and the sweep

**Files:**
- Create: `src/qshield/train/launch.py`
- Modify: `src/qshield/cli.py` (`launch-experiment`, `sweep`, `bench-launch`), `docs/runbook-aws.md`
- Test: `tests/train/test_launch.py`

**Interfaces:**
- Consumes: `ExperimentConfig`, `JobSpec`, `launch`, `preflight`, `describe_job`, quota lookup (`quota_name`,
  `_find_quota`).
- Produces:
  - `job_spec_for(cfg, cfg_path: str, instance_type: str) -> JobSpec`:
    - name `cfg.name`, kind `training`;
    - image `gpu` if family is `hf`, else `cpu`;
    - `inputs={"dataset": f"dataset:{cfg.dataset_version}"}`;
    - command `["train", cfg_path, "--data", "{input:dataset}", "--out", "{model}", "--checkpoints",
      "{checkpoints}"]`;
    - `spot`, `max_runtime_s` and `volume_gb` from `cfg.job`;
    - `dataset_version=cfg.dataset_version`.
  - `plan_sweep(cfgs, quotas: dict[str, int], running: dict[str, int]) -> list[tuple[ExperimentConfig, str]]`. It
    assigns each config the first instance type in `cfg.job.instance_types` with free quota (spot quota when
    `spot`). Configs without a slot are left for later.
  - `qshield sweep DIR_OR_FILES... [--wait] [--poll-s 60]`:
    - launches what fits;
    - with `--wait`, polls `describe_job` and launches queued configs as slots free;
    - prints a final table: name, job, instance, status;
    - writes `data/sweeps/<UTC timestamp>.json`.
  - `qshield bench-launch JOB_NAME... [--instance ml.c7i.2xlarge]`. It builds a processing JobSpec:
    - inputs `m0..mN: run:<job>` and `dataset: dataset:<v>`;
    - output `bench: benchmarks`;
    - command `bench --models {input:...}`. Since there is one input per model, `bench` accepts `--models` multiple
      times.
  - `docs/runbook-aws.md`: a "Training and benchmark" section with the commands above and a cost note. A spot
    GPU-hour on g6.xlarge is about a third of on-demand (about $1.0/h). MLflow must be started first
    (`qshield mlflow start`, $0.886/h) and stopped after.

- [ ] **Step 1: Write the failing tests.**
  - `test_job_spec_for_hf`: image `gpu`, spot true, the command placeholders resolve in `resolve_command(...,
    local=True)`.
  - `test_plan_sweep_spreads_gpu`: 6 hf configs with quotas `{g6:1, g5:1, g6e:1}` give 3 launches on 3 distinct
    types.
  - `test_plan_sweep_cpu`: 2 crfsuite configs with c7i.4xlarge quota 4 launch both.
  - `test_sweep_queues_and_launches_on_completion`: with a fake launcher and a fake `describe_job` that returns
    `Completed` on the second poll, all 6 hf configs are launched in total and `sleep` is called with the poll
    interval.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** `launch.py`, the three CLI commands and the runbook section.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: launch experiments and sweep them across GPU quotas`.

### Task 12: Round-1 report

**Files:**
- Create: `src/qshield/report.py`
- Modify: `src/qshield/cli.py` (`qshield report`)
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: MLflow `search_runs` on `qshield-ner` and `qshield-bench`.
- Produces:
  - `collect(train_runs, bench_runs) -> list[Row]`. A Row holds model, head, variant, `f1_realistic`,
    `pipe_f1_realistic`, per-label F1, `fp_per_1k`, `kk_latn_f1`, `p95_128_t4`, `p95_128_t1`, `size_mb` and
    `rss_mb`. Bench runs are joined to training runs by the `train_job` tag.
  - `pareto(rows) -> list[Row]`: rows not dominated on (`f1_realistic` higher, `p95_128_t4` lower).
  - `write_report(rows, out_dir)`. It writes `report.md`: a table sorted by `f1_realistic`, Pareto rows marked, rows
    over the 200 ms ceiling (spec 3) flagged, then per-label and per-script tables. It also writes `pareto.png`, a
    scatter of F1 vs p95 with a dashed line at 200 ms.
  - `qshield report --round 1 --out reports/round1/`.

- [ ] **Step 1: Write the failing tests** with fake run objects.
  - `test_pareto`: of 4 rows, the 2 non-dominated are returned.
  - `test_ceiling_flag`: a row with `p95_128_t4 = 250` is flagged in `report.md`.
  - `test_png_written`: `pareto.png` exists and is non-empty.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement** `report.py` and the CLI command.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** with `feat: round-1 quality vs latency report with Pareto chart`.

### Task 13: Live round 1 on SageMaker

This task is operational; the controller runs it. Ask the user before any step that spends more than the
estimate given here.

- [ ] **Step 1: Prepare.** Run `qshield mlflow start`. Build and push both images: `qshield image build cpu`, `push
  cpu`, `build gpu`, `push gpu`.
- [ ] **Step 2: Smoke.** On dataset `smoke-1`, run `qshield launch-experiment` for `crf.yaml` and `xlmr.yaml`, with
  `dataset_version` overridden to `smoke-1` and `train.epochs: 1`. Expected: both jobs `Completed`, `metrics.json`
  in `model.tar.gz`, and runs visible in MLflow. Then run `qshield bench-launch` on the two jobs. Expected: bench JSON
  in `benchmarks/`.
- [ ] **Step 3: Sweep.** Run `qshield sweep configs/experiments/round1 --wait` on `v1`. Estimate: 6 GPU jobs at
  ~1–3 h spot each, plus 2 CPU jobs, plus MLflow for the duration, ≈ $30–60.
- [ ] **Step 4: Benchmark.** Run `qshield bench-launch` on all 8 completed jobs.
- [ ] **Step 5: Check and report.**
  - Run `qshield report --round 1 --out reports/round1/`, and `qshield eval regression` on the best model.
  - Check `dev/kk_unk_rate` for distil-mBERT and record whether it is dropped.
  - Stop MLflow.
  - Commit `reports/round1/`.
- [ ] **Step 6: Record** the round-2 survivors (Pareto front) in the ledger as input to plan 4.
