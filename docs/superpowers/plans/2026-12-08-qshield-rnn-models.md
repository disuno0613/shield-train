# QShield RNN / ID-CNN Models Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and benchmark spec models 3–5: BiLSTM-CRF + char-CNN, BiGRU-CRF + char-BiLSTM, ID-CNN-CRF.

**Architecture:** One new family, `rnn`, with a shared tagger (word embedding + char encoder → context encoder → linear → `PartialCRF`). The context encoder and char encoder are chosen by config. It plugs into the existing runner, ONNX variants, benchmark and report.

**Tech Stack:** PyTorch, onnxruntime, safetensors. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-05-multilingual-pii-ner-design.md` (§6, §8.2, §9, §11a)

## Global Constraints

- Random init; no fastText vectors (optional ablation, not in this plan).
- Consume the dataset's pre-tokenised words and emit `qshield.labels.BIO_TAGS`.
- Head is always `crf`, using `qshield.train.torch_crf.PartialCRF` with `qshield.train.data.allowed_tags` (partial labels). `head: softmax` raises `ValueError`.
- Round 1 rules: 1 seed (13), default hyperparameters, `dataset_version: v1`, `round: 1`.
- `predict` returns one tag per token, `[]` for an empty token list, and never drops words.
- Family contract: `train(cfg, data_root, model_dir, ckpt_dir)`, `load(model_dir) -> Predictor`.
- Tests: `PY=C:/Users/izdib/AppData/Local/Packages/Claude_pzs8sxrjxfjjc/LocalCache/Local/uv-envs/qshield-core-312/Scripts/python.exe`, then `$PY -m pytest …`.
- Never stage `test_kz_gliner.ipynb`, `test_xlmr.ipynb`, `data/` or `configs/aws.local.yaml`. Work on branch `feat/rnn-models`; do not push or merge.

## Review Focus

- A word longer than `max_chars` (email, IBAN, URL): truncated for the char encoder, still tagged. (Task 1)
- Padding: a sentence tagged inside a batch of longer ones gives the same emissions as alone. (Task 2)
- A sentence longer than `max_length` words: windowed, every word tagged. (Task 3)
- Words and characters unseen in training (Kazakh Latin, emoji): UNK, no crash. (Tasks 1, 3)
- ONNX at a batch size, length and word length different from the trace: same tags as torch. (Task 4)

---

### Task 1: Vocabulary and batching

**Files:**
- Create: `src/qshield/train/rnn/__init__.py`, `src/qshield/train/rnn/vocab.py`
- Test: `tests/train/test_rnn_vocab.py`

**Interfaces:**
- Produces:
  - `PAD = 0`, `UNK = 1`
  - `@dataclass(frozen=True) Vocab(words: dict[str, int], chars: dict[str, int], max_chars: int)`
  - `build_vocab(sentences: list[list[str]], *, min_freq: int = 2, max_words: int = 100_000, max_chars: int = 30) -> Vocab`
  - `Vocab.encode(batch: list[list[str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: `word_ids [B,T]`, `char_ids [B,T,C]`, `lengths [B]`, all int64. Every sentence is non-empty. `C` is the longest (truncated) word in the batch.
  - `Vocab.save(path: Path)`, `Vocab.load(path: Path) -> Vocab` (UTF-8 JSON)

Words are looked up lowercased; characters keep case (case is the main PERSON/ORG signal).

- [ ] **Step 1: Write the failing tests**

```python
def test_words_are_lowercased_and_rare_words_are_unk():
    v = build_vocab([["Астана", "астана", "once"]])
    word_ids, _, _ = v.encode([["АСТАНА", "once", "🙂"]])
    assert word_ids[0, 0] > UNK and word_ids[0, 1] == UNK and word_ids[0, 2] == UNK

def test_chars_keep_case_and_unseen_chars_are_unk():
    v = build_vocab([["Aa"]])
    _, char_ids, _ = v.encode([["Aa🙂"]])
    assert len({int(char_ids[0, 0, 0]), int(char_ids[0, 0, 1])}) == 2
    assert char_ids[0, 0, 2] == UNK

def test_long_word_is_truncated_and_padding_is_zero():
    v = build_vocab([["x" * 50]], max_chars=30)
    word_ids, char_ids, lengths = v.encode([["x" * 50, "x"], ["x"]])
    assert char_ids.shape == (2, 2, 30) and lengths.tolist() == [2, 1]
    assert word_ids[1, 1] == PAD and not char_ids[1, 1].any()

def test_save_load_round_trip(tmp_path):
    v = build_vocab([["Қала", "қала"]])
    v.save(tmp_path / "vocab.json")
    assert Vocab.load(tmp_path / "vocab.json") == v
```

- [ ] **Step 2:** `$PY -m pytest tests/train/test_rnn_vocab.py -q` → FAIL (module missing)
- [ ] **Step 3:** Implement. Ids are assigned by descending count, then the string, so builds are deterministic.
- [ ] **Step 4:** Same command → PASS
- [ ] **Step 5:** Commit `feat: add word and char vocabulary for rnn taggers`

### Task 2: Tagger model

**Files:**
- Create: `src/qshield/train/rnn/model.py`
- Test: `tests/train/test_rnn_model.py`

**Interfaces:**
- Consumes: array shapes from `Vocab.encode`.
- Produces:
  - `@dataclass(frozen=True) Arch(encoder: str, char_encoder: str, word_dim=100, char_dim=30, char_filters=50, char_hidden=25, hidden=256, layers=1, filters=300, dilations=(1, 1, 2), iterations=4, dropout=0.5)`
    - `encoder` ∈ `{"bilstm", "bigru", "idcnn"}`, `char_encoder` ∈ `{"cnn", "lstm"}`; anything else raises `ValueError`.
  - `RnnTagger(arch: Arch, n_words: int, n_chars: int, num_tags: int)`, attribute `crf: PartialCRF`, `forward(word_ids, char_ids, lengths) -> emissions [B,T,num_tags]`

Decisions:
- char-CNN: width 3, same padding, max-pool over real characters only.
- char-BiLSTM: concatenated final states; padding words are given length 1 (packing rejects 0).
- BiLSTM/BiGRU: `pack_padded_sequence(..., enforce_sorted=False)`; `hidden` is per direction.
- ID-CNN (Strubell): a linear projection to `filters`, then one block of width-3 dilated convolutions with ReLU, applied `iterations` times with shared weights. Zero the padding positions after every convolution. It uses the char-CNN too, because word-only input is mostly UNK on this data.
- Dropout on the concatenated input and on the encoder output.

- [ ] **Step 1: Write the failing tests**

```python
CASES = [("bilstm", "cnn"), ("bigru", "lstm"), ("idcnn", "cnn")]
SENTS = [["Иван", "Петров", "работает", "в", "Газпром"], ["a"], ["bb", "extraordinarilylongword"]]

@pytest.mark.parametrize("encoder,char_encoder", CASES)
def test_padding_does_not_change_emissions(encoder, char_encoder):
    torch.manual_seed(0)
    v = build_vocab(SENTS, min_freq=1)
    model = RnnTagger(Arch(encoder, char_encoder), len(v.words) + 2, len(v.chars) + 2, len(BIO_TAGS)).eval()
    def run(batch):
        return model(*(torch.from_numpy(a) for a in v.encode(batch)))
    together = run(SENTS)
    for i, sent in enumerate(SENTS):
        torch.testing.assert_close(together[i, :len(sent)], run([sent])[0], atol=1e-5, rtol=0)

def test_unknown_encoder_is_rejected():
    with pytest.raises(ValueError):
        Arch("transformer", "cnn")
```

`Vocab.words` and `Vocab.chars` do not hold PAD or UNK: their ids start at 2, so table sizes are `len(...) + 2`.

- [ ] **Step 2:** `$PY -m pytest tests/train/test_rnn_model.py -q` → FAIL
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS
- [ ] **Step 5:** Commit `feat: add BiLSTM, BiGRU and ID-CNN CRF taggers`

### Task 3: The `rnn` family

**Files:**
- Create: `src/qshield/train/families/rnn.py`
- Modify: `src/qshield/train/registry.py` (`FAMILIES`), `src/qshield/train/config.py` (`apply_overrides` accepts `rnn`), `src/qshield/train/launch.py` (`image="gpu"` for `hf` and `rnn`), `src/qshield/cli.py` (the two `--epochs` help strings)
- Test: `tests/train/test_rnn_family.py`; extend the existing config and launch tests

**Interfaces:**
- Consumes: `Vocab`, `build_vocab`, `Arch`, `RnnTagger`.
- Produces:
  - `DEFAULTS = {"lr": 1e-3, "crf_lr": 1e-2, "epochs": 30, "patience": 5, "batch_size": 32, "max_length": 256, "max_grad_norm": 5.0, "weight_decay": 0.01, "word_dropout": 0.05, "min_freq": 2, "export_onnx": True}`
  - `windows(words: list[str], max_length: int) -> list[list[str]]` (`[]` for no words)
  - `train(...)`, `load(model_dir) -> RnnPredictor`, `load_tagger(model_dir) -> tuple[RnnTagger, Vocab, int]` (CPU, eval; the int is `max_length`)
  - Files `VOCAB_FILE = "vocab.json"`, `WEIGHTS_FILE = "model.safetensors"`, `TAGGER_FILE = "tagger.json"` (the `Arch` fields)

Behaviour:
- `cfg.model`: `name`, `encoder`, `char_encoder`, plus optional `Arch` overrides; unknown keys raise `ValueError`.
- Vocabulary is built from train only. Train and dev sentences are windowed at `max_length`, with their allowed sets.
- AdamW with two groups (CRF parameters at `crf_lr`, the rest at `lr`). `word_dropout` replaces word ids with `UNK` during training.
- Early stop on `dev/f1_micro` via `split_metrics`, as in `hf.train`.
- After every epoch write `ckpt_dir/last/state.pt` atomically (model, optimizer, epoch, best, bad, RNG); best weights in `ckpt_dir/best`; a rerun resumes. Publish best to `model_dir`.
- Write `TRAIN_METRICS_FILE` with `dev/kk_unk_rate` (share of kk dev words that map to UNK).
- `export_onnx` is honoured from Task 4 on; until then the tests set it to `False`.

- [ ] **Step 1: Write the failing tests** (`tiny_dataset` fixture; `cfg` built with `train={"epochs": 2, "export_onnx": False, "min_freq": 1}` and small dims)

```python
@pytest.mark.parametrize("encoder,char_encoder", CASES)
def test_train_then_load_predicts_one_tag_per_token(tiny_dataset, tmp_path, encoder, char_encoder):
    ...  # train, registry.write_model_meta, registry.load_predictor
    long = ["сөз"] * 700
    out = predictor.predict([["Qazaq", "🙂"], [], long])
    assert [len(r) for r in out] == [2, 0, 700]
    assert {t for r in out for t in r} <= set(BIO_TAGS)

def test_softmax_head_is_rejected(...):  # pytest.raises(ValueError, match="crf")
def test_unknown_model_key_is_rejected(...):  # pytest.raises(ValueError)
def test_rerun_with_same_checkpoints_trains_no_further_epoch(...):  # second train logs "resumed", model_dir loads
def test_windows():
    assert windows([], 3) == [] and windows(list("abcde"), 3) == [list("abc"), list("de")]
```

Also: `apply_overrides(rnn_cfg, epochs=1).train["epochs"] == 1`, and the rnn job spec has `image == "gpu"`.

- [ ] **Step 2:** `$PY -m pytest tests/train/test_rnn_family.py -q` → FAIL
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `$PY -m pytest tests/train -q` → PASS
- [ ] **Step 5:** Commit `feat: add the rnn model family`

### Task 4: ONNX export, variants and benchmark

**Files:**
- Create: `src/qshield/export/rnn_onnx.py`
- Modify: `src/qshield/train/registry.py` (`load_predictor` fp32/int8 for `rnn`), `src/qshield/bench/run.py` (`variants_for("rnn") == ("torch", "fp32", "int8")`), `src/qshield/train/families/rnn.py` (call the export after publishing)
- Test: `tests/train/test_rnn_onnx.py`

**Interfaces:**
- Consumes: `rnn.load_tagger`, `rnn.windows`; `FP32_FILE`, `INT8_FILE`, `CRF_FILE`, `OPSET` from `qshield.export.onnx`; `viterbi_np`.
- Produces: `export_onnx(model_dir) -> dict[str, Path]`; `RnnOnnxPredictor(model_dir, variant, threads)`

Same staging-then-`os.replace` behaviour and `crf.npz` keys (`transitions`, `start`, `end`) as `export/onnx.py`. Inputs `word_ids`, `char_ids`, `lengths`; dynamic batch, seq and chars axes; legacy exporter (`dynamo=False`).

int8: `quantize_dynamic(..., weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm", "LSTM", "Gather"])`. Conv is excluded because onnxruntime's CPU provider has no signed-int8 `ConvInteger`; GRU has no dynamic quantization. So int8 changes little for BiGRU and ID-CNN; the report says so.

- [ ] **Step 1: Write the failing tests** (train each of the three tiny models once)

```python
def test_fp32_matches_torch_on_shapes_unlike_the_trace(...):
    batch = [["Иван", "Петров"] * 40, ["x" * 45], [], ["Acme", "Corp", "🙂"]]
    assert load_predictor(d, "fp32", 1).predict(batch) == load_predictor(d, "torch").predict(batch)

def test_int8_loads_and_tags_every_token(...)
def test_bench_model_reports_three_variants(...):
    # bench_model(d, tiny_dataset, [1], [8], warmup=0, iters=2) has bench/<v>/size_mb for torch, fp32, int8
```

- [ ] **Step 2:** `$PY -m pytest tests/train/test_rnn_onnx.py -q` → FAIL
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS, then the full suite `$PY -m pytest -q` (~11 min; `test_n_jobs_change_reuses_checkpoints` is known flaky, rerun it alone)
- [ ] **Step 5:** Commit `feat: export and benchmark the rnn family`

### Task 5: Experiment configs

**Files:**
- Create: `configs/experiments/round1/{bilstm-cnn-crf,bigru-lstm-crf,idcnn-crf}.yaml`
- Test: `tests/train/test_rnn_configs.py`

```yaml
name: bilstm-cnn-crf
family: rnn
dataset_version: v1
head: crf
round: 1
seed: 13
model: {name: bilstm-cnn-crf, encoder: bilstm, char_encoder: cnn}
train: {}
job:
  instance_types: [ml.g6.xlarge, ml.g5.xlarge, ml.g6e.xlarge, ml.g6.2xlarge, ml.g5.2xlarge, ml.g6e.2xlarge]
  spot: false
```

The others: `{encoder: bigru, char_encoder: lstm, hidden: 200}` and `{encoder: idcnn, char_encoder: cnn}`.

- [ ] **Step 1:** Test that the three files load, have `family == "rnn"`, `head == "crf"`, and their `model` mapping builds an `Arch`. Run → FAIL
- [ ] **Step 2:** Add the files. Run → PASS
- [ ] **Step 3:** Commit `feat: add round-1 rnn experiment configs`

### Task 6: Train and benchmark on SageMaker (controller, not a subagent)

Paid jobs: **ask the user before submitting.** Region: GPU images in ap-northeast-2, benchmarks in eu-central-1, as for round 2.

- [ ] Build images with `codebuild.build_remote("cpu", tag, settings)` and `build_remote("gpu", tag, seoul)`.
- [ ] Smoke job first: one `bilstm-cnn-crf` with `epochs=1`; check the log for time per epoch and that export succeeds. If an epoch exceeds 20 minutes, or the log does not say `device cuda`, report before continuing.
- [ ] Submit the three jobs, one instance type each; record rows in `data/sweeps/rnn-seoul.json`.
- [ ] Copy `data/report-round1/` aside (the watcher writes there). Check no `watch_bench.py` process is running, then start one on the sweep file.
- [ ] Group the models under `models/round1/<model>/{torch,fp32,int8}/`.
- [ ] Write `docs/round1-rnn-results.md` comparing f1_cyrl and p95 with minilm (0.944 / 34 ms), xlmr (0.952 / 98 ms) and crfsuite (0.826 / 2.9 ms). Commit.
