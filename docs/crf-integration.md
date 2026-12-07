# Integrating the CRF model into qshield

For the engineer who ships the CRF PII tagger in the qshield runtime. The model is a linear-chain CRF (python-crfsuite,
L-BFGS). It runs on CPU in milliseconds and needs no torch, no GPU and no ONNX.

## 1. What to ship

| Item | Where | Notes |
|---|---|---|
| `crf.crfsuite` (23.7 MB) | `s3://qshieldstack-bucket83908e77-e1shfl60wttw/runs/qs-crf-round1-20261206-091453/qs-crf-round1-20261206-091453/output/model.tar.gz` | The model. The tarball also holds `qshield_model.json` (tag list, training config), `metrics.json`, `confusion.json`. |
| `resources/` (129 KB) | repo `resources/` | Gazetteers read by the feature extractor (first names, surnames, ...). **Required at inference.** Ship the same files the model was trained with. |
| Feature code | `src/qshield/train/features.py` | Must be identical to training. See section 6. |
| Tokenizer | `src/qshield/text/tokenize.py` (`pretokenize`, `bio_to_spans`), `src/qshield/text/script.py` | Same tokenizer as training. |
| Rules layer | `src/qshield/rules/` (`engine.py`, `patterns.py`, `validators.py`) | Regex and checksum rules for IBAN, card, phone, email, IIN, document and bank-account numbers. Run after the model. |

Tags (17): `O` plus `B-`/`I-` for PERSON, ORG, ADDRESS, DATE, FINANCIAL_FIGURE, CONTRACT_ID, PROJECT, NUM_ID.
Digit types (IBAN, CARD, IIN, PHONE, DOC_NUMBER, BANK_ACCOUNT) come from the rules layer, not the CRF. The rules layer
also re-types the model's NUM_ID spans.

## 2. Runtime pipeline

```
text
 -> pretokenize(text)                       tokens with character offsets
 -> sentence_features(tokens, gazetteers)   one feature dict per token
 -> Tagger.tag(...)                         BIO tags from the CRF (Viterbi)
 -> bio_to_spans(tokens, tags)              character spans with labels
 -> apply_rules(text, spans)                final entities: model spans + rule matches, no overlaps
```

Reference implementation (works today, see `test_crf.ipynb`):

```python
from pathlib import Path
from qshield.train.registry import load_predictor
from qshield.text.tokenize import pretokenize, bio_to_spans
from qshield.rules.engine import apply_rules

predictor = load_predictor(Path("models/qs-crf-round1-20261206-091453"))   # cwd must contain ./resources

def detect(text: str):
    toks = pretokenize(text)
    tags = predictor.predict([[t.text for t in toks]])[0]
    return apply_rules(text, bio_to_spans(toks, tags))      # list[Entity(start, end, type, text, source)]
```

`load_predictor` reads `qshield_model.json`, checks the tag list, and builds the gazetteers from the `resources_dir`
recorded there (`resources`, relative to the working directory). In the service, pass an absolute path or set the cwd.

## 3. Dependencies

- Python 3.11 or 3.12.
- `python-crfsuite` (installed by `sklearn-crfsuite>=0.5`). Inference needs only `pycrfsuite`; the `CrfPredictor`
  wrapper uses `sklearn_crfsuite.CRF`, but a bare `pycrfsuite.Tagger` is enough:
  `tagger.open("crf.crfsuite"); tagger.tag(xseq)` where `xseq` is the list of feature dicts from `sentence_features`.
- No torch, transformers or onnxruntime.
- Thread safety: a `Tagger` is not thread-safe. Use one per worker thread or process, or a lock.

## 4. Cost

Measured on SageMaker `ml.c7i` CPU, 1 thread (bench job `qs-bench-20261206-145626`, full report in
`s3://.../benchmarks/qs-crf-round1-20261206-091453.json`):

| Tokens | p50 | p95 | Throughput |
|---|---|---|---|
| 32 | 0.64 ms | 0.76 ms | ~1,560 seq/s |
| 128 | 2.7 ms | 2.9 ms | ~375 seq/s |
| 512 | 10.4 ms | 10.9 ms | ~94 seq/s |

Memory: 233 MB resident (model 24 MB, the rest is the interpreter and gazetteers). These numbers cover the CRF
call only; add the feature extraction time in Python when you size the service.

## 5. Quality and acceptance criteria

Held-out `test_realistic` (LLM-generated realistic documents, dataset `v1`), strict entity match:

| Metric | Value |
|---|---|
| `f1_cyrl` (the headline number: Cyrillic scripts) | **0.826** |
| `f1_micro` / `f1_macro` | 0.841 / 0.745 |
| precision / recall | 0.810 / 0.874 |
| false positives per 1k tokens, counted on sentences with no gold entities | 11.7 |
| `pipe_f1_micro` (digit types through the rules layer) | 0.939 |

Per label F1: CONTRACT_ID 0.997, FINANCIAL_FIGURE 0.941, NUM_ID 0.936, ADDRESS 0.911, DATE 0.700, PERSON 0.672,
ORG 0.520, PROJECT 0.286. Per script: ru-cyrl 0.835, kk-cyrl 0.824, mixed-cyrl 0.817, kk-latn 0.881, ru-latn 0.767.

Known weak spots (do not promise more than this to users): ORG and PROJECT are poor; NUM_ID produces the most false
positives (6.5 per 1k); transliterated Russian (ru-latn) and Kazakh Latin are accepted edge cases. The CRF is the
baseline. Transformer models are planned and are expected to beat it.

**Acceptance test for the integration.** Pull dataset `v1` (`qshield dataset pull`, see the runbook); the local `data/v1` folder in the dev checkout has no
`test_realistic` split, it is in the S3 copy. Take any 200 sentences from `test_realistic.jsonl` (fields `tokens`, `tags`). Run them through your service path. The tags must equal `predictor.predict(...)` from the training repo
**exactly**, token for token. Then run the full `test_realistic` split and check `f1_cyrl` is within 0.001 of 0.826. A
mismatch almost always means different feature code, different gazetteers, or a different tokenizer.

## 6. Versioning rules

- The model is bound to the feature code. `FEATURES_VERSION` (in `families/crfsuite.py`) is part of the training fingerprint; any change to feature extraction, the
  gazetteers, the tokenizer or the script detector makes the model stale. Retrain, do not patch.
- Keep `qshield_model.json` next to `crf.crfsuite` and log the training job name (`qs-crf-round1-20261206-091453`) in
  the service so a prediction can be traced to a model.
- The 17-tag list is fixed by `qshield.labels.BIO_TAGS`. Reject a model whose list differs (`load_predictor` does).
- The rules layer is versioned with the code and has its own regression cases in `resources/regression/cases.yaml`.

## 7. Can the CRF be exported to ONNX?

**Short answer: partly, and it is not worth doing unless the runtime cannot load crfsuite.**

What ONNX could hold (fp32, no quantization):
- The CRF weights are plain numbers: 453,842 attribute-by-label weights over 263,636 attributes, plus a 17 x 17
  transition table (`pycrfsuite.Tagger.info()` returns them).
- Emission scores are a sparse sum: for each token, add the weight rows of its active attributes. In ONNX that is
  `Gather` on an `[n_attributes, 17]` matrix plus `ReduceSum`.
- Viterbi decoding is a 17-state recurrence. It can be written as an ONNX `Loop` (or `Scan`) with `ArgMax`, plus a
  backtrace.
- This is exact: no approximation, no quantization. The result can be checked tag for tag against crfsuite.

What ONNX cannot hold:
- **Feature extraction.** Features are string-keyed dicts built from regexes, character shapes, affixes, script
  detection and gazetteer lookups (`features.py`). It stays in host code and must be ported to every host language.
  The ONNX graph would receive integer attribute ids, so the host also needs the attribute-to-id vocabulary
  (263,636 strings).

Consequences:
- ONNX does not remove the Python (or other host) feature code, which is where most of the logic lives.
- crfsuite is already fast (2.7 ms for 128 tokens) and small (24 MB). An ONNX graph with a `Loop` would be slower on
  CPU than the C crfsuite decoder.
- Worth it only if the production host is not Python and cannot bind crfsuite, and then only together with a port of
  the feature extractor.

Alternatives for a non-Python host: (a) use the crfsuite C library or a binding (Java, Go, Rust, and Node all have
one), (b) dump the weights to a binary file and port the 30 lines of Viterbi, (c) run the Python tagger as a sidecar
service. All of these also need the feature extractor port.

If you still want the ONNX export: it is about a day of work for a prototype. Build the graph from `Tagger.info()`,
export fp32 with opset 17, and gate it on 100% tag parity with `pycrfsuite` over the whole `dev` split. Ask before
starting; it is not done.

## 8. Open items for the integration

1. Decide where `resources/` lives in the service image, and pin its checksum together with the model.
2. Decide how the service handles long texts: the CRF tags one sentence at a time and cost grows with length; split
   documents into sentences or windows of about 128 tokens. The training data is sentence-level, so entities that span a split are lost.
3. Decide the false-positive budget. 11.7 per 1k tokens on negative sentences is high for NUM_ID (6.5) and DATE (2.0).
   The rules layer validates digit types, so most NUM_ID noise can be filtered by confidence or context if needed.
4. Replace this model when a transformer round finishes; keep the interface (`detect(text) -> entities`) stable so
   the swap is invisible to callers.
