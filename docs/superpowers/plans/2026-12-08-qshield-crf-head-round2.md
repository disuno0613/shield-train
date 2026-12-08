# QShield Round 2 CRF-Head Implementation Plan (plan 4)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train XLM-R and MiniLM with a CRF head and decide, against their round-1 softmax results, whether the CRF head is worth keeping.

**Architecture:** The CRF head already exists (`TokenTagger(head="crf")`, `PartialCRF`, ONNX export with `crf.npz`, Viterbi in `OnnxPredictor`). This plan adds four experiment configs, a head comparison in the report, round support in the benchmark watcher, and the run itself.

**Tech Stack:** Python 3.12, PyTorch, HF `transformers`, `onnxruntime`, SageMaker Training and Processing.

**Spec:** `docs/superpowers/specs/2026-12-05-multilingual-pii-ner-design.md`, sections 6, 7.1, 9 and 11a.

## Scope and rulings

- **P4-R1, two models (chosen by the user):** `FacebookAI/xlm-roberta-base` (round-1 fp32 `f1_cyrl` 0.952) and `microsoft/Multilingual-MiniLM-L12-H384` (0.944), the best balance of accuracy and latency. The other four are not retrained.
- **P4-R2, full retrain:** each run starts from the public pretrained encoder, like round 1, not from round-1 weights. Same data (`v1`), seed (13) and epochs, so the head is the main change. `hf.train` has no warm start, and none is added.
- **P4-R3, small search (spec 11a):** `head_lr` 1e-3 (the round-1 value) and 1e-2, because CRF transitions start at zero and may learn too slowly at 1e-3. That is 4 training runs.
- **P4-R4, decision rule:** keep the CRF head for a model if its best CRF run, fp32, beats that model's softmax fp32 `f1_cyrl` by at least 0.005 and its p95 (128 tokens, 4 threads) is no more than 15% higher. With one seed, a smaller gain is treated as noise.
- **Not here:** RNN/CNN-CRF models, spaCy, Flair, GLiNER, biaffine, distillation, round 3, the MLflow registry. These stay for a later plan.

## Global Constraints

- Round-2 configs use `round: 2`, `dataset_version: v1`, `seed: 13`, `head: crf`, `spot: false`.
- CRF loss marginalises over the allowed tag sets (spec 7.1). Do not change `torch_crf.py` behaviour.
- Tests use no network and no real AWS; HF tests use the tiny model built in `tmp_path`.
- Run every heavy job on SageMaker. Never download model archives to this machine to re-upload them.
- Do not start the `qshield-mlflow` server.
- Ask before destructive actions and before launching in a region other than `eu-central-1`.
- Never stage `test_kz_gliner.ipynb`, `data/` or `configs/aws.local.yaml`. Use explicit `git add` paths.
- Commit trailer: `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- Test command: `uv run --no-sync pytest` with `UV_PROJECT_ENVIRONMENT` set to the local `qshield-core-312` environment.

## Review Focus

1. A job restarted mid-training must restore the CRF parameters, not only the encoder (Task 1).
2. A sentence longer than the window must still get one tag per token from the CRF decode, in torch and ONNX (Task 1).
3. A CRF run with no softmax baseline in the inputs must be listed with `-`, not crash the report (Task 2).
4. Round-2 reporting must not overwrite `data/report-round1/` (Task 3).
5. Two CRF runs of one model must appear as two comparison rows, not replace each other (Task 2).

---

### Task 1: Round-2 configs and CRF guards

**Files:**
- Create: `configs/experiments/round2/minilm-crf.yaml`, `minilm-crf-lr1e2.yaml`, `xlmr-crf.yaml`, `xlmr-crf-lr1e2.yaml`
- Test: `tests/train/test_round2_configs.py`, `tests/train/test_hf.py`, `tests/export/test_onnx.py`

**Interfaces:**
- Produces: experiment names `minilm-round2`, `minilm-round2-lr1e2`, `xlmr-round2`, `xlmr-round2-lr1e2`.

- [ ] **Step 1: Write the failing config test**

```python
from pathlib import Path

from qshield.train.config import load_experiment

ROOT = Path(__file__).resolve().parents[2] / "configs" / "experiments"


def test_round2_is_round1_with_a_crf_head():
    found = {}
    for path in sorted((ROOT / "round2").glob("*.yaml")):
        cfg = load_experiment(path)
        base = load_experiment(ROOT / "round1" / f"{path.name.split('-')[0]}.yaml")
        assert (cfg.head, cfg.round, cfg.seed) == ("crf", 2, 13)
        assert (cfg.model, cfg.dataset_version, cfg.job) == (base.model, base.dataset_version, base.job)
        extra = dict(cfg.train)
        head_lr = extra.pop("head_lr", 1e-3)
        assert extra == base.train
        found[cfg.name] = float(head_lr)
    assert found == {
        "minilm-round2": 1e-3, "minilm-round2-lr1e2": 1e-2,
        "xlmr-round2": 1e-3, "xlmr-round2-lr1e2": 1e-2,
    }
```

- [ ] **Step 2: Run `uv run --no-sync pytest tests/train/test_round2_configs.py -v`.** Expected: FAIL, `found` is empty.
- [ ] **Step 3: Write the four YAML files.** Copy the matching round-1 file; change `name`, `head: crf`, `round: 2`; add `head_lr: 0.01` under `train` in the two `lr1e2` files. Write it as `0.01`, not `1e-2`, which YAML reads as a string.
- [ ] **Step 4: Run the test again.** Expected: PASS.
- [ ] **Step 5: Add two guard tests.** They cover existing behaviour, so they should pass at once; a failure is a real bug to fix before Task 4.
  - `tests/train/test_hf.py::test_crf_resume_restores_transitions`: follow the existing resume test, with `head="crf"`. Assert that after a resume with all epochs done, `crf.transitions`, `crf.start` and `crf.end` in the published `model.safetensors` equal those saved by the first run.
  - `tests/export/test_onnx.py::test_crf_long_input_gets_one_tag_per_token`: build with `_train(tmp_path, tiny_dataset, backbone, "crf", max_length=32)`; for 200 tokens, assert `len(predictor.predict([tokens])[0]) == 200` for the `torch`, `fp32` and `int8` predictors from `registry.load_predictor`.
- [ ] **Step 6: Run `uv run --no-sync pytest tests/train tests/export -q`.** Expected: all pass. `test_n_jobs_change_reuses_checkpoints` is known to be flaky; rerun it alone if it fails.
- [ ] **Step 7: Commit** `configs/experiments/round2/` and the three test files: `feat: add round-2 CRF-head experiments for minilm and xlmr`.

### Task 2: Softmax-versus-CRF comparison in the report

**Files:**
- Modify: `src/qshield/report.py`, `src/qshield/cli.py` (`report_cmd`)
- Test: `tests/test_report.py`

**Interfaces:**
- Produces:
  - `Row.model_name: str = ""` (last field), filled from `run.tags["model_name"]`.
  - `collect(train_runs, bench_runs, *, round_tag: str | None = None, baseline_round: str | None = None) -> list[Row]`: also keeps runs of `baseline_round`.
  - `qshield report --round 2 --baseline-round 1`.
  - A report section titled `## CRF head vs softmax`.

- [ ] **Step 1: Write failing tests**, using the file's existing run builders:
  - `test_baseline_round_is_kept`: rounds 1, 2 and 3 in; `collect(..., round_tag="2", baseline_round="1")` returns only rounds 1 and 2.
  - `test_head_comparison_pairs_by_model_name_and_variant`: one softmax round-1 run (fp32 `f1_cyrl` 0.950, p95 100) and two CRF round-2 runs of the same `model_name` (0.956 / p95 104 and 0.948 / p95 103). The section has two rows containing `+0.006` and `-0.002`, with p95 change `+4%` and `+3%`.
  - `test_head_comparison_without_baseline_shows_dash`: a CRF run alone gives one row with `-` in both delta columns.
- [ ] **Step 2: Run `uv run --no-sync pytest tests/test_report.py -v`.** Expected: the three new tests FAIL.
- [ ] **Step 3: Implement.** The section has one row per CRF `(job, variant)`: model, variant, softmax `f1_cyrl`, CRF `f1_cyrl`, delta, softmax p95, CRF p95, p95 change in percent. Below it, add a table of per-label F1 deltas for the same pairs, since a CRF should mostly help ADDRESS and CONTRACT_ID. The softmax baseline is the row with the same `model_name` and `variant` and `head == "softmax"`.
- [ ] **Step 4: Run the file again.** Expected: all pass.
- [ ] **Step 5: Commit** `src/qshield/report.py src/qshield/cli.py tests/test_report.py`: `feat: compare CRF and softmax heads in the round report`.

### Task 3: Watcher for round 2

**Files:**
- Modify: `scripts/watch_bench.py`
- Test: `tests/test_watch_bench.py`

**Interfaces:**
- Consumes: `report.collect(..., baseline_round=...)` from Task 2.
- Produces: `python scripts/watch_bench.py <sweep.json> [cpu-image-tag] [round]`, round default `1`; `out_dir(round_no: int) -> Path` returning `data/report-round<N>`. An empty tag string means "use the training job's tag".

- [ ] **Step 1: Write failing tests:** `out_dir(1) == Path("data/report-round1")`, `out_dir(2) == Path("data/report-round2")`.
- [ ] **Step 2: Run `uv run --no-sync pytest tests/test_watch_bench.py -v`.** Expected: FAIL, no `out_dir`.
- [ ] **Step 3: Implement.** Replace the `OUT` constant with `out_dir`; pass `round_tag=str(round_no)` and `baseline_round="1"` (for rounds above 1) to `collect`, and `round_tag` to `write_report`.
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit** both files: `feat: let the benchmark watcher report round 2`.

### Task 4: Run, compare, decide

**Files:**
- Create: `docs/round2-crf-results.md`

**Interfaces:**
- Consumes: Tasks 1–3.

This task spends money on four GPU jobs and four benchmarks. Confirm with the user before Step 2.

- [ ] **Step 1: Build both images** from the committed code: `uv run --no-sync qshield image build gpu` and `... build cpu` (add `--allow-dirty` while the notebook deletion is uncommitted). Expected: two pushed images with the same tag. Do not commit between this step and the start of Step 2: the image tag is the HEAD sha, so a new commit would make the sweep and the benchmarks use a different tag than the one built.
- [ ] **Step 2: Launch:** `uv run --no-sync qshield sweep configs/experiments/round2 --wait` (with `--allow-dirty` if Step 1 used it, so the tags match). `--wait` blocks until the jobs end, so run it in the background and read its output file. Expected: four jobs, recorded in `data/sweeps/<UTC>.json`.
- [ ] **Step 3: Watch capacity.** In round 1, jobs stayed `Pending` in `eu-central-1` and ran in `ap-northeast-2`. If any job is still `Pending` after 60 minutes, ask the user before resubmitting it there. Before editing the sweep JSON for another region, stop the `sweep --wait` process, because it rewrites that file on every poll. Then stop the old `Pending` job and launch any configs that were not yet submitted by hand. The bucket `qshield-apne2-355653385095`, its image repository and role policy already exist; build the image there under the same tag, and add `region` and `bucket` to that sweep row.
- [ ] **Step 4: Start the watcher:** `uv run --no-sync python scripts/watch_bench.py data/sweeps/<UTC>.json "-" 2` (`-` means no tag; PowerShell drops an empty `""`). It blocks until every job is handled, so run it in the background. The laptop must stay awake and online. Expected: `data/report-round2/report.md` with the `CRF head vs softmax` section.
- [ ] **Step 5: Check the training logs** of each job for `dev/f1_micro` per epoch. If a run is still improving at epoch 5, say so in the results; do not rerun without asking.
- [ ] **Step 6: Write `docs/round2-crf-results.md`:** the comparison table, per-label deltas, training time per job against round 1, and the P4-R4 verdict for each model. Two caveats go in the write-up. Choosing the better of two CRF runs on test `f1_cyrl` biases the result toward CRF, so report `dev/f1_micro` alongside it and judge on both. A p95 near the 15% limit is noisy on one run, so say so rather than treating it as a clear pass or fail.
- [ ] **Step 7: Group the models** under `s3://qshieldstack-bucket83908e77-e1shfl60wttw/models/round2/<model>-crf/<variant>/` with a SageMaker Processing job, as done for round 1. `crf.npz` belongs in both `fp32` and `int8`. Group only the best CRF run of each model.
- [ ] **Step 8: Commit** `docs/round2-crf-results.md`: `docs: record round-2 CRF head results`.
