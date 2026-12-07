# Session handoff — 2026-12-05

Read this first in a new session. It records the state the previous session left; trust `git log` and AWS over it if
they disagree.

## Environment

- Main checkout `C:/Users/izdib/Projects/qshield-train`, branch `feat/aws-mlops`, which is fully merged into `main`.
- Git Bash env:
  ```
  export AWS_PROFILE=qshield AWS_REGION=eu-central-1 AWS_DEFAULT_REGION=eu-central-1
  export UV_PROJECT_ENVIRONMENT=C:/Users/izdib/AppData/Local/uv-envs/qshield-train-312
  ```
  - Prefix commands that take `/aws/...` arguments with `MSYS_NO_PATHCONV=1`.
  - Set `PYTHONIOENCODING=utf-8` when printing CloudWatch logs, which contain Cyrillic.
- AWS account `355653385095`, region eu-central-1, stack `QShieldStack`:
  - bucket `qshieldstack-bucket83908e77-e1shfl60wttw`;
  - ECR repositories `qshield-cpu` and `qshield-gpu`;
  - role `QShieldSageMakerRole`;
  - secret `qshield/hf-token`;
  - MLflow `qshield-mlflow`, **stopped**. It costs $0.886/h when running. It is not needed for dataset builds; start it
    for training with `qshield mlflow start`.
- Merge to main without checking it out: `git fetch -q . <branch>:main && git push -q origin main <branch>`.
- User process rules:
  - Implementers use haiku and reviewers use sonnet.
  - Push and merge to main after each task.
  - Run every heavy job on SageMaker; never download locally and then upload.
  - Ask before destructive actions.
  - Never stage `test_kz_gliner.ipynb` (deleted in the working tree on purpose), `data/` or
    `configs/aws.local.yaml`.
  - Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - **The user asked: do not start subagents unless they say so.**

## Plan 2 (AWS MLOps) — Task 10, live deploy

- **Completed** (SageMaker status `Completed`; output not verified yet): Processing job
  `qs-build-dataset-20261205-165915`, the full `v1` dataset build. It writes
  to `s3://<bucket>/datasets/qshield-ner/v1/`. Check it with `qshield jobs status qs-build-dataset-20261205-165915`.
  The user said: **do not continue after it finishes.** The new session decides what comes next.
- **LLM:** `zai.glm-4.7-flash`, on-demand in eu-central-1, `llm.concurrency: 8`, connection pool at its default of
  10. Commit 11c5419.
  - Ergo (`global.amazon.ergo-1.0`) was dropped: two runs aborted on `ThrottlingException` at 32 parallel calls.
  - GLM price is not checked yet. One local test call worked; the reply wraps its JSON in code fences, which the
    parser handles.
- **Earlier failed or stopped runs:**
  - `qs-build-dataset-20261205-162906`: 348/500 calls throttled, aborted.
  - `qs-build-dataset-20261205-164850`: stopped by us.

  The LLM cache key includes the model id, so cached Ergo replies are not reused under GLM.
- **When v1 completes:**
  1. Run `qshield dataset verify v1 --deep`.
  2. Read `stats.json`: `llm_truncated`, the drop counts, tokens and cost.
  3. Run `qshield dataset pull v1` only if the user wants it locally.
  4. Then run `configs/jobs/build-unlabeled.yaml` (`v1-unlabeled`) on SageMaker.
- **If v1 fails:** the abort message and the log now carry error codes and samples (695088a). Read
  `/aws/sagemaker/ProcessingJobs`, stream `<job>/algo-1-*`.
- **Open items:**
  - Fix the stale comments in `llm_gen.py` (BedrockClient docstring: "reasoning model rejects temperature";
    botocore retry comment overstates "leave throttling to the app loop") and in the `smoke-llm.yaml` header
    (Ergo pricing).
  - No budget alarm email is set; it needs a redeploy with `-c budget_email=`.
  - SDD ledger: `.superpowers/sdd/2026-12-05-qshield-aws-mlops/progress.md`.

## Plan 3 (training, evaluation, benchmark core)

- **Plan:** `docs/superpowers/plans/2026-12-05-qshield-training-core.md`. In this checkout it is an uncommitted
  copy; the committed one is on branch `feat/training-core`.
- **Worktree:** `C:/Users/izdib/Projects/qshield-train-core`, branch `feat/training-core`.
  - It was cut from main at 0a41885. Main has moved since (695088a, 11c5419), so merge `main` into the branch
    before merging back.
  - uv env: `UV_PROJECT_ENVIRONMENT=C:/Users/izdib/AppData/Local/uv-envs/qshield-core-312`.
  - Run tests with `uv run --extra ml --extra torch-cpu ...`. Plain `uv run` drops the extras.
- **Ledger:** `C:/Users/izdib/Projects/qshield-train-core/.superpowers/sdd/2026-12-05-qshield-training-core/progress.md`,
  with the pre-flight table and rulings R1–R6.
- **Task 1** (ml extras + GPU image):
  - Commit e7b4f8b. The CPU image (2.55 GB) and its tests pass.
  - A fix round was in progress when the session ended: route `qshield image push gpu` and the preflight image check
    to the `qshield-gpu` repository (before, a GPU push went to the CPU repository), and build and smoke-check the
    GPU image.
  - The worktree has **uncommitted** changes from that round in `src/qshield/aws/image.py`,
    `src/qshield/aws/jobs.py` and their tests. Check them, finish, commit, then run the sonnet task review. Task 1 is
    not reviewed or merged yet.
- **Tasks 2–13:** not started.
- **GPU quota** (training; on-demand and spot): one instance each of `ml.g6.xlarge`, `ml.g5.xlarge` and
  `ml.g6e.xlarge`. Others: `ml.c7i.4xlarge` training 4, `ml.c7i.2xlarge` processing 2.
- **Plan 4** (not written): RNN family, spaCy, Flair, GLiNER, biaffine span, distillation, fastText, rounds 2–3,
  MLflow registry.
