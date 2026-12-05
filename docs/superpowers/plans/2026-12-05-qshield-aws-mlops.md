# QShield AWS MLOps Implementation Plan (plan 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the QShield dataset build on AWS and store every dataset version, immutably, in S3. Plan 3's training
and benchmark jobs launch through the same machinery.

**Architecture:**
- **CDK stack.** A Python CDK stack in `infra/` owns:
  - one S3 bucket;
  - the ECR repositories;
  - the SageMaker execution role;
  - the Hugging Face (HF) token secret;
  - a SageMaker managed MLflow tracking server;
  - a budget alarm.
- **AWS package.** A small `qshield.aws` package (plain boto3, no SageMaker Python SDK) does five things:
  - reads the stack outputs;
  - moves datasets to and from S3;
  - builds and pushes the container image;
  - runs preflight checks (quota, region availability, image present, dataset version free);
  - submits Processing and Training jobs from one YAML job spec.
- **Same command everywhere.** Each job runs the same `qshield …` CLI command that works locally.

**Tech Stack:**
- Python 3.12, boto3, typer;
- AWS CDK v2 (Python), run through `npx aws-cdk@2`;
- Docker (linux/amd64);
- SageMaker Processing and Training;
- SageMaker managed MLflow (`mlflow` plus the `sagemaker-mlflow` plugin);
- Bedrock Converse;
- moto and botocore `Stubber` for tests.

**Spec:** `docs/superpowers/specs/2026-12-05-multilingual-pii-ner-design.md` (section 10, plus 7.5, 7.7 and 9). This
plan builds on plan 1 (`docs/superpowers/plans/2026-12-05-qshield-data-foundation.md`), which is merged to `main`. Work
on a new branch, `feat/aws-mlops`, cut from `main`.

## Global Constraints

- **Region:** `eu-central-1` is primary. `eu-west-1` is the fallback, selected only through config. The region is
  never hardcoded outside `configs/aws.yaml` and the CDK context.
- **S3 bucket:**
  - one bucket with versioning on, SSE-S3, all public access blocked, and TLS-only access;
  - prefixes `raw/`, `datasets/`, `runs/`, `models/`, `benchmarks/`, plus `cache/` (ruling P2-R1 below);
  - tag `project=qshield` on every resource.
- **Dataset versions** live at `s3://<bucket>/datasets/qshield-ner/<version>/` together with their dataset card
  (`README.md`, `stats.json`). A version is **immutable**: publishing to an existing version fails, and nothing
  overwrites or deletes it.
- **ECR:** two repositories, `qshield-cpu` and `qshield-gpu`. Image tag = the 12-character git SHA (`<sha>-dirty` only
  with `--allow-dirty`). Python 3.12 in the image.
- **Secrets:**
  - The HF token comes only from the env var `HF_TOKEN` (local `.env`) or the Secrets Manager secret
    `qshield/hf-token`.
  - It never goes into the repo, images, job requests, logs, `stats.json` or MLflow.
  - CDK creates the secret empty. The user puts the value in themselves.
- **No hardcoded identifiers:** no account IDs or emails in committed files. The Bedrock model ID lives only in
  `configs/dataset/default.yaml` (`eu.anthropic.claude-sonnet-4-6`, chosen by the user; Claude 5+ is not enabled for
  this account) and never in `src/`. The budget email
  comes from CDK context. `configs/aws.local.yaml`, which holds the stack outputs, is git-ignored.
- **Tests never call real AWS.** Use moto, botocore `Stubber` or fakes. The CDK tests only synthesise. Docker is
  invoked only in tests marked `@pytest.mark.docker`, which are skipped by default.
- **Cost guards:**
  - the budget alarm;
  - the MLflow server can be stopped (`qshield mlflow stop`);
  - Bedrock responses are cached so rebuilds never pay twice;
  - every job has an explicit `max_runtime_s`.

## Review Focus

1. **Re-publishing an existing dataset version:** `dataset push` and the build job's preflight both refuse it, and the
   S3 objects stay untouched. Tested in Tasks 2 and 7.
2. **Zero quota, or an instance type not offered in the region:** `launch` stops before submitting. The error names
   the quota, its current value and the region. Tested in Task 7.
3. **The HF token leaking:**
   - it is absent from the job request, the image build arguments, logs and `stats.json`;
   - error messages never include it.
   Tested in Tasks 1, 5 and 7.
4. **Windows paths:** files uploaded from `data\v1\…` get POSIX keys (`datasets/qshield-ner/v1/train.jsonl`), never
   backslashes. Tested in Task 2.
5. **A failed or re-run build must not pay Bedrock twice:** cached prompts are served without calling the client, and
   the cache uploads continuously from the job. Tested in Tasks 4 and 9.

## Rulings made while writing this plan

- **P2-R1:** add a `cache/` prefix, holding `cache/llm/`, for content-addressed Bedrock responses. LLM data is about
  28k calls, roughly $150–200 per full build, so re-runs must reuse responses.
- **P2-R2:** the dataset build runs on `ml.m5.xlarge` (4 vCPU, 16 GiB), not the spec's `ml.m7i.4xlarge`. The local
  `--no-llm` build took 161 s and wrote 343 MiB, and the LLM step is I/O-bound. `m5` is offered for Processing in every
  EU region. The value lives in the job YAML, so changing it is a one-line edit.
- **P2-R3:** use plain boto3 instead of the SageMaker Python SDK. It is lighter, gives exact request control, and can
  be tested with `Stubber`.
- **P2-R4:** the MLflow tracking server (size `Small`) is billed while it runs. CDK creates it, and
  `qshield mlflow stop` / `start` control it. The runbook says to stop it between experiment rounds.
- **P2-R6:** the AWS CLI profile is `qshield`. `configs/aws.yaml` carries `profile: qshield`; every boto3 client is
  created from `boto3.Session(profile_name=…, region_name=…)`. Inside SageMaker jobs the profile is ignored
  (`AwsSettings.from_env()` sets `profile=None`, so the execution role is used). `AWS_PROFILE` overrides the file.
- **P2-R7:** quotas checked 2026-12-05 in eu-central-1: `ml.m5.xlarge` processing 8, `ml.c7i.2xlarge` processing 2,
  `ml.g5.xlarge` / `ml.g6.xlarge` spot training 1 each. Plan 2 needs no quota increase; eu-west-1 is not used.
- **P2-R5:** this plan creates the `qshield-gpu` ECR repository but builds no GPU image. Plan 3 adds the GPU
  Dockerfile together with the torch dependencies.

## File Structure

```
infra/app.py                      CDK app entry (context: region, budget_usd, budget_email, mlflow_enabled)
infra/qshield_stack.py            QShieldStack (bucket, ECR, role, secret, MLflow, budget)
infra/cdk.json                    {"app": "python app.py"}
src/qshield/aws/__init__.py
src/qshield/aws/settings.py       AwsSettings: load/save, from CFN outputs, from env (inside jobs)
src/qshield/aws/secrets.py        get_hf_token()
src/qshield/aws/storage.py        S3 dataset/raw push/pull/list, immutability, manifest verification
src/qshield/aws/image.py          docker build/push to ECR
src/qshield/aws/jobs.py           JobSpec, placeholder resolution, request builders, preflight, launch, status
src/qshield/tracking.py           MLflow helpers (tracking URI from settings, standard tags)
src/qshield/data/llm_cache.py     CachingClient (content-addressed LLMClient wrapper)
src/qshield/cli.py                + fetch, dataset, raw, image, aws, launch, jobs, mlflow sub-commands
docker/Dockerfile.cpu, .dockerignore
configs/aws.yaml                  committed defaults (region, names); aws.local.yaml = git-ignored outputs
configs/jobs/build-dataset.yaml, build-dataset-smoke.yaml, build-unlabeled.yaml
docs/runbook-aws.md
tests/aws/…, tests/infra/test_stack.py, tests/data/test_llm_cache.py
```

---

### Task 1: AWS settings, HF-token resolution, `qshield fetch`

**Files:**
- Create: `src/qshield/aws/__init__.py`, `src/qshield/aws/settings.py`, `src/qshield/aws/secrets.py`, `configs/aws.yaml`
- Modify: `src/qshield/cli.py`, `.gitignore` (add `configs/aws.local.yaml`), `pyproject.toml` (dev group: `moto[s3,secretsmanager,sagemaker,ecr,cloudformation,sts]`)
- Test: `tests/aws/test_settings.py`, `tests/aws/test_secrets.py`

**Interfaces:**
- Consumes: plan 1 `qshield.data.fetch.fetch(source, raw_root, token)` and `fetch.SOURCES`.
- Produces:
  - `AwsSettings` (frozen dataclass), with fields:
    - `region`, `stack_name="QShieldStack"`, `bucket`, `role_arn`;
    - `ecr_cpu`, `ecr_gpu` (repository URIs);
    - `mlflow_arn: str | None`, `hf_secret_id="qshield/hf-token"`;
    - `dataset_prefix="datasets/qshield-ner"`, `raw_prefix="raw"`, `cache_prefix="cache/llm"`.
  - `AwsSettings.load(path: Path | None = None) -> AwsSettings` merges `configs/aws.yaml` with `configs/aws.local.yaml`.
    The local file wins. Missing required outputs raise `SettingsError` with the message
    `run: qshield aws sync-outputs`.
  - `AwsSettings.from_env() -> AwsSettings` is used inside jobs. It reads `QSHIELD_BUCKET`, `QSHIELD_MLFLOW_ARN`,
    `QSHIELD_HF_SECRET_ID` and `AWS_REGION`.
  - `sync_outputs(stack_name: str, region: str, path: Path, cfn=None) -> AwsSettings` reads the CloudFormation stack
    outputs `BucketName`, `RoleArn`, `EcrCpuUri`, `EcrGpuUri` and `MlflowArn` (optional) and writes
    `configs/aws.local.yaml`.
  - `get_hf_token(settings: AwsSettings | None, *, env=os.environ, sm=None) -> str`:
    - returns `HF_TOKEN` from the environment when set (the repo `.env` is loaded by the CLI, not here);
    - otherwise reads the Secrets Manager `SecretString`;
    - raises `SecretError` when the token is missing or the secret is empty. The message names the secret id and
      never the value.
  - CLI:
    - `qshield aws sync-outputs [--stack QShieldStack]`
    - `qshield fetch SOURCE... [--raw-root data/raw]` (uses `get_hf_token` only for `kaznerd`)

- [ ] **Step 1: Write failing tests**

```python
def test_load_merges_local_over_defaults(tmp_path): ...          # aws.local.yaml bucket overrides; region from aws.yaml
def test_load_missing_outputs_raises(tmp_path):
    with pytest.raises(SettingsError, match="qshield aws sync-outputs"): AwsSettings.load(tmp_path / "aws.yaml")
@mock_aws
def test_sync_outputs_writes_local_file(tmp_path): ...           # moto CFN stack with the 5 outputs → yaml round-trips
def test_token_env_first(): assert get_hf_token(None, env={"HF_TOKEN": "hf_x"}) == "hf_x"
@mock_aws
def test_token_from_secret(): ...                                # put_secret_value "hf_y" → "hf_y"
@mock_aws
def test_empty_secret_error_never_contains_value(): ...          # secret with "" → SecretError; str(err) names id only
def test_settings_from_env(): ...
```

- [ ] **Step 2: Run** `uv run pytest tests/aws -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** `configs/aws.yaml` holds only `region: eu-central-1`, `stack_name: QShieldStack`,
  `hf_secret_id: qshield/hf-token` and the prefixes. The CLI loads `.env` with a minimal parser of its own; no new
  dependency, and nothing is printed.
- [ ] **Step 4: Run** the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: aws settings, hf token resolution, fetch command`.

---

### Task 2: S3 dataset and raw-data store

**Files:**
- Create: `src/qshield/aws/storage.py`
- Modify: `src/qshield/cli.py`
- Test: `tests/aws/test_storage.py`

**Interfaces:**
- Consumes: `AwsSettings`. Plan 1 `stats.json` lists every output file with its sha256 under `files`.
- Produces:
  - `dataset_uri(s: AwsSettings, version: str) -> str` returns `s3://<bucket>/datasets/qshield-ner/<version>/`.
  - `version_exists(s, version, s3=None) -> bool`: True if any object exists under that prefix.
  - `push_dataset(local_dir: Path, s, version: str, s3=None) -> str`:
    - raises `VersionExistsError` if the version exists;
    - verifies every local file against `stats.json` sha256 first and raises `ManifestError` on a mismatch;
    - uploads `stats.json` **last**, so its presence marks the version complete;
    - keys are POSIX.
  - `pull_dataset(s, version, dest: Path, s3=None) -> Path` downloads the version and verifies sha256 against
    `stats.json`.
  - `list_datasets(s, s3=None) -> list[str]` returns only versions that contain `stats.json`.
  - `push_raw(local: Path, s, s3=None)` and `pull_raw(s, dest, s3=None)` sync `data/raw/**` ↔ `raw/` by size and
    sha256 in object metadata `sha256`, skipping unchanged files.
  - CLI:
    - `qshield dataset push VERSION [--from data/VERSION]`
    - `qshield dataset pull VERSION [--to data/VERSION]`
    - `qshield dataset list`
    - `qshield raw push`
    - `qshield raw pull`

- [ ] **Step 1: Write failing tests** (moto S3; bucket created in the test)

```python
def test_push_then_list_and_pull_roundtrip(tmp_path): ...       # tiny fake dataset with valid stats.json
def test_push_refuses_existing_version(tmp_path):
    push_dataset(d, s, "v1"); before = keys()
    with pytest.raises(VersionExistsError): push_dataset(d, s, "v1")
    assert keys() == before
def test_push_rejects_tampered_file(tmp_path): ...               # edit train.jsonl after stats → ManifestError, no upload
def test_keys_are_posix_on_windows_paths(tmp_path): ...          # nested dir → keys contain "/" and no "\\"
def test_incomplete_version_not_listed(): ...                    # objects without stats.json → not in list_datasets
def test_raw_push_skips_unchanged(tmp_path): ...                 # second push → 0 uploads (count put_object calls)
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Use `s3.upload_file` with `ExtraArgs={"Metadata": {"sha256": …}}` and build keys with
  `PurePosixPath`.
- [ ] **Step 4: Run** the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: immutable s3 dataset store and raw sync`.

---

### Task 3: CDK infrastructure stack

**Files:**
- Create: `infra/app.py`, `infra/qshield_stack.py`, `infra/cdk.json`
- Modify: `pyproject.toml` (new dependency group `infra = ["aws-cdk-lib>=2.170", "constructs>=10"]`)
- Test: `tests/infra/test_stack.py`, using `aws_cdk.assertions.Template`. Skip the module if `aws_cdk` is not importable.

**Interfaces:**
- Produces: CloudFormation outputs `BucketName`, `RoleArn`, `EcrCpuUri`, `EcrGpuUri` and `MlflowArn`. Task 1's
  `sync_outputs` reads exactly these names.
- `QShieldStack(scope, id, *, budget_usd: int, budget_email: str | None, mlflow_enabled: bool, **kw)`.
  Context keys: `region` (default `eu-central-1`), `budget_usd` (default `300`), `budget_email` (no default; the budget
  is skipped when it is absent), `mlflow_enabled` (default `true`).

Resources:
- **Bucket:**
  - versioned, `S3_MANAGED` encryption, `BLOCK_ALL`, `enforce_ssl=True`, `RemovalPolicy.RETAIN`;
  - lifecycle: noncurrent versions expire after 90 days; `cache/` objects expire after 180 days.
- **ECR repositories** `qshield-cpu` and `qshield-gpu`: scan on push, keep the last 30 images, `RETAIN`.
- **Secret** `qshield/hf-token`: created with no generated value. Use the L1 `CfnSecret` without `SecretString`, so
  no value is ever written by CDK.
- **Role** `QShieldSageMakerRole`, trusted by `sagemaker.amazonaws.com`:
  - read/write on the bucket;
  - ECR pull on both repositories;
  - CloudWatch Logs for `/aws/sagemaker/*`;
  - `secretsmanager:GetSecretValue` on the secret only;
  - `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream` on
    `arn:aws:bedrock:eu-*:<account>:inference-profile/eu.anthropic.*` and
    `arn:aws:bedrock:eu-*::foundation-model/anthropic.*`;
  - `sagemaker-mlflow:*` on the tracking server ARN.
- **MLflow tracking server** (if enabled): `CfnMlflowTrackingServer`, `TrackingServerSize: Small`, artifact store
  `s3://<bucket>/mlflow/`. The MLflow version is the newest one AWS lists for managed MLflow at implementation time;
  pin the client `mlflow` to the same minor version in Task 8. It needs its own role with bucket access.
- **Budget** (if `budget_email` is set): `CfnBudget`, monthly COST, with 80% actual and 100% forecasted notifications
  to the email.
- Tag `project=qshield` on everything (`Tags.of(stack).add`).

- [ ] **Step 1: Write failing tests**

```python
def test_bucket_secure(): t.has_resource_properties("AWS::S3::Bucket", {"VersioningConfiguration": {"Status": "Enabled"},
    "PublicAccessBlockConfiguration": Match.object_like({"BlockPublicAcls": True, "RestrictPublicBuckets": True})})
def test_bucket_policy_denies_insecure_transport(): ...
def test_secret_has_no_value(): ...      # AWS::SecretsManager::Secret without SecretString / GenerateSecretString
def test_role_bedrock_scoped_to_eu_anthropic(): ...
def test_outputs_named(): assert {"BucketName","RoleArn","EcrCpuUri","EcrGpuUri","MlflowArn"} <= set(t.find_outputs("*"))
def test_no_budget_without_email(): t.resource_count_is("AWS::Budgets::Budget", 0)
def test_mlflow_disabled(): ...          # mlflow_enabled=False → 0 tracking servers, no MlflowArn output
def test_everything_tagged(): ...
```

- [ ] **Step 2: Run** `uv run --group infra pytest tests/infra -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the tests, then run `npx aws-cdk@2 synth` from `infra/`, using the dev venv's python. Expected:
  PASS, and synth succeeds without credentials (env-agnostic).
- [ ] **Step 5: Commit** `feat: cdk stack for bucket, ecr, role, secret, mlflow, budget`.

---

### Task 4: Bedrock response cache and concurrent LLM generation

**Files:**
- Create: `src/qshield/data/llm_cache.py`
- Modify: `src/qshield/data/llm_gen.py` (`generate` gains `max_workers: int = 1`), `src/qshield/data/build.py`
  (`LLMConfig` gains `concurrency: int = 8` and `cache_dir: str | None = None`; wrap the client)
- Test: `tests/data/test_llm_cache.py`, plus additions to `tests/data/test_llm_gen.py`

**Interfaces:**
- Consumes: plan 1 `LLMClient.complete(system, user) -> str`, `generate`, `BedrockClient(model_id, region)`.
- Produces:
  - `CachingClient(inner: LLMClient, cache_dir: Path, model_id: str, seed_dir: Path | None = None)`, which implements
    `LLMClient`:
    - the key is `sha256(json.dumps([model_id, system, user]))`;
    - the file is `<cache_dir>/<key[:2]>/<key>.json` holding `{"system", "user", "model_id", "response"}`;
    - writes are atomic: temp file, then `os.replace`;
    - on a miss in `cache_dir`, an entry found in `seed_dir` is copied in and served. This is how a Processing job
      reuses the S3 cache it downloaded as an input;
    - `hits`, `misses` and `keys_sha256` (the sha256 of the sorted keys used) are recorded in `stats.json` under
      `llm.cache`.
  - Reproducibility (final-review ruling R42): a build whose every prompt is a cache hit is byte-identical to the
    previous build with the same config and seed.
  - With `max_workers > 1`, `generate` runs `client.complete` in a `ThreadPoolExecutor` but yields examples **in spec
    order**, so the output is identical to `max_workers=1`.

- [ ] **Step 1: Write failing tests**

```python
def test_cache_hit_skips_inner(tmp_path):
    inner = CountingFake('{"text": "..."}'); c = CachingClient(inner, tmp_path, "m")
    c.complete("s", "u"); c.complete("s", "u"); assert inner.calls == 1 and c.hits == 1
def test_cache_key_includes_model_id(tmp_path): ...             # same prompt, different model_id → 2 inner calls
def test_partial_write_not_served(tmp_path): ...                # stray *.tmp file is ignored
def test_generate_parallel_equals_serial(): assert list(generate(f, specs, rng, max_workers=8)) == list(generate(f, specs, rng))
def test_seed_dir_served_and_copied(tmp_path): ...              # entry only in seed_dir → no inner call, now present in cache_dir
def test_cached_rebuild_is_byte_identical(tmp_path):
    # smoke config with llm enabled; build 1 with a fake client fills the cache; build 2 with a client that raises
    # on every call and the same cache → train.jsonl and test_realistic.jsonl bytes equal
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** `build_dataset` wraps the resolved client in `CachingClient` when `llm.cache_dir` is
  set; the default config sets `cache_dir: data/cache/llm`.
- [ ] **Step 4: Run** the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: content-addressed bedrock cache and parallel generation`.

---

### Task 5: CPU container image and `qshield image`

**Files:**
- Create: `docker/Dockerfile.cpu`, `.dockerignore`, `src/qshield/aws/image.py`
- Modify: `src/qshield/cli.py`, `pyproject.toml` (register the pytest marker `docker`, skipped unless `--run-docker`;
  add the option in `tests/conftest.py`)
- Test: `tests/aws/test_image.py`

**Interfaces:**
- Consumes: `AwsSettings.ecr_cpu`.
- Produces:
  - `git_sha() -> str` returns 12 characters.
  - `image_tag(allow_dirty: bool) -> str` raises `DirtyTreeError` on a dirty tree unless `allow_dirty`, in which case it
    returns `<sha>-dirty`. Only tracked files count: run `git status --porcelain --untracked-files=no`, minus paths
    listed in `.dockerignore`.
  - `build_image(kind: str, tag: str, run=subprocess.run) -> str` returns the local reference `qshield-cpu:<tag>`.
  - `push_image(kind, tag, s: AwsSettings, run=…, ecr=None) -> str` returns the remote URI. Docker login uses ECR
    `get_authorization_token`, with the password piped to `docker login --password-stdin`, so it never appears in
    argv or logs.
  - `image_exists(s, kind, tag, ecr=None) -> bool`
  - CLI: `qshield image build cpu [--allow-dirty]`, `qshield image push cpu [--allow-dirty]`

Dockerfile:
- `FROM python:3.12-slim`;
- `COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /bin/uv`;
- `WORKDIR /app`;
- copy `pyproject.toml uv.lock README.md`, then `uv sync --frozen --no-dev --no-install-project`;
- copy `src resources configs tests/fixtures/raw`, then `uv sync --frozen --no-dev`;
- `ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8`;
- no `ENTRYPOINT`, since SageMaker supplies `ContainerEntrypoint`.

`.dockerignore` excludes `data/`, `.env`, `.venv`, `*.ipynb`, `.superpowers/`, `.git/`, `infra/cdk.out/`,
`configs/aws.local.yaml`.

- [ ] **Step 1: Write failing tests**

```python
def test_build_command_platform_and_tag(): ...                 # fake run records argv: --platform linux/amd64, -f docker/Dockerfile.cpu
def test_dirty_tree_refused(monkeypatch): ...
def test_login_password_not_in_argv(): ...                     # Stubber ECR token; assert token absent from every argv, passed via input=
def test_dockerignore_excludes_secrets(): assert {".env", "data/"} <= set(read_dockerignore())
@pytest.mark.docker
def test_image_runs_smoke_build(tmp_path): ...                 # docker run … qshield build-dataset configs/dataset/smoke.yaml --out-root /out  (volume tmp_path:/out) → train.jsonl exists
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the full suite, then `uv run pytest -m docker --run-docker tests/aws/test_image.py`. Expected:
  PASS. Record the image size in the report.
- [ ] **Step 5: Commit** `feat: cpu container image and ecr push`.

---

### Task 6: Build CLI path overrides

**Files:**
- Modify: `src/qshield/cli.py` (`build-dataset` and `build-unlabeled` gain `--raw-root`, `--out-root`, `--version`,
  `--llm-cache`, `--llm-cache-seed`, all mapped onto `load_build_config(path, **overrides)` and `LLMConfig`)
- Test: `tests/test_cli.py`

**Interfaces:**
- Produces: `qshield build-dataset CONFIG [--no-llm] [--raw-root P] [--out-root P] [--version V] [--llm-cache P]`,
  which prints the output dir as `wrote <path>`. Task 7 placeholders fill these options.

- [ ] **Step 1: Write failing test**

```python
def test_build_dataset_overrides(tmp_path):
    r = CliRunner().invoke(app, ["build-dataset", "configs/dataset/smoke.yaml", "--out-root", str(tmp_path), "--version", "t1"])
    assert r.exit_code == 0 and (tmp_path / "t1" / "stats.json").exists()
```

- [ ] **Step 2–4:** Run (FAIL), implement, then run the full suite (PASS).
- [ ] **Step 5: Commit** `feat: path overrides for build commands`.

---

### Task 7: Job specs, preflight and launcher

**Files:**
- Create: `src/qshield/aws/jobs.py`
- Modify: `src/qshield/cli.py`
- Test: `tests/aws/test_jobs.py`

**Interfaces:**
- Consumes: `AwsSettings`, `image_exists`, `image_tag`, `version_exists`.
- Produces:
  - `JobSpec`, loaded from YAML by `JobSpec.load(path) -> JobSpec`:
    - `name: str` (matches `[a-z0-9-]{1,30}`);
    - `kind: "processing" | "training"`;
    - `image: "cpu" | "gpu"`;
    - `instance_type: str`, `instance_count: int = 1`, `volume_gb: int = 50`, `max_runtime_s: int`;
    - `spot: bool = False` (training only; `max_wait_s` defaults to 2 × `max_runtime_s`);
    - `command: list[str]`;
    - `inputs: dict[str, str]`;
    - `outputs: dict[str, str]`;
    - `continuous_outputs: list[str] = []` (processing only; those outputs use `S3UploadMode: Continuous`);
    - `env: dict[str, str] = {}`;
    - `dataset_version: str | None` (checked by the preflight when an output is `dataset`).
  - **Input and output aliases** resolve to S3 URIs:
    - `raw` → `s3://<bucket>/raw/`;
    - `dataset:<v>` → the version prefix;
    - `dataset` (output) → `s3://<bucket>/datasets/qshield-ner/`;
    - `cache` → `s3://<bucket>/cache/llm/`;
    - `s3://…` passes through.
  - **Placeholders in `command`:**
    - `{input:<name>}` → `/opt/ml/processing/input/<name>` (processing) or `/opt/ml/input/data/<name>` (training);
    - `{output:<name>}` → `/opt/ml/processing/output/<name>`;
    - `{model}` → `/opt/ml/model`;
    - `{checkpoints}` → `/opt/ml/checkpoints`;
    - in local mode, each resolves to the matching local path: `raw` → `data/raw`, `dataset:<v>` → `data/<v>`,
      outputs → `data/`, `cache` → `data/cache/llm`.
  - `job_name(spec, now) -> str` returns `qs-<name>-<YYYYmmdd-HHMMSS>`, at most 63 characters.
  - `build_request(spec, s: AwsSettings, image_uri: str, now) -> dict`:
    - returns kwargs for `create_processing_job` or `create_training_job`;
    - `ContainerEntrypoint = ["qshield", *resolved command]`;
    - environment: `QSHIELD_BUCKET`, `QSHIELD_MLFLOW_ARN`, `QSHIELD_HF_SECRET_ID`, `QSHIELD_JOB_NAME`, `AWS_REGION`,
      plus `spec.env` (never a token);
    - tags: `project=qshield`, `git_sha`, `dataset_version`;
    - training adds `EnableManagedSpotTraining` and `CheckpointConfig` with S3 URI
      `s3://<bucket>/runs/<job_name>/checkpoints/`.
  - `preflight(spec, s, *, sm=None, quotas=None, ecr=None, s3=None) -> list[str]` returns problems; empty means OK.
    It checks:
    1. the instance type is in the region's allowed values;
    2. the service quota named `"<instance_type> for processing job usage"` (or `"… for spot training job usage"` /
       `"… for training job usage"`) is ≥ `instance_count`. The quota is looked up by name through `list_service_quotas`
       for `ServiceCode="sagemaker"`;
    3. the image tag exists in ECR;
    4. when an output is `dataset`, `version_exists(dataset_version)` is False;
    5. no `env` value matches `hf_[A-Za-z0-9]{10,}`.
  - `launch(spec, s, *, local=False, wait=False, sm=None, run=subprocess.run) -> str`:
    - local mode runs the resolved command as a subprocess and returns `"local"`;
    - otherwise it runs the preflight and raises `PreflightError` listing every problem;
    - then it submits and returns the job name. `--wait` polls every 30 s and prints status transitions.
  - CLI:
    - `qshield launch JOB_YAML [--local] [--wait] [--allow-dirty]`
    - `qshield jobs status NAME`
    - `qshield aws check JOB_YAML...` (preflight only)

Instance-type availability check: Processing validates instance types against the API enum; use
`sm.meta.service_model.shape_for("ProcessingInstanceType").enum` for processing and `"TrainingInstanceType"` for
training. This needs no network and matches the botocore version. Regional availability beyond the enum shows up in
the quota check, because the quota is absent when the type is not offered.

- [ ] **Step 1: Write failing tests**

```python
def test_placeholders_processing(): ...         # "{input:raw}" → /opt/ml/processing/input/raw
def test_placeholders_local(): ...              # → data/raw
def test_request_processing_shape(): ...        # ProcessingInputs S3Uri for raw, Outputs S3Uri dataset prefix, Entrypoint starts "qshield", tags present
def test_request_training_spot_checkpoints(): ...
def test_request_has_no_token(): assert "hf_" not in json.dumps(build_request(spec, s, uri, now))
def test_preflight_zero_quota(): ...             # Stubber service-quotas Value 0.0 → message contains quota name, "0", region
def test_preflight_missing_quota_means_unavailable(): ...
def test_preflight_existing_dataset_version(): ...   # moto bucket with v1/stats.json → problem mentions "v1"
def test_preflight_missing_image(): ...
def test_launch_raises_before_submit_on_problems(): ...   # Stubber expects no create_* call
def test_job_name_length(): assert len(job_name(spec_long_name, now)) <= 63
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the full suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: job specs, preflight and sagemaker launcher`.

---

### Task 8: MLflow tracking helpers and server control

**Files:**
- Create: `src/qshield/tracking.py`
- Modify: `pyproject.toml` (add `mlflow==<minor matching Task 3>`, `sagemaker-mlflow`), `src/qshield/cli.py`,
  `src/qshield/data/build.py` (log the build as an MLflow run when a tracking URI is configured)
- Test: `tests/test_tracking.py`

**Interfaces:**
- Produces:
  - `tracking_uri(s: AwsSettings | None) -> str | None` resolves in this order: `MLFLOW_TRACKING_URI` env, then
    `s.mlflow_arn`, then None.
  - `start_run(experiment: str, run_name: str, *, params: dict, tags: dict, uri: str | None)`: a context manager.
    It is a no-op yielding `None` when `uri` is None. Standard tags `git_sha`, `dataset_version` and `job_name`
    (from env `QSHIELD_JOB_NAME` when set) are always added.
  - The dataset build logs to experiment `qshield-datasets` with:
    - params: config version, seed, mix total;
    - metrics: per-split counts, LLM drop and cache counts;
    - artifact: `stats.json`.
  - CLI: `qshield mlflow start|stop|status` (SageMaker `start_mlflow_tracking_server` / `stop_…` / `describe_…`), and
    `qshield mlflow ui` (prints a presigned URL from `create_presigned_mlflow_tracking_server_url`).

- [ ] **Step 1: Write failing tests** (local MLflow file store: `uri=f"file:{tmp_path}"`)

```python
def test_start_run_noop_without_uri(): ...
def test_build_logs_run(tmp_path): ...          # smoke build with MLFLOW_TRACKING_URI=file:… → 1 run in "qshield-datasets" with artifact stats.json
def test_run_tags_include_git_sha(tmp_path): ...
def test_stop_calls_api(): ...                  # Stubber stop_mlflow_tracking_server
```

- [ ] **Step 2–4:** Run (FAIL), implement, then run the full suite (PASS).
- [ ] **Step 5: Commit** `feat: mlflow tracking helpers and server control`.

---

### Task 9: Job definitions and runbook

**Files:**
- Create:
  - `configs/jobs/build-dataset.yaml`
  - `configs/jobs/build-dataset-smoke.yaml`
  - `configs/jobs/build-unlabeled.yaml`
  - `docs/runbook-aws.md`
- Test: `tests/aws/test_job_configs.py`

Job definitions (exact values):

- **`build-dataset.yaml`:**
  - `kind: processing`, `image: cpu`, `instance_type: ml.m5.xlarge`, `volume_gb: 50`, `max_runtime_s: 86400`;
  - `inputs: {raw: raw, cache-seed: cache}` (the input name `cache-seed` differs from the output name `cache`: SageMaker rejects a name used as both);
  - `outputs: {dataset: dataset, cache: cache}`, `continuous_outputs: [cache]`;
  - `command: [build-dataset, configs/dataset/default.yaml, --version, v1, --raw-root, "{input:raw}", --out-root, "{output:dataset}", --llm-cache, "{output:cache}", --llm-cache-seed, "{input:cache-seed}"]`;
  - `dataset_version: v1`.
  - `JobSpec.load` rejects a spec whose `--version` argument differs from `dataset_version`.
  - `--llm-cache-seed` maps to `CachingClient(seed_dir=…)` from Task 4. Task 6 adds the option.
- **`build-dataset-smoke.yaml`:** the same, but with `configs/dataset/smoke.yaml`, `--version smoke-1`, no `raw` input
  (it uses the fixtures in the image), no cache, `max_runtime_s: 1800`, `dataset_version: smoke-1`, and `--no-llm`.
- **`build-unlabeled.yaml`:** `ml.m5.xlarge`, input `source-dataset: dataset:v1` (not `dataset`, which is the output name), output `s3://<bucket>/datasets/qshield-ner/v1-unlabeled/`.

`docs/runbook-aws.md` lists the exact commands, in order:
1. `aws sso login` / profile check (`aws sts get-caller-identity`).
2. `cdk bootstrap aws://<account>/eu-central-1`.
3. `npx aws-cdk@2 deploy -c budget_email=<you> -c budget_usd=300`.
4. Put the HF secret value with `aws secretsmanager put-secret-value --secret-id qshield/hf-token --secret-string file://…`,
   with a note never to paste the token on the command line in shared terminals.
5. Request Bedrock model access, then list profiles with
   `aws bedrock list-inference-profiles --region eu-central-1 --query "inferenceProfileSummaries[?contains(inferenceProfileId,'ergo')].inferenceProfileId"`
   and confirm `global.amazon.ergo-1.0` (already set in `configs/dataset/default.yaml`) is listed and `ACTIVE`. A global
   profile may route requests to any commercial region, outside the EU; this is acceptable because the data is synthetic.
6. `qshield aws sync-outputs`.
7. Service Quotas: `ml.m5.xlarge for processing job usage` ≥ 1 (8 granted on 2026-12-05). Plan 3 adds the GPU quotas `ml.g5.xlarge` /
   `ml.g6.xlarge` for spot training job usage.
8. `qshield image push cpu`.
9. `qshield aws check configs/jobs/fetch-raw.yaml` and `qshield launch configs/jobs/fetch-raw.yaml --wait`.
10. `qshield aws check configs/jobs/build-dataset.yaml`.
11. `qshield launch configs/jobs/build-dataset.yaml --wait`.
12. `qshield dataset list` and `qshield dataset pull v1`.
13. `qshield mlflow stop` when idle.

The runbook also has a cost table: Processing `ml.m5.xlarge` ≈ $0.23/h; MLflow Small billed while running; a Bedrock
full build costs depend on Amazon Ergo pricing: estimate from the LLM smoke job's token usage before the full build, and expect ≈ $0 on cached re-runs.

- [ ] **Step 1: Write failing tests**

```python
def test_all_job_configs_load(): [JobSpec.load(p) for p in Path("configs/jobs").glob("*.yaml")]
def test_build_dataset_request_resolves(): ...  # build_request with fake settings → output S3Uri ends "datasets/qshield-ner/", cache output Continuous
def test_version_mismatch_rejected(tmp_path): ... # --version v2 with dataset_version v1 → error
```

- [ ] **Step 2–4:** Run (FAIL), implement, then run the full suite (PASS). Then run
  `qshield launch configs/jobs/build-dataset-smoke.yaml --local`. Expected: it writes `data/smoke-…/stats.json`.
- [ ] **Step 5: Commit** `feat: dataset build job definitions and aws runbook`.

---

### Task 10: Live deployment and cloud smoke run (human gate)

**This task changes a real AWS account and costs money.** The executor stops before Step 1 and asks the user to
confirm the account (`aws sts get-caller-identity`), the region and the budget email. The user runs or approves each
of the following:

- [ ] **Step 1:** Run steps 1–3 and 6 of the runbook (bootstrap, deploy, sync-outputs). Expected: `configs/aws.local.yaml`
  is written and `qshield aws check configs/jobs/build-dataset-smoke.yaml` reports either no problems or only quota
  problems.
- [ ] **Step 2:** The user puts the HF secret value and requests any missing quotas. Re-run `qshield aws check` until it
  is clean.
- [ ] **Step 3:** `qshield image push cpu`, then `qshield mlflow start` and wait for `qshield mlflow status` to print
  `Started` (runbook step 12). Then `qshield launch configs/jobs/build-dataset-smoke.yaml --wait`, then
  `qshield dataset verify smoke-1 --deep`. Expected: `Completed`; verify passes; `qshield dataset list` shows the smoke
  version; an MLflow run `dataset-smoke-1` exists in `qshield-datasets`.
- [ ] **Step 4:** Re-launch the same job spec. Expected: the preflight refuses, because the version exists.
- [ ] **Step 5:** LLM smoke, before the full build (runbook step 14). `qshield launch
  configs/jobs/build-dataset-llm-smoke.yaml --wait`, then `qshield dataset verify smoke-llm-1 --deep` and
  `qshield dataset pull smoke-llm-1`. Expected: `Completed`; verify passes; `stats.json` shows `llm.cache.misses` > 0,
  `llm_errors` == 0 for train and test, and `llm.train.kept` + `llm.test.kept` > 0; `s3://<bucket>/cache/llm/` now has
  entries. Stop here if any of these fail.
- [ ] **Step 6:** Fetch the raw corpora on SageMaker, not locally: `qshield aws check configs/jobs/fetch-raw.yaml`, then
  `qshield launch configs/jobs/fetch-raw.yaml --wait` (runbook step 10). Then
  `qshield launch configs/jobs/build-dataset.yaml --wait`. This requires
  `llm.model_id` to be set; otherwise use the `--no-llm` variant and record that. Then `qshield dataset verify v1 --deep`.
  Expected: `v1` verifies and is listed; record the wall time, cost estimate and cache counts in the runbook. A failed
  verify means the version is not usable: investigate it, do not reuse the name.
- [ ] **Step 7:** `qshield mlflow stop`. Commit the runbook updates: `docs: record first aws build`.

---

## Self-review notes

- **Spec 10 coverage:**
  - region: Global Constraints and Task 3;
  - storage prefixes: Task 3;
  - containers: Task 5 (GPU image deferred to plan 3, P2-R5);
  - dataset build job: Tasks 7 and 9;
  - training jobs with spot and checkpoints: request builder in Task 7, first use in plan 3;
  - benchmark Processing job: plan 3 adds the job YAML; the launcher already supports it;
  - MLflow tracking and registry: Tasks 3 and 8 (registry use is in plan 3);
  - CDK stack and budget: Task 3;
  - launcher and `--local`: Task 7; `qshield sweep` is plan 3;
  - Bedrock through the execution role: Tasks 3 and 4;
  - Secrets Manager: Tasks 1 and 3;
  - quota and availability checks: Task 7.
- **Spec 7.7:** S3 versioning and dataset card: Task 2.
- **Spec 7.5:** cost and re-runs: Task 4.
- **Not in this plan:** `qshield train`, `qshield sweep`, the GPU image, the benchmark job and the model registry
  (all plan 3).
