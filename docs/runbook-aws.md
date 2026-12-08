# AWS runbook: dataset builds on SageMaker

Region: `eu-central-1`. Run the commands from the repo root unless a step says otherwise. Each step gives a
PowerShell and a bash form where the shells differ. Commands that are the same in both are shown once.

Principle: every data step runs as a SageMaker job. No corpus or dataset is downloaded to this machine and then
uploaded. `qshield launch --local` runs a job on this machine, and it is only for the committed smoke fixtures.

## Costs

| Item | Cost |
|---|---|
| SageMaker Processing `ml.m5.xlarge` | about $0.23 per hour, billed while the job runs |
| SageMaker MLflow Small | billed while the server runs: stop it when idle (step 17) |
| Bedrock LLM smoke (`build-dataset-llm-smoke`, 16 calls) | depends on Amazon Ergo pricing; see token usage in `stats.json` |
| Bedrock full build (`build-dataset`, first run) | depends on Amazon Ergo pricing; estimate from the LLM smoke job's token usage before the full build |
| Bedrock cached re-run (LLM reply cache hit) | about $0 |

The `llm_input_tokens` and `llm_output_tokens` totals in `stats.json` cover fresh Bedrock calls only. Cache hits make
no call and add nothing.

The budget alarm is set to `budget_usd: 1000` in `infra/cdk.json`. No budget alarm is created unless
`budget_email` is passed at deploy time (step 3).

## Acceptance after every dataset job

Job-written versions skip the checks that `qshield dataset push` runs (sha256 of every file, no extras, `stats.json`
uploaded last). A Processing upload does none of that, so after every dataset job run one of these as a mandatory
step, before you use the version:

```
qshield dataset verify <version> --deep
qshield dataset pull <version>
```

`verify --deep` downloads every listed file and compares sha256 with `stats.json`. `pull` does the same while it
downloads. A failed verify means the version is incomplete or altered. Treat it as not usable, read the job logs,
and do not reuse the version name: a fixed build goes under a new version.

## Network

The processing jobs run with the default SageMaker networking. `jobs.py` sets no network isolation and no VPC,
so the jobs need outbound internet access. `fetch-raw` downloads from the Hugging Face Hub and GitHub. `build-dataset`
calls Bedrock. `build-unlabeled` downloads Wikipedia from the Hugging Face Hub.

## Steps, in order

### 0. Select the profile and region

Every `aws` and `npx aws-cdk` command below reads these variables. Set them in the same shell session before you
run anything else. Without them the commands use your default profile. The AWS CLI and botocore read
`AWS_DEFAULT_REGION`, so set it as well as `AWS_REGION`.

PowerShell:

```powershell
$env:AWS_PROFILE = "qshield"
$env:AWS_REGION = "eu-central-1"
$env:AWS_DEFAULT_REGION = "eu-central-1"
```

bash:

```sh
export AWS_PROFILE=qshield AWS_REGION=eu-central-1 AWS_DEFAULT_REGION=eu-central-1
```

### 1. Check the profile

If the `qshield` profile uses SSO, log in first (same command in both shells):

```
aws sso login --profile qshield
```

If it uses access keys, configure them for the profile instead with `aws configure --profile qshield`.

Then confirm the identity (same in both shells):

```
aws sts get-caller-identity --region eu-central-1
```

Note the 12-digit `Account` value. Step 2 needs it.

### 2. Bootstrap CDK

Run from `infra/`. Replace `<account>` with the 12-digit account ID from step 1 (same in both shells):

```
cd infra
npx aws-cdk@2 bootstrap aws://<account>/eu-central-1
cd ..
```

### 3. Deploy the stack

Run from `infra/`. Replace `<your-email>` with the address that should receive budget alerts. Without
`budget_email` no budget alarm is created. Do not commit a real address into the repo.

```
cd infra
npx aws-cdk@2 deploy -c budget_email=<your-email>
cd ..
```

### 4. Store the Hugging Face token

Write the token to a file that you delete afterwards. Never paste the token on the command line in a shared
terminal: it lands in shell history and on screen. Then store it in the secret `qshield/hf-token`
(same in both shells):

```
aws secretsmanager put-secret-value --region eu-central-1 --secret-id qshield/hf-token --secret-string file://<path-to-token-file>
```

### 5. Check Bedrock model access

Request Bedrock model access in the console. Then confirm Z.ai GLM 4.7 Flash is listed and `ACTIVE` in the region.
The expected id is `zai.glm-4.7-flash` (on-demand, in-region), already set in `configs/dataset/default.yaml`. Amazon
Ergo (`global.amazon.ergo-1.0`) stays allowed in IAM but throttled the full build at 32 parallel calls:

```
aws bedrock list-foundation-models --region eu-central-1 --query "modelSummaries[?modelId=='zai.glm-4.7-flash'].[modelId,modelLifecycle.status]"
```

A global profile may route requests to any commercial AWS region, outside the EU. This is acceptable because the
generated data is synthetic. The model does not support `temperature`, so the client never sends it.

### 6. Write the stack outputs

Writes the bucket, role, ECR repositories and MLflow ARN to `configs/aws.local.yaml`:

```
qshield aws sync-outputs
```

### 7. Create the empty LLM cache marker

The first `build-dataset` run reads the LLM cache as an S3 input. SageMaker refuses to start a job whose S3 input
prefix matches no objects, and the cache is empty before the first run. This command writes an empty
`cache/llm/.keep` marker. It is safe to re-run; it reports when the marker already exists:

```
qshield aws init-cache
```

### 8. Check the service quota

`ml.m5.xlarge for processing job usage` must be at least 1 in `eu-central-1` (8 granted on 2026-12-05). Check it
in Service Quotas. Plan 3 adds the GPU quotas `ml.g5.xlarge` and `ml.g6.xlarge` for spot training job usage.

### 9. Build and push the CPU image

Pick one tree state and use it for every command from this step on. The image tag is the git short SHA. It
becomes `<sha>-dirty` when a tracked file with uncommitted changes is not excluded by `.dockerignore`. The `--allow-dirty`
flag tags such a tree this way. The notebook `test_kz_gliner.ipynb` does not count: `.dockerignore` excludes
`*.ipynb`, so its modification leaves the tag as the clean SHA. Any other modified tracked file does count.

If `qshield` refuses the tree, either commit the change and run without the flag, or pass `--allow-dirty` to every
one of these commands. Do not mix them: `aws check` and `launch` look for the tag that the current tree produces. A
different tag is not in ECR and the preflight fails. A `<sha>-dirty` tag is reused by different dirty trees, so it
does not identify one exact build. Prefer committing before a real build.

```
qshield image build cpu --allow-dirty   # builds in AWS CodeBuild and pushes to ECR
```

Drop `--allow-dirty` from both lines if the tree is clean.

### 10. Fetch the raw corpora on SageMaker

The job `configs/jobs/fetch-raw.yaml` runs `qshield fetch` for collection3, conll2003, fewnerd, kaznerd and nerel
inside SageMaker. It writes the loader layout straight to `s3://<bucket>/raw/`. Nothing is downloaded to this machine.
Step 4 must be done first: kaznerd is gated, and the job reads the token from `qshield/hf-token` through its execution
role. The token is never put in the job environment. The job needs outbound internet access (see Network). If you
used `--allow-dirty` in step 9, add it to both lines below (same in both shells):

```
qshield aws check configs/jobs/fetch-raw.yaml
qshield launch configs/jobs/fetch-raw.yaml --wait
```

This fills the `raw/` input prefix. Without it the preflight in step 11 reports the empty `raw` input. The collection3
and NEREL archives are checked against pinned sha256 values during the fetch. The job also writes
`raw/_manifest.json`, which lists the sha256 and size of every file. `qshield raw pull` checks each download against
that manifest, and `qshield raw push` writes the same manifest. A pull that fails on a mismatch means the copy in S3 is
not usable: fetch the raw data again. `qshield raw pull` downloads only the files the manifest lists and warns about
other objects under `raw/`, such as leftover `_staging` files. `qshield raw push` refuses when the manifest lists files
that `data/raw` lacks, so it never drops the job's entries; `--force` keeps them.

`qshield raw push` is kept only for data prepared on this machine, for example a corpus you assembled by hand into
`data/raw`. Do not use it for the five sources above: the job already produces that layout in S3.

### 11. Run the preflight checks

Nothing is submitted. Use the same `--allow-dirty` choice as step 9 (same in both shells):

```
qshield aws check configs/jobs/build-dataset.yaml --allow-dirty
```

### 12. Start MLflow

The stack creates the tracking server but does not start it. A job skips MLflow logging when the server is not
`Started`, and it logs a warning and continues. Start it before the cloud smoke builds (billed while it runs):

```
qshield mlflow start
qshield mlflow status
```

Repeat `qshield mlflow status` until it prints `Started`. It can take several minutes.

### 13. Cloud smoke build

No inputs and no LLM. This proves the image, the role, the S3 output and the MLflow logging end to end. Use the
same `--allow-dirty` choice as step 9 (same in both shells):

```
qshield aws check configs/jobs/build-dataset-smoke.yaml --allow-dirty
qshield launch configs/jobs/build-dataset-smoke.yaml --wait --allow-dirty
qshield dataset verify smoke-1 --deep
```

Expected: the job completes, `smoke-1` verifies, and an MLflow run `dataset-smoke-1` exists in the `qshield-datasets`
experiment.

### 14. LLM smoke build

Sixteen Bedrock calls (`configs/dataset/smoke-llm.yaml`), a few cents. It runs the same cache path as the full
build: the seed is read from `cache/llm/`, and new replies are written back continuously. Run it before the full
build, so the Bedrock IAM, the cache upload and the error accounting are not first exercised by the expensive build.
Same `--allow-dirty` choice as step 9 (same in both shells):

```
qshield aws check configs/jobs/build-dataset-llm-smoke.yaml --allow-dirty
qshield launch configs/jobs/build-dataset-llm-smoke.yaml --wait --allow-dirty
qshield dataset verify smoke-llm-1 --deep
qshield dataset pull smoke-llm-1
```

Then read `data/smoke-llm-1/stats.json` and check:

- `llm.cache.misses` is greater than 0 (replies came from Bedrock on this run);
- `llm.train.llm_errors` and `llm.test.llm_errors` are 0, and `llm_error_codes` is empty;
- `llm.train.kept` plus `llm.test.kept` is greater than 0.

Then confirm the cache is in S3. Take the bucket name from `configs/aws.local.yaml`:

```
aws s3 ls s3://<bucket>/cache/llm/ --recursive --summarize --region eu-central-1
```

The listing shows the cache entries (`<key[:2]>/<key>.json`). If `misses` is above 0 but the listing has no entries,
the continuous upload failed. Stop and investigate before step 15.

### 15. Launch the full dataset build

Use the same `--allow-dirty` choice as step 9 (same in both shells):

```
qshield aws check configs/jobs/build-dataset.yaml --allow-dirty
qshield launch configs/jobs/build-dataset.yaml --wait --allow-dirty
qshield dataset verify v1 --deep
```

Expected: `v1` verifies. A failed verify means "do not use", as described in the acceptance section above.

### 16. List and pull the dataset

```
qshield dataset list
qshield dataset pull v1
```

### 17. Stop MLflow when idle

```
qshield mlflow stop
```

## Unlabeled corpus (after v1 is published)

`build-unlabeled` reads the published `v1` dataset and publishes the immutable version `v1-unlabeled`. It needs
the dev and test files of `v1`. It excludes every dev and test text, and it refuses to run without them. It has no
raw input. It downloads Wikipedia from the Hugging Face Hub, so it needs outbound internet access (see Network).

```
qshield aws check configs/jobs/build-unlabeled.yaml --allow-dirty
qshield launch configs/jobs/build-unlabeled.yaml --wait --allow-dirty
qshield dataset verify v1-unlabeled --deep
```

## Training and benchmark (round 1)

Trains the round-1 experiments in `configs/experiments/round1/` on SageMaker and benches the trained models on CPU.
Every job runs in SageMaker. Nothing is trained or benched on this machine.

### Costs and quotas

| Item | Cost or limit |
|---|---|
| Training `ml.g6.xlarge` spot | about $1.0 per hour, about a third of on-demand |
| Training quota, GPU (`ml.g6.xlarge`, `ml.g5.xlarge`, `ml.g6e.xlarge`) | one instance each, on-demand and spot |
| Training quota, CPU (`ml.c7i.4xlarge`), on-demand and spot | 4 each |
| Training quota, CPU (`ml.c7i.8xlarge`), `crf` config, on-demand and spot | 2 each |
| Processing quota, bench (`ml.c7i.2xlarge`) | 2 |
| MLflow Small | $0.886 per hour while it runs: start it before, stop it after |

The CPU configs (`crf`, `perceptron`) set `job.spot: false` for round 1. The GPU configs are spot. The `crf` config runs on
`ml.c7i.8xlarge` (64 GiB); `perceptron` stays on `ml.c7i.4xlarge`.

`qshield sweep` reads the quotas and the training jobs that are `InProgress` or `Stopping` when it starts, then plans
the slots from them. It does not reserve quota. A job that another user starts between two polls can take a slot, and
the sweep then records that launch as an `error`. Check the table after the sweep.

### Prerequisites

- The CPU image is pushed (step 9 of the dataset steps above). The GPU image is built and pushed as well, with the
  same `--allow-dirty` choice:

```
qshield image build gpu --allow-dirty   # builds in AWS CodeBuild and pushes to ECR
```

- `v1` is published and verified. `smoke-llm-1` verifies too (step 14).

### Steps

1. Start MLflow and wait for `Started` (`qshield mlflow start`, then `qshield mlflow status`).
2. Validate one config. `--dry-run` reads the YAML, checks it against the job-spec rules and prints the container
   command. It makes no AWS call, so it is the cheapest check:

   ```
   qshield launch-experiment configs/experiments/round1/mdeberta.yaml --dry-run
   ```

3. Smoke run: one epoch on the LLM smoke dataset. It checks the GPU image, the S3 input and the ONNX export before
   the real runs. `--dataset-version` and `--epochs` override the config for this launch only:

   ```
   qshield launch-experiment configs/experiments/round1/mdeberta.yaml --dataset-version smoke-llm-1 --epochs 1 --wait --allow-dirty
   ```

   The preflight runs inside the launch. It checks the instance quota, the image and the input prefixes, and it
   refuses before anything is created if one of them fails.

4. Sweep the whole round:

   ```
   qshield sweep configs/experiments/round1 --wait --poll-s 60 --allow-dirty
   ```

   The sweep launches each config on the first instance type in its `job.instance_types` that has a free quota.
   Configs that do not fit wait and launch when a slot frees (`--wait`). Without `--wait` the sweep submits what fits
   and stops. It prints a table (name, job, instance, status) and writes the same rows to `data/sweeps/<UTC>.json`.
   A row that is not launched says why: `not launched: no free ml.g6.xlarge slot` means the quota is full, and
   `not launched: quota <name> is 0 or missing` means the region offers no such quota. `rejected` names the preflight
   problem, and `error` names the error SageMaker returned for that launch. An interrupt (Ctrl-C) saves the record and
   lists the jobs that are still submitted, so none is left unnoticed.

5. Bench the trained models. Pass the training job names printed by the launches (`submitted qs-...`), one per model.
   Each job becomes an input channel, and the report of each model is named after its training job:

   ```
   qshield bench-launch qs-mdeberta-round1-20261206-101010 qs-xlmr-round1-20261206-101500 --dataset-version v1 --wait --allow-dirty
   ```

   To smoke the bench first, bench the smoke model with the smoke dataset. It must be given `--dataset-version smoke-llm-1`,
   because the default `v1` is the dataset the real models were trained on:

   ```
   qshield bench-launch qs-mdeberta-round1-<smoke job> --dataset-version smoke-llm-1 --wait --allow-dirty
   ```

   The reports land in `s3://<bucket>/benchmarks/<training job>.json`. Check a job with `qshield jobs status <job>`.

6. Stop MLflow when the runs are finished: `qshield mlflow stop`.

### Relaunching after an ONNX export failure

The export runs after the last epoch, when the weights are already published. A failure there leaves the job
`Failed`, but its checkpoints stay in `s3://<bucket>/runs/<job>/checkpoints/`, with the best weights and the MLflow
run id. Do not retrain. Relaunch from those checkpoints:

```
qshield launch-experiment configs/experiments/round1/mdeberta.yaml --resume-from <failed job> --wait --allow-dirty
```

The new job restores the last checkpoint. Every epoch that already finished is skipped, the best weights are published
again, and the ONNX export runs. The new job logs into the same MLflow run. Its outputs are under `runs/<new job>/`,
so bench it by the new job name. `--resume-from` is refused when the old job left no checkpoints, and when the old job is
still `InProgress` or `Stopping`. Pass the same `--dataset-version` and `--epochs` as the failed job, or the resumed run
follows different settings.

The resumed job writes its checkpoints back into `runs/<failed job>/checkpoints/`, so it overwrites that job's last
checkpoint. The failed job's own run is not kept separately. Copy that prefix first if you need the original state.

### CRF checkpoints and resume

The `crf` config checkpoints every grid fit. Each finished fit writes `checkpoints/grid/c1=<c1>_c2=<c2>/` (the model and
`result.json`, which is written last and marks the fit as complete). The grid summary goes to `grid/best.json`, and the
final refit to `checkpoints/refit/`. The job prints one line per fit (`[crf] fit 3/9 c1=... dev_f1=... iters=...`) and
one line when the refit starts and finishes, both in the CloudWatch log for the job.

A result is reused only when its c1, c2, `max_iterations` and seed match the config, so a changed config refits.
To resume a failed CRF job, relaunch from its checkpoints with the same config and flags as the failed job:

```
qshield launch-experiment configs/experiments/round1/crf.yaml --resume-from <failed job> --wait --allow-dirty
```

Finished grid fits and a finished refit are skipped; only the missing fits run.

`model.n_jobs` (default 1) fits the grid points in parallel worker processes. The `crf` config sets 5: the 9 fits run as
2 waves (5 + 4) on `ml.c7i.8xlarge` (64 GiB). Each fit holds the whole train-split feature matrix, so peak memory grows
with `n_jobs`. The per-worker peak is not measured yet; each progress line reports `peak_rss`, so tune `n_jobs` from the
first run's log. The selected pair is the same for any `n_jobs`: ties on dev F1 go to the earlier grid point.
`perceptron` has no grid and does not use `n_jobs`.

Changing the training data, a gazetteer file under `resources/`, the feature code, or the algorithm settings
invalidates the checkpoints: a resumed run refits instead of reusing them. Changing `n_jobs` or the grid lists does not.
A worker failure cancels the fits still queued; fits already running finish on their own.

### Notes

- A spot interruption is not a relaunch. SageMaker restarts the same job from its checkpoints by itself.
- Each `launch-experiment` runs the same preflight as `qshield launch`. `qshield aws check` covers job YAML files only.

## Local smoke run

The smoke build uses the committed fixtures and needs no AWS access. It writes `data/smoke-1/stats.json`:

```
qshield launch configs/jobs/build-dataset-smoke.yaml --local
```
