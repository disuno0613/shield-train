# AWS runbook: dataset builds on SageMaker

Region: `eu-central-1`. Run the commands from the repo root unless a step says otherwise. Each step gives a
PowerShell and a bash form where the shells differ. Commands that are the same in both are shown once.

## Costs

| Item | Cost |
|---|---|
| SageMaker Processing `ml.m5.xlarge` | about $0.23 per hour, billed while the job runs |
| SageMaker MLflow Small | billed while the server runs: stop it when idle (step 14) |
| Bedrock full build (`build-dataset`, first run) | about $150 to $200 |
| Bedrock cached re-run (LLM reply cache hit) | about $0 |

The budget alarm is set to `budget_usd: 1000` in `infra/cdk.json`. No budget alarm is created unless
`budget_email` is passed at deploy time (step 3).

## Network

The processing jobs run with the default SageMaker networking. `jobs.py` sets no network isolation and no VPC,
so the jobs need outbound internet access. `build-dataset` calls Bedrock. `build-unlabeled` downloads Wikipedia
from the Hugging Face Hub.

## Steps, in order

### 0. Select the profile and region

Every `aws` and `npx aws-cdk` command below reads these two variables. Set them in the same shell session before
you run anything else. Without them the commands use your default profile.

PowerShell:

```powershell
$env:AWS_PROFILE = "qshield"
$env:AWS_REGION = "eu-central-1"
```

bash:

```sh
export AWS_PROFILE=qshield AWS_REGION=eu-central-1
```

### 1. Check the profile

If the `qshield` profile uses SSO, log in first (same command in both shells):

```
aws sso login --profile qshield
```

If it uses access keys, configure them for the profile instead with `aws configure --profile qshield`.

Then confirm the identity (same in both shells):

```
aws sts get-caller-identity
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
aws secretsmanager put-secret-value --secret-id qshield/hf-token --secret-string file://<path-to-token-file>
```

### 5. Check Bedrock model access

Request Bedrock model access in the console. Then confirm the EU inference profile for Claude Sonnet 4.6 is listed
and `ACTIVE`. `eu.anthropic.claude-sonnet-4-6` is already set in `configs/dataset/default.yaml`:

```
aws bedrock list-inference-profiles --region eu-central-1 --query "inferenceProfileSummaries[?contains(inferenceProfileId,'eu.anthropic')].inferenceProfileId"
```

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

Pick one tree state and use it for this step and for steps 10 and 12. The image tag is the git short SHA, or
`<sha>-dirty` when the tree has uncommitted changes. The `--allow-dirty` flag tags a dirty tree this way.

The working tree is currently dirty (`test_kz_gliner.ipynb` is modified). So either commit or stash the changes
and run without the flag, or pass `--allow-dirty` to every one of these commands. Do not mix them: `aws check` and
`launch` look for the tag that the current tree produces. A different tag is not in ECR and the preflight fails.

```
qshield image build cpu --allow-dirty
qshield image push cpu --allow-dirty
```

Drop `--allow-dirty` from both lines if the tree is clean.

### 10. Upload the raw corpora

Uploads `data/raw` to S3 and skips files whose sha256 already matches (same in both shells):

```
qshield raw push
```

This fills the `raw/` input prefix. Without it the preflight in step 11 reports the empty input.

### 11. Run the preflight checks

Nothing is submitted. Use the same `--allow-dirty` choice as step 9 (same in both shells):

```
qshield aws check configs/jobs/build-dataset.yaml --allow-dirty
```

### 12. Launch the full dataset build

Use the same `--allow-dirty` choice as step 9 (same in both shells):

```
qshield launch configs/jobs/build-dataset.yaml --wait --allow-dirty
```

### 13. List and pull the dataset

```
qshield dataset list
qshield dataset pull v1
```

### 14. Stop MLflow when idle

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
```

## Local smoke run

The smoke build uses the committed fixtures and needs no AWS access. It writes `data/smoke-1/stats.json`:

```
qshield launch configs/jobs/build-dataset-smoke.yaml --local
```
