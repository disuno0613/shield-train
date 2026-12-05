# AWS runbook: dataset builds on SageMaker

Region: `eu-central-1`. Run every command from the repo root unless a step says otherwise.
Never paste the Hugging Face token on a command line in a shared terminal (see step 4).

## Costs

| Item | Cost |
|---|---|
| SageMaker Processing `ml.m5.xlarge` | about $0.23 per hour, billed while the job runs |
| SageMaker MLflow Small | billed while the server runs: stop it when idle (step 13) |
| Bedrock full build (`build-dataset`, first run) | about $150 to $200 |
| Bedrock cached re-run (LLM reply cache hit) | about $0 |

The budget alarm is set to `budget_usd: 1000` in `infra/cdk.json`. No budget alarm is created unless
`budget_email` is passed at deploy time (step 3).

## Steps, in order

1. Check the AWS profile and the caller identity:

   ```sh
   aws sso login
   aws sts get-caller-identity
   ```

2. Bootstrap CDK in the account and region:

   ```sh
   cdk bootstrap aws://<account>/eu-central-1
   ```

3. Deploy the stack. Replace `<your-email>` with the address that should receive budget alerts. Without
   `budget_email` no budget alarm is created.

   ```sh
   cd infra && npx aws-cdk@2 deploy -c budget_email=<your-email>
   cd ..
   ```

4. Store the Hugging Face token in the secret `qshield/hf-token`. Put the token in a file you can delete
   afterwards, and never paste it on the command line in shared terminals, where it lands in shell history
   and on screen:

   ```sh
   aws secretsmanager put-secret-value --secret-id qshield/hf-token --secret-string file://<path-to-token-file>
   ```

5. Request Bedrock model access in the console, then confirm the EU inference profile for Claude Sonnet 4.6 is
   listed and `ACTIVE`. `eu.anthropic.claude-sonnet-4-6` is already set in `configs/dataset/default.yaml`:

   ```sh
   aws bedrock list-inference-profiles --region eu-central-1 --query "inferenceProfileSummaries[?contains(inferenceProfileId,'eu.anthropic')].inferenceProfileId"
   ```

6. Write the stack outputs (bucket, role, ECR repositories, MLflow ARN) to `configs/aws.local.yaml`:

   ```sh
   qshield aws sync-outputs
   ```

7. Check the service quota. `ml.m5.xlarge for processing job usage` must be at least 1 (8 granted on 2026-12-05).
   Check it in Service Quotas for `eu-central-1`. Plan 3 adds the GPU quotas `ml.g5.xlarge` and `ml.g6.xlarge`
   for spot training job usage.

8. Build and push the CPU image. The push needs a local build first. Build from a clean git tree, or pass
   `--allow-dirty` to tag the image `<sha>-dirty`:

   ```sh
   qshield image build cpu
   qshield image push cpu
   ```

9. Upload the raw corpora from `data/raw` to S3:

   ```sh
   qshield raw push
   ```

10. Run the preflight checks. Nothing is submitted:

    ```sh
    qshield aws check configs/jobs/build-dataset.yaml
    ```

11. Launch the full dataset build and wait for it to finish:

    ```sh
    qshield launch configs/jobs/build-dataset.yaml --wait
    ```

12. List the published dataset versions and pull `v1`:

    ```sh
    qshield dataset list
    qshield dataset pull v1
    ```

13. Stop the MLflow server when it is idle:

    ```sh
    qshield mlflow stop
    ```

## Unlabeled corpus (after v1 is published)

`build-unlabeled` reads the published `v1` dataset, excludes every dev and test text, and publishes the immutable
version `v1-unlabeled`. It downloads Wikipedia from the Hugging Face Hub, so it needs no raw input:

```sh
qshield aws check configs/jobs/build-unlabeled.yaml
qshield launch configs/jobs/build-unlabeled.yaml --wait
```

## Local smoke run

The smoke build uses the committed fixtures and needs no AWS access. It writes `data/smoke-1/stats.json`:

```sh
qshield launch configs/jobs/build-dataset-smoke.yaml --local
```
