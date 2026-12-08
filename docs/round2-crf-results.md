# Round 2: CRF head on XLM-R and MiniLM

**Verdict (rule P4-R4): keep the softmax head for both models.** A CRF head had to gain at least 0.005 fp32 `f1_cyrl`; both lost.

| Model | Run | Cyrillic F1 fp32 | Delta | Cyrillic F1 int8 | Delta | p95 fp32 ms | Best dev micro F1 | Training time |
|---|---|---|---|---|---|---|---|---|
| XLM-R | softmax (round 1) | 0.952 | | 0.942 | | 97.7 | 0.9190 | 2.0 h |
| XLM-R | CRF, head_lr 1e-3 | 0.944 | -0.007 | 0.941 | -0.002 | 90.0 | 0.9269 | 2.4 h |
| XLM-R | CRF, head_lr 1e-2 | 0.946 | -0.006 | 0.933 | -0.009 | 101.8 | 0.9188 | 3.0 h |
| MiniLM | softmax (round 1) | 0.944 | | 0.934 | | 33.9 | 0.9126 | 0.8 h |
| MiniLM | CRF, head_lr 1e-3 | 0.926 | -0.018 | 0.934 | +0.000 | 36.1 | 0.9217 | 1.3 h |
| MiniLM | CRF, head_lr 1e-2 | 0.925 | -0.019 | 0.930 | -0.004 | 27.4 | 0.9236 | 1.4 h |

Deltas are computed before rounding. p95 is for 128 pre-tokens at 4 threads. The per-label deltas are in `data/report-round2/report.md`.

## Reading the numbers

- **Dev and test disagree.** The CRF runs reach equal or higher dev micro F1 than softmax but lower test `f1_cyrl`. This run does not explain why.
- **Training had not converged the same way.** Round-1 softmax runs were still improving at epoch 5. All four CRF runs stopped early (no dev gain for 2 epochs): XLM-R at epoch 5, MiniLM at epoch 4.
- **MiniLM CRF int8 scores higher than its own fp32** (0.934 against 0.926). This is unexpected and not investigated.
- **Latency differences are noise.** p95 moves between -19% and +7% across runs of the same architecture, measured in separate jobs.
- **Training times** are not a clean comparison: the instance types differ between runs.
- One seed per run. Choosing the better of two CRF runs on test data favours CRF, and it still lost.

## Jobs

Training ran in `ap-northeast-2`, benchmarks in `eu-central-1`, image tag `abb9c60bfb49`. Job names are in `data/sweeps/round2-seoul.json`.

The best CRF run of each model by fp32 `f1_cyrl` (XLM-R head_lr 1e-2, MiniLM head_lr 1e-3) is grouped under `s3://qshieldstack-bucket83908e77-e1shfl60wttw/models/round2/<model>-crf/<variant>/`.
