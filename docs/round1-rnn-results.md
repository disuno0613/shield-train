# Round 1: BiLSTM, BiGRU and ID-CNN CRF taggers

fp32 ONNX, p95 for 128 pre-tokens at 4 threads. One seed, default hyperparameters.

| Model | Cyrillic F1 | Pipeline F1 | p95 ms | Size MB fp32 / int8 | Epochs run | Training time |
|---|---|---|---|---|---|---|
| XLM-R (softmax) | 0.952 | 0.974 | 97.7 | 1059 / 265 | | |
| MiniLM (softmax) | 0.944 | 0.969 | 33.9 | 449 / 113 | | |
| BiGRU-CRF + char-BiLSTM | 0.888 | 0.958 | 4.2 | 40 / 11 | 16 | 1.3 h |
| BiLSTM-CRF + char-CNN | 0.888 | 0.943 | 5.9 | 42 / 10 | 11 | 0.7 h |
| ID-CNN-CRF + char-CNN | 0.851 | 0.932 | 6.7 | 42 / 13 | 10 | 0.7 h |
| CRFsuite | 0.826 | 0.939 | 2.9 (1 thread) | 24 | | |

## Reading the numbers

- **BiGRU-CRF is on the Pareto front:** about 8 times faster than MiniLM fp32 (4.2 ms against 33.9 ms), for 0.056 less Cyrillic F1.
- **int8 costs almost nothing** (at most 0.001 Cyrillic F1) and makes the files 3 to 4 times smaller.
- **Weakest labels are the same for BiLSTM and BiGRU:** PROJECT (about 0.48) and PERSON (about 0.70).
- **False positives are higher than the transformers':** about 7 per 1k against 2 to 5.

## ID-CNN: retrained after diverging

The first run (`qs-idcnn-crf-20261208-114659`, Cyrillic F1 0.815) had a NaN loss from epoch 9. Conv outputs in its epoch-8 weights reached about 900 to 1900, which points to unbounded growth in the shared block; the NaN itself was not reproduced. The block now has layer normalisation, and training skips a step with a non-finite gradient. The retrain had no skipped steps and stopped early (best dev micro F1 0.862 at epoch 5). The old run still appears in `data/report-round1/report.md`; ignore it.

ID-CNN has the highest best dev F1 of the three but the lowest test F1. This was not investigated. It is slower and less accurate than BiGRU, so it is not worth keeping.

## Convergence

All three stopped early with train loss still falling and dev F1 no longer improving. More epochs at the same settings are unlikely to help.

## Jobs

Training in `ap-northeast-2`, benchmarks in `eu-central-1`, image tag `5ff009134c37` (ID-CNN retrain: `239826349c22`). Job names are in `data/sweeps/rnn-seoul.json` and `rnn-idcnn-seoul.json`.

All three are grouped under `s3://qshieldstack-bucket83908e77-e1shfl60wttw/models/round1/<model>/{torch,fp32,int8}/`.
