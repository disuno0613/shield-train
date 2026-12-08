# Round 1: BiLSTM, BiGRU and ID-CNN CRF taggers

fp32 ONNX, p95 for 128 pre-tokens at 4 threads. One seed, default hyperparameters.

| Model | Cyrillic F1 | Pipeline F1 | p95 ms | Size MB fp32 / int8 | Epochs run | Training time |
|---|---|---|---|---|---|---|
| XLM-R (softmax) | 0.952 | 0.974 | 97.7 | 1059 / 265 | | |
| MiniLM (softmax) | 0.944 | 0.969 | 33.9 | 449 / 113 | | |
| BiGRU-CRF + char-BiLSTM | 0.888 | 0.958 | 4.2 | 40 / 11 | 16 | 1.3 h |
| BiLSTM-CRF + char-CNN | 0.888 | 0.943 | 5.9 | 42 / 10 | 11 | 0.7 h |
| CRFsuite | 0.826 | 0.939 | 2.9 (1 thread) | 24 | | |
| ID-CNN-CRF (diverged, see below) | 0.815 | 0.927 | 6.4 | 42 / 13 | 13 | 0.7 h |

## Reading the numbers

- **BiGRU-CRF is on the Pareto front:** about 8 times faster than MiniLM fp32 (4.2 ms against 33.9 ms), for 0.056 less Cyrillic F1.
- **int8 costs almost nothing** (at most 0.001 Cyrillic F1) and makes the files 3 to 4 times smaller.
- **Weakest labels are the same for BiLSTM and BiGRU:** PROJECT (about 0.48) and PERSON (about 0.70).
- **False positives are higher than the transformers':** about 7 per 1k against 2 to 5.

## ID-CNN diverged

Training loss became NaN in epoch 9 and stayed NaN; dev F1 dropped to 0. The published model is the epoch-8 best (dev micro F1 0.827), which was still improving. Its numbers are a lower bound and should not be used to compare architectures until it is retrained. The cause has not been investigated.

## Jobs

Training in `ap-northeast-2`, benchmarks in `eu-central-1`, image tag `5ff009134c37`. Job names are in `data/sweeps/rnn-seoul.json`.

BiLSTM and BiGRU are grouped under `s3://qshieldstack-bucket83908e77-e1shfl60wttw/models/round1/<model>/{torch,fp32,int8}/`. ID-CNN is not grouped.
