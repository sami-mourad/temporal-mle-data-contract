# Negative ratings before feedback

Run from the Temporal repository root with the original [SNAP Bitcoin Alpha CSV](https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html) outside the checkout. The receipt contains aggregate counts and digests. The loader checks the SHA-256 of the uncompressed CSV, `1b2a970f327d0ceba0c57bd5919670257cbe4cc0704e2ddac09abc4b08e2ca4d`. A repacked gzip of the same bytes works.

```bash
export PYTHONPATH=src
source_file=/path/to/soc-sign-bitcoinalpha.csv.gz
python -S -m temporal_reference.edges "$source_file"
python -S -m unittest discover -s tests -p 'test_temporal_reference_edge*.py'
```

Use `temporal_reference.edges.load_edges(path)` for plain Python rows. Only the ordered numeric `vector` goes into the model. The fixed default training cut is 2014-07-20 04:00 UTC. The evaluation cut is 2016-01-22 05:00 UTC. Expect 22,738 mature training examples, 28 withheld training labels and 1,420 evaluation pairs including three pending cases. Keep the later `outcomes` separate from the learner. To inspect a small fixture, call `build_edges(lines, train_cutoff=..., evaluation_cutoff=...)` with integer UTC seconds. Inputs are bounded to 100,000 CSV rows and 256 characters per row.

The task predicts whether a disclosed directed pair will have a rating below zero. It assumes that the pair is known when the rating event occurs. The file supplies no independent clocks for pair disclosure and outcome availability. We **simulate** a delay of one to seven days from a stable hash of the pair alone. This permits a delayed-feedback exercise. Link formation, fraud and natural feedback latency are outside the task. The earlier [entity-holdout audit](reference.md) has a different clock and split.

All predictions in a timestamp group read the same history. A prior sign enters history only when its simulated release time is at or before the current timestamp. Earlier evaluation outcomes may therefore inform later features as they mature. A repeated identical directed pair collapses and a conflict within the cohort fails. The source digest binds the ordered cohort with signs still pending at the evaluation cutoff redacted. The snapshot input digest excludes later feedback. The file checksum covers the complete source and belongs in the receipt.

For the global rate use `(negative + 1) / (known + 2)`. For source outgoing and target incoming rates use `(negative + 4 × global_rate) / (known + 4)`. Both counts use released ratings only. Add `log1p` of both supports and two flags identifying a known reverse rating and a negative reverse rating. Pair IDs, times and raw ratings stay outside the vector. A separate row-wise oracle checks all vectors, clocks, missing labels and outcomes on 240 shuffled pairs.

## Bounded development study

With scikit-learn installed, run the first command. The second command uses the optional Qdrant client in local in-memory mode. It makes no external model calls. For an isolated installation on Python 3.13, create a virtual environment and install `scikit-learn==1.9.0` and `qdrant-client==1.21.0` there. Neither package is required for the receipt.

```bash
python -m temporal_reference.edge_study "$source_file"
python -m temporal_reference.edge_study "$source_file" --qdrant
```

The study fits on the first 55% of complete timestamp groups. The next 5% supplies a chronological calibration set. We withhold 77 fit and 65 calibration labels that missed their respective cutoffs, leaving 18,135 fit and 1,201 calibration cases. All learners freeze at 2013-08-20 04:00 UTC. Four successive development blocks stop on 2014-07-20 04:00 UTC. The last 20% of timestamps supply no study observations, profiles or metrics. The pinned file checksum still covers the whole file.

For each arm run three predefined seeds (7, 31, 101). Fit a standard scaler on training vectors, use 20 passes of averaged stochastic gradient logistic regression, then fit a sigmoid to the scores on the separate calibration partition. Keep all results. No tuning follows the block comparisons. Each extra-feature arm adds one scalar to the seven support features. A random control draws once per seed from squared source or target rate, their product, or either binary entropy. The study has no promotion authority.

| Arm | Log loss in nats | Brier |
| --- | ---: | ---: |
| Smoothed rates and reverse flags | 0.28200 | 0.07867 |
| Add explicit source and target support | 0.27245 | 0.07612 |
| Schema-only control with source entropy | 0.27156 | 0.07641 |
| Random extra feature | 0.27197 | 0.07611 |
| Profile-gated target entropy | 0.27375 | 0.07654 |

The table averages paired losses across seeds on the 3,260 cases resolved by review. Predictions cover all 3,288 cases. The report also measures loss using only labels available at each block end. Explicit support improved log loss across all four blocks. The pooled difference was −0.00955 with a paired weekly 95% bootstrap interval of [−0.01567, −0.00420]. The cited entropy feature worsened loss against support alone by 0.00129 [−0.00181, 0.00419]. **Keep the simpler support control.** The bootstrap resamples 48 occupied UTC weeks with replacement 500 times, conditioning on fitted models. Shared entities, dependence across weeks and the single graph limit generalization. These results do not establish independent replications, continual refit benefit or a production threshold.

## Where the feature came from

The six original Apache-2.0 [method notes](../src/temporal_reference/edge_methods.py) include this entire source span from `incoming` revision 2, characters [0, 150).

> Target sign uncertainty uses entropy_bits(target_negative_rate) in bits. Use only feedback released by prediction time and smooth unsupported targets.

The manifest pins each note and the exact offsets. Qdrant uses cosine similarity over a local TF-IDF encoding and records the encoder version and vocabulary/weight digest. The default index uses line-level inverse document frequency. On eight hand-written probes, keyword overlap, weighted retrieval and Qdrant each found the intended source on six queries at both rank one and rank three. Two paraphrases missed. The closed verifier recognized the single approved span and declined five others. Stale spans, instructions grafted onto notes, arbitrary formulas, future access and insufficient target support fail the checks.

Only the aggregate fit profile may authorize the proposed transform. Require at least seven days of history, two distinct smoothed rates and prior target observations on at least half the eligible rows. Extra cost is one binary entropy per pair, stored as one float64. All control formulas are explicit in the experiment. This is a bounded feature comparison and a local citation check. It supplies no evidence of research-paper extraction quality, architecture search, a hosted vector store or LLM safety.

Dataset credit goes to Kumar et al., *Edge Weight Prediction in Weighted Signed Networks* (ICDM 2016), and *REV2, Fraudulent User Prediction in Rating Platforms* (WSDM 2018). Keep source data and case-level receipts local.
