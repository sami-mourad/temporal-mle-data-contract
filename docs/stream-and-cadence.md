# Inspect sink limits and historical sampling

Use the [signed-rating source](edges.md) and [UCI 270 archive](reference.md) outside the checkout. The first two commands use standard-library Python only. The cadence study needs the full Temporal package with Polars and scikit-learn on Linux or WSL2.

```bash
export PYTHONPATH=src
source_file=/path/to/soc-sign-bitcoinalpha.csv.gz
python -S -m temporal_reference.stream_probe sign "$source_file"
python -S -m temporal_reference.stream_probe gas /path/to/uci270.zip
python -m temporal_reference.cadence "$source_file"
```

## Delivery and memory

A domain adapter yields frozen `Observation` records. Call `temporal_reference.sinks.stream(contract, rows, {contract: write})` with a caller-owned callback. Registration uses the entire immutable `DomainContract`. A matching integer class from a different domain still fails. The sink handles labelled binary or multiclass observations. Ranking requires its own adapter review.

The delivery count and distinct case count each have an upper bound of 100,000 per call. A smaller `cardinality_cap` can limit the identity table. Each accepted key retains a content fingerprint. An exact replay within that call collapses. A conflict, cap overrun or failed write raises immediately. Earlier callback effects may exist after a failure. Stage the output privately and publish only after the call succeeds. The CLI uses a temporary JSONL file, flushes and hashes the output, then closes and discards it. There is no cross-run transaction guarantee.

**This is a raw ingestion stream.** The signed record includes the original rating. Its eventual label is visible. Use the [as-known snapshot](edges.md) to train a model. The gas adapter retains the 128 sensor readings and discards concentration.

| Original partition | Rows emitted | JSONL bytes | Peak traced Python bytes |
| --- | ---: | ---: | ---: |
| Bitcoin Alpha | 24,186 | 1,156,153 | 4,897,931 |
| UCI 270 | 13,910 | 17,696,203 | 2,661,055 |

One local run included decoding, identity checks, serialization, output buffering and verification. Memory grows with distinct identities. The measurement uses `tracemalloc`, which excludes native allocations and the OS page cache. Both datasets fit below the configured cap.

## Six-axis historical cadence

Build one global channel of **released** rating signs. A row's timestamp is its simulated release and its amount is one for a negative rating or zero otherwise. Predict at complete event-time groups. Each anchor reads releases in `(anchor − 8 days − 1 hour, anchor]`, so a release exactly at prediction time is eligible. Drop the initial warmup period. Preserve a one-hour base interval, a 24-hour metric window, a one-hour detection horizon and seven days of historical endpoints. Only historical sampling cadence changes.

The diagnostic compares the entire expanded and precomputed Polars outputs on 1,310 anchors at six-hour sampling. It checks null placement, absolute and relative tolerances of 1e−9 and a count z-score threshold of 0.5. A disagreement stops the comparison. Keep the expanded path for inspection. Each anchor emits one detection state. Nine had no releases over 24 hours and 1,301 had some occupied hours. Sparse occupancy alone cannot establish source completeness.

Train standardized logistic regression on 19,390 eligible pairs through 2013-08-20 04:00 UTC. The control uses the seven [pair features](edges.md). Augment with count and negative-flow z-scores, filling missing values with zero and adding missingness indicators. Coverage measures the proportion of the 3,288 development cases with both scores present. Loss uses the same 3,260 cases with labels available by 2014-07-20 04:00 UTC. There is no recalibration here. The separately calibrated feature study uses another fitting protocol.

| Kernel and grid | Historical states | Mean weighted count support | Coverage | Feature seconds | Peak RSS in KiB | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expanded 6h | 28 | 5.054 | 98.91% | 5.008 | 317,064 | 0.27048 |
| Precomputed 6h | 28 | 5.054 | 98.91% | 5.261 | 312,180 | 0.27048 |
| Precomputed 24h | 7 | 1.574 | 98.60% | 3.839 | 322,360 | 0.27122 |

The simpler control scored 0.26952, lower than either augmented model. Leave the default unchanged. The times and peak resident memory reflect one local run in fresh worker processes, with two Polars threads, single-threaded BLAS and 128 anchors per batch. The feature timer includes initial engine imports. Peak RSS covers the entire worker, including model fitting. These figures establish a reproducible procedure for this small stream. Repeat under service load before drawing a capacity conclusion.
