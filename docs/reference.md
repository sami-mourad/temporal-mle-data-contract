# Verify one temporal snapshot

Use Python 3.12 or 3.13 from the repository root. The command reads a synthetic stream, validates it, and prints a snapshot receipt and a small feature experiment. It uses only the standard library. The normal Temporal package and its optional integrations stay separate.

```bash
PYTHONPATH=src python -S -m temporal_reference
PYTHONPATH=src python -S -m unittest discover -s tests -p 'test_temporal_reference*.py'
```

Expect 32 eligible training cases, 16 evaluation cases and four pending outcomes. The artificial signal perfectly separates the two classes. Use this example to inspect the mechanics of the handoff. For predictive comparisons on real observations see the separate gas experiment below.

## Bring a bounded partition

```bash
scratch=$(mktemp -d)
PYTHONPATH=src python -S -m temporal_reference --write-fixture "$scratch/source.jsonl"
PYTHONPATH=src python -S -m temporal_reference --source "$scratch/source.jsonl" --json > "$scratch/snapshot.json"
```

The fixture writer creates a new file exclusively. The full JSON includes cases and later feedback, so keep that output local. For a Python handoff use `from temporal_reference import load_snapshot` and call `load_snapshot(path)` with the raw JSONL file. Pass only the `train` partition and ordered feature names to a trainer.

| Kind | Required fields besides `kind` |
| --- | --- |
| First line, `header` | `schema` set to `binary-alert/v1`, `history_start`, `train_cutoff`, `evaluation_cutoff` |
| `case` | Stable string `case_id`, string `entity`, `prediction_time` |
| `event` | Stable string `event_id`, `entity`, positive integer `revision`, `event_time`, `observed_time`, integer `signal` in {0,1}, boolean `cancelled` |
| `label` | `case_id`, positive integer `revision`, binary integer `label`, `label_time` |

All clocks use whole seconds with a UTC offset, for example `2026-01-01T05:07:00Z`. An optional string `attempt` identifies a delivery. Replays with identical logical contents collapse. Equal revisions with different content, orphan references, unknown fields, missing support and malformed readings fail the partition. Provide an explicit case roster, complete through the declared evaluation cutoff. The reference caps a run at 100,000 records, 16,384 characters per line and two million case-to-event comparisons. It materializes the partition for inspection.

At prediction time `t`, resolve the largest revision observed by `t` for each event, remove cancellations, then include events in `[t - 1 hour, t)`. Tied readings each count once. A correction moving a reading outside the window supersedes the old version. Require the full hour of declared history and at least one reading. The two features are the binary share and reading count. History coverage is a source assertion. A missing feed can still invalidate it.

Training uses predictions through the training cutoff with labels available by that cutoff. A pending training case is counted and omitted. Evaluation uses subsequent predictions through the evaluation cutoff and retains unresolved cases. Each label carries its known revision, with zero for pending. Later evaluation feedback travels separately in `outcomes`. It must advance one revision at a time with strictly increasing label times for each case. The source digest covers normalized records visible at their respective cuts. The input digest covers canonical sorted, compact JSON except `input_digest` and `outcomes`. The digest identifies the payload. Authorization must come from a trusted caller.

`sampled_rows(snapshot, keep=0.25)` offers a separate deterministic training sampler with inverse-probability weights. The audit always precedes sampling. The release demonstration uses every training case. Its chronological split allows entities to occur in both periods.

## Inspect the cited transform

The training profile reports support, category counts, missingness, units, clock resolution, observed gaps, available history and dense numeric payload size. Repeated events count once per eligible training window. The profile contains no raw records, identifiers or outcomes.

The local `EvidenceIndex` retrieves exact lines with inverse-document-frequency weights or keyword overlap. A document needs a declared allowed license and a revision. Each index keeps only the newest revision and records a digest per source. Preserve the earlier index to replay older citations. Offsets count Unicode characters from zero with an exclusive end. The two bundled notes are local examples. License declarations require review before adding external material.

Only one reviewed statement maps to a hand-written binary entropy transform. Missing fields, changed units, future access, insufficient support and excessive cost cause rejection or abstention. Arbitrary text cannot execute. The retrieval checks use two queries and supply no evidence about general paper extraction. There is no hosted retriever, external model, embedding provider or release permission.

`shadow_evaluation(snapshot)` fits one Laplace-smoothed estimator per arm. The baseline groups by signal share ≥ 0.5. The schema-only arm adds a count ≥ 2 flag. The cited arm adds an entropy > 0 flag. All three score the same resolved evaluation rows, excluding later feedback. On the fixture, each window is homogeneous, so the entropy feature provides **no gain**. Selective missingness can bias these metrics. The shadow report has no promotion authority.

## Research replay on UCI 270

Acquire the original ZIP separately from [UCI Gas Sensor Array Drift at Different Concentrations](https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+dataset+at+different+concentrations). Keep the data outside the checkout and use it for research. See the usage and attribution text on the source page. The command checks the original archive digest, reads the ten files in numeric order without extracting them, and emits aggregate JSON.

```bash
PYTHONPATH=src python -S -m temporal_reference.gas /path/to/uci270.zip
```

The model receives 128 sensor values. Concentration is validated and discarded. A deterministic first-batch split retains 80 readings to assess retention and fits on 365. For each following batch, compare frozen standardized centroids, temperature recalibration of the frozen model and refitting on all earlier training batches. Centroid logits are negative half mean squared standardized distance up to a shared additive constant. The temperature grid uses cumulative log loss on completed batches after batch one. Batch two starts at temperature one. Labels become available only after scoring the entire batch. A mean shift exceeding one initial standard deviation in at least 10% of features flags investigation.

| Pooled batches 2–10, 13,465 measurements | Accuracy | Log loss in nats | Brier | ECE |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 0.379 | 1.642 | 0.777 | 0.154 |
| Recalibrate | 0.379 | 1.598 | 0.747 | 0.093 |
| Refit | 0.473 | 1.639 | 0.777 | 0.249 |

Brier sums squared errors across all six classes per reading before averaging. ECE weights absolute confidence-to-accuracy gaps by support in ten equal-width bins. The refit gained accuracy but increased calibration error and reduced final retained accuracy from 0.675 to 0.563. This is one ordered replay without uncertainty estimates. Absent classes are recorded with zero support. No deployment, inferred label delays, fault injections or credit spending occur.

Dataset credit goes to A. Vergara, [Gas Sensor Array Drift at Different Concentrations](https://doi.org/10.24432/C5MK6M). The source requests citation of Vergara et al., *Chemical gas sensor drift compensation using classifier ensembles*, and Rodríguez-Luján et al., *On the calibration of sensor arrays for pattern recognition using the minimal number of experiments*.

## Signed ratings and session ranking

For a separate entity-holdout conformance check, use the [SNAP Bitcoin Alpha CSV](https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html).

```bash
PYTHONPATH=src python -S -m temporal_reference.sign /path/to/soc-sign-bitcoinalpha.csv.gz
```

The signed graph audit assumes event, observation and label times coincide. Rating < 0 is class one. The source entity determines the split. Targets and times can overlap. On the original data the audit admits 24,186 pairs with 1,536 negative ratings and keeps 5,892 training, 2,390 validation and 2,197 test examples. Replaying identical pairs is harmless. A conflicting rating or timestamp for one pair stops the audit. These counts measure adapter conformance only. Dataset references are Kumar et al., *Edge Weight Prediction in Weighted Signed Networks* (ICDM 2016), and Kumar et al., *REV2, Fraudulent User Prediction in Rating Platforms* (WSDM 2018).

`temporal_reference.domains` defines distinct versioned contracts for alerts, signs, gas measurements and session prefixes. The [OTTO-format](https://github.com/otto-de/recsys-dataset) adapter `split_session` separates strictly earlier observations from future action targets. A version-bound `Catalog` supports training-only negatives and per-session, per-action recall at K with cold targets retained in the denominator. Checks use synthetic records and a supplied ranking. Live retrieval, serving parity and load testing are outside this adapter.
