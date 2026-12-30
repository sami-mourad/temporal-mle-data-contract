# Temporal MLE Data Contract

Companion versions · [batchscope v0.1.0](https://github.com/sami-mourad/batchscope/tree/v0.1.0) · [mle-platform-lifelong v0.2.0](https://github.com/sami-mourad/mle-platform-lifelong/tree/v0.2.0)

[![CI](https://github.com/sami-mourad/temporal-mle-data-contract/actions/workflows/ci.yml/badge.svg)](https://github.com/sami-mourad/temporal-mle-data-contract/actions/workflows/ci.yml)

**A release-oriented temporal feature subsystem for event-anchored transaction data, delayed supervision, point-in-time training, and Feast offline/online publication.**

Version: **4.0.0**

Temporal reconstructs which facts were available at a decision time. It builds features from eligible events and admits training labels only after their disclosure. It supports SynthAML, signed ratings and other [reference adapters](docs/reference.md).

For reproducible measurements, see [full SynthAML partition profiling](docs/partition-profile.md) and the [paper and schema retrieval experiment](docs/edge-ideation.md). The companion [Lifelong stack](https://github.com/sami-mourad/mle-platform-lifelong) runs this checkout’s standalone snapshot through local object storage, scheduling and online feature checks with `make up` from its root. These paths require matching working trees.

## Which history can a model see?

| Example | Boundary under test |
| --- | --- |
| [SynthAML](docs/partition-profile.md) | The last transaction anchors each alert. A separate clock admits the label. Five-minute bins reconciled all 16,232,955 transactions in the data profile. Model fitting is a separate exercise. |
| [Bitcoin Alpha](docs/edges.md) | Simulated disclosure delays hide pending signs. [BatchScope](docs/evidence-replay.md) can audit the eligible population before Lifelong compares candidates. |
| [Gas sensor drift](docs/reference.md) | Batch order defines the next evaluation period. A reading from a later batch cannot inform the earlier fit. |
| [H&M](docs/purchase-parity.md) and [OTTO](docs/otto.md) | Purchase dates support day-level histories. Timestamped sessions support prefix features and separate click, cart and order horizons. |

**Can a paper suggest a useful feature?** The optional [retrieval-augmented generation experiment](docs/edge-ideation.md) pairs three arXiv passages with four training-field descriptions. Local Qwen2.5 0.5B selects a recipe through Ollama’s `/api/generate` endpoint. Temporal recomputes 48,372 windows for the chosen 28- and 112-day outgoing negative rates. [Lifelong tests the proposal on later ratings](https://github.com/sami-mourad/mle-platform-lifelong/blob/v0.2.0/docs/edge-ideation.md). The model receives no holdout scores or row identifiers.

**What if a writer crashes?** [Stream compaction](docs/data-integrity.md) commits events, offsets and the manifest together. Replaying the identical range can recover the existing manifest. Conflicting input forces the writer to recheck the committed offsets.

## Where the data goes

```mermaid
flowchart TD
    A[Events and corrections] --> B[Apply event and availability clocks]
    B --> C[Features at the decision time]
    C --> D[Freeze cases at training cutoff]
    D --> E[Known training outcomes]
    D --> F[Later evaluation cases and pending labels]
    E --> G[Training revision]
    E -->|Optional binary audit| H[BatchScope]
    H --> I[Temporal checks inclusion and support]
    G --> J[Lifelong · candidate eligibility]
    F --> K[Lifelong · paired evaluation]
    I --> L[Research evidence]
    M[Paper passages with offsets] --> L
```

**A new label on an evaluation case can change the comparison while leaving the training set untouched.** The [signed-rating revision](src/temporal_reference/training.py) reports a content digest over case IDs, ordered vectors and known labels under a fixed contract. The cutoff and exact training representation are recorded separately. The [Lifelong platform](https://github.com/sami-mourad/mle-platform-lifelong) owns the release clock and approval policy.

See [OTTO prefixes and action horizons](docs/otto.md) for a real session adapter. [Paper retrieval](docs/evidence-replay.md), the [Ollama comparison](docs/paper-ollama.md) and [blinded passage review](docs/paper_reviewer.md) stay at the evidence layer. No generated answer becomes a feature or training label.

## Inspect one snapshot without installing dependencies

From this checkout on Linux or WSL2, use Python 3.12 or 3.13.

```bash
PYTHONPATH=src python3 -S -m temporal_reference
```

The synthetic example admits 32 training cases and freezes 16 later cases, four with pending labels. It prints the training profile, a source-linked feature proposal and a shadow comparison. The entropy feature ties the baseline on this fixture. A proposal cannot move a release.

The [data guide](docs/reference.md) covers JSONL input, the deterministic sampler, the gas drift replay, signed ratings and session prefixes. The standalone reference uses pre-event windows. The existing SynthAML engine uses a completed segment with an inclusive terminal anchor. Both conventions are tested. See [stream integrity](docs/data-integrity.md) for offsets, retries and the optional kernel.

To follow a case through approval, serving, correction and recovery, keep [mle-platform-lifelong](https://github.com/sami-mourad/mle-platform-lifelong) beside this checkout and run

```bash
(cd ../mle-platform-lifelong && python3 -IS run_loop.py demo)
```

For the separate SDK exercise, see [candidate training](docs/policy.md). It uses simulated delays, requires a new output directory and leaves live aliases alone. To contribute, add a failing observation-time, revision or support example in `tests/test_temporal_reference*.py` and include the expected as-known rows in the PR. Keep source data and generated evidence out of Git.

## Check a real input independently

The [profile and evidence guide](docs/evidence-replay.md) explains how to reproduce two signed-edge folds against an independent oracle, run the pinned BatchScope audit, and test persistent Qdrant retrieval with exact offsets. The [purchase parity guide](docs/purchase-parity.md) covers a separate SQLite implementation. These checks need no model registry or scheduler. The companion platform's `docs/automatic-replay.md` explains the optional WSL2 service.

## Replay public ratings and measurements

The [directed-rating contract](docs/edges.md) builds seven features from previously disclosed ratings, with explicit simulated feedback latency. It includes a separate, training-only feature study and an optional Qdrant comparison. [Measure sampling and memory](docs/stream-and-cadence.md) on signed pairs and gas readings, or run [PostgreSQL and Redis recovery](docs/live-compaction.md) with disposable local containers.

With Lifelong beside this checkout, use its SDK environment to run both projects together. The full instructions are in Lifelong’s `docs/signed-rating-loop.md`. This command downloads the pinned public archive to Lifelong’s ignored data directory.

```bash
(cd ../mle-platform-lifelong && python tools/fetch_replay.py snap && python run_real.py demo)
```

## Release posture

This repository is a **bounded local reference release**. It demonstrates:

- explicit event-time and label-availability contracts;
- reproducible temporal feature computation;
- property-based and reconstruction-based validation;
- immutable anchor-grain feature snapshots;
- Feast point-in-time historical retrieval;
- Feast online materialization and entity-feature parity;
- local MLflow, BentoML, and Evidently integration boundaries;
- a documented handoff into a broader MLE platform.

It does **not** claim production throughput, distributed availability, cloud deployment, a production HTTP service, or independent streaming-feature parity. Those operational responsibilities belong to the platform repository.

---

## 1. Core temporal contract

One SynthAML `AlertID` is treated as one complete transaction segment.

```text
segment_start_timestamp = min(transaction_timestamp)
event_anchor_timestamp  = max(transaction_timestamp)
```

The source alert date is normalized as `alert_raised_timestamp`; it is not the feature anchor. A separate `label_available_timestamp` controls when the final `Reported` or `Dismissed` outcome becomes eligible for supervised learning.

```text
EVENT CLOCK                         SUPERVISION CLOCK
transactions                        source alert
      │                                   │
      ▼                                   ▼
event_anchor_timestamp              alert_raised_timestamp
      │                                   │
      ├── static features                 ▼
      ├── detection trajectory       label_available_timestamp
      └── prediction                       │
                                          ▼
                                   matured training example
```

Pending labels are never temporarily encoded as `Dismissed`.

The final approved feature snapshot has one row per:

```text
AlertID × evaluation_timestamp
```

This grain is the contract between feature computation, Feast publication, training, serving, and monitoring.

---

## 2. What the repository proves

### Temporal correctness

For anchor `T`, base width `Δ`, and bin index `k`:

```text
bin k = (T - (k+1)Δ, T - kΔ]
```

The terminal interval ends exactly at the latest transaction timestamp. Anchors are not silently snapped to wall-clock boundaries.

For horizon `H`, the expected endpoint count is `H / Δ`. Every requested metric window is evaluated at every endpoint; metric width and endpoint cadence are independent.

### Feature integrity

The project does not accept the existence of a feature column as sufficient evidence. It verifies laws such as:

```text
Σ bin_count           = raw transaction rows
Σ bin_signed_flow     = Σ Size
Σ bin_absolute_flow   = Σ |Size|
absolute_flow         ≥ |signed_flow|
endpoint rows/window  = detection_horizon / base_interval
observed intervals    ≤ possible intervals
manual rolling state  = engine rolling state
manual weighted mean  = engine weighted mean
manual weighted std   = engine weighted std
manual z-score        = engine z-score
```

Historical references distinguish:

```text
available + nondegenerate → finite standardized deviation
no support                → null mean/std/z, available=false
zero dispersion           → null z, degenerate=true
```

See [Property and Integrity Contracts](docs/PROPERTY_AND_INTEGRITY_CONTRACTS.md).

### Point-in-time publication

Polars owns feature calculation. Feast owns feature registration, historical retrieval, materialization, and online lookup.

```text
SynthAML source data
        ↓
temporal normalization and anchoring
        ↓
static, trajectory, contextual, pooled, and sequence features
        ↓
approved feature snapshot
        ↓
Feast historical retrieval
        ↓
online-store materialization
        ↓
online retrieval
        ↓
offline/online parity evidence
```

Feast does not recalculate temporal features and does not own model training or deployment.

---

## 3. Repository authority map

| Component | Authority |
|---|---|
| `PolarsTemporalDatasetPreparer` | Source normalization, channel composition, event anchors, segment selection, and complete point-in-time histories |
| `PolarsTemporalHistorySampler` | Coverage-preserving, recent-tail, deterministic-hash, and phase-balanced bounded views |
| `PolarsTransactionSegmentStaticFeatureEngine` | Whole-segment descriptive features at the event anchor |
| `PolarsDetectionTrajectoryFeatureEngine` | Anchor-relative bins, endpoint states, historical references, z-scores, momentum, and pooling |
| `PolarsTrajectoryFeatureIntegrityAuditor` | Mass, cardinality, range, and reconstruction evidence |
| `ScientificSequenceFeatureEngine` | Sample Entropy, Lomb–Scargle, optional Welch, and equal-duration historical blocks |
| `TemporalLabelAvailabilitySimulator` | Versioned simulation of unavailable SynthAML label latency |
| `HistoricalStreamReplaySimulator` | Event-time replay of historical transactions without Kafka |
| `DelayedSupervisionReplayBuilder` | Visibility and maturation of labels at the correct replay time |
| `RedisRealtimeStateStore` | Bounded recent events and monotonic latest operational state |
| `HistoricalPostgreSQLRepository` | Durable events, labels, features, predictions, manifests, and watermarks |
| `NightlyHistoricalBatchCoordinator` | Validated transactional compaction of independently advancing streams |
| `TemporalDatasetSplitter` | Half-open feature-time splits with a label-maturity cutoff |
| `FeastFeatureDefinitions` | Feast entities, data sources, feature views, and feature services |
| `FeastPointInTimeMaterializer` | Historical retrieval, materialization, push, online retrieval, and parity evidence |
| `MLflowLocalRegistryTrainer` | Bounded time-ordered training, tracking evidence, immutable candidate version, explicit label cutoff and candidate manifest |
| `BentoModelReleaseAdapter` | Immutable MLflow-version import, Bento model loading, and prediction trace |
| `DelayedSupervisionMonitoringBuilder` | Pending/mature label separation, drift evidence, and matured-performance reports |

For detailed relationships, see the [System Encyclopedia](docs/SYSTEM_ENCYCLOPEDIA.md).

---

## 4. Feature families

The final snapshot combines complementary feature families:

- **Static segment features:** counts, amounts, interarrival behavior, channel composition, and temporal coverage.
- **Detection trajectories:** anchor-relative endpoint lattices evaluated over multiple metric windows.
- **Historical contextualization:** cyclic subhour, hour, weekday, ordinal-week, week-of-year, and month coordinates with visible kernel support and moments.
- **Literal and decayed signals:** direct interval metrics plus exponential half-life companions with effective sample size.
- **Scientific sequences:** Sample Entropy, Lomb–Scargle, optional Welch, and equal-duration historical-block comparisons.

Example trajectory geometry:

```text
base interval:       5m
detection horizon:   7d
endpoints:           2,016
metric windows:      5m, 1h, 6h, 24h, 7d
state rows/channel:  2,016 × 5
```

See the [Feature Catalog](docs/FEATURE_CATALOG.md) and [Historical Periodicity Weighting](docs/HISTORICAL_PERIODICITY_WEIGHTING.md).

---

## 5. Installation

Use the committed `poetry.lock` with Python 3.13 and Poetry 2.x. Update the lock only when intentionally changing dependencies.

```bash
poetry env use python3.13
poetry check
poetry sync --all-extras
poetry run python tools/verify_demo_environment.py --profile all
```

`verify_demo_environment.py` retains its historical filename, but it verifies the local release environment.

Plain `poetry install` does not necessarily activate optional Feast, MLflow, BentoML, Evidently, Redis, PostgreSQL, validation, or notebook dependencies.

An editable pip installation is also supported:

```bash
python -m pip install -e \
  '.[notebook,validation,feast,training,serving,monitoring]'
```

See [Local Testing and Debugging](docs/LOCAL_TESTING_AND_DEBUGGING.md).

---

## 6. Reproduce the full feature pipeline

The commands below use a bounded synthetic fixture. They prove contracts and integration behavior; they are not model-quality or scalability benchmarks.

### 6.1 Generate the smoke fixture

```bash
poetry run python examples/generate_synthaml_smoke_fixture.py \
  --output-directory data/demo/smoke_source
```

### 6.2 Run the bounded end-to-end feature pipeline

```bash
poetry run python examples/synthaml_end_to_end_feature_pipeline.py \
  --alerts data/demo/smoke_source/synthetic_alerts_smoke.csv \
  --transactions data/demo/smoke_source/synthetic_transactions_smoke.csv \
  --output-directory data/demo/end_to_end \
  --reported 2 \
  --dismissed 2 \
  --minimum-transaction-count 50 \
  --minimum-pre-detection-transaction-count 10 \
  --minimum-detection-horizon-transaction-count 10 \
  --base-interval 1h \
  --detection-horizon 1d \
  --history-window 2d \
  --historical-evaluation-interval 1h \
  --sequence-interval 1h \
  --metric-window 1h
```

Principal outputs:

```text
13_final_feature_snapshot_table.parquet
14_final_feature_snapshot_integrity.parquet
14_final_feature_snapshot_integrity.preview.csv
```

### 6.3 Prove Feast historical/online parity

```bash
poetry run python examples/feast_offline_online_parity.py \
  --feature-snapshot \
    data/demo/end_to_end/13_final_feature_snapshot_table.parquet \
  --output-directory data/demo/feast_parity \
  --maximum-feature-count 12
```

Expected evidence:

```text
01_approved_feast_feature_snapshot.parquet
02_historical_point_in_time_retrieval.parquet
03_online_feature_retrieval.parquet
04_feast_offline_online_parity.parquet
04_feast_offline_online_parity.csv
```

A successful run requires every entity-feature comparison to pass.

### 6.4 Run the formal gates

```bash
poetry run python tools/run_review_gates.py --profile fast
poetry run python tools/run_review_gates.py --profile feature
poetry run python tools/run_review_gates.py --profile sdk
poetry run python tools/run_review_gates.py --profile all --full-demo
```

The `--full-demo` flag is an established command-line identifier for the bounded full-pipeline gate.

See the [Release Runbook](docs/RELEASE_RUNBOOK.md) and [Release Review Path](docs/REVIEW_PATH.md).

---

## 7. Calculation and audit journeys

### Periodicity-weighting reconstruction

```bash
poetry run python examples/periodicity_weighting_calculation_trace.py \
  --output-directory data/review/periodicity_weighting_calculation_trace
```

### Scientific known-period reconstruction

```bash
poetry run python examples/scientific_sequence_calculation_trace.py \
  --output-directory data/review/scientific_sequence_trace
```

### Four-anchor feature-flow audit

```bash
poetry run python examples/synthaml_four_anchor_feature_flow_audit.py \
  --alerts data/raw/synthetic_alerts.csv \
  --transactions data/raw/synthetic_transactions.csv \
  --output-directory data/review/four_anchor
```

The visible bounded table is a human inspection surface. Feature calculations continue to use each selected segment’s complete eligible history.

### Detailed feature-flow audit

```bash
poetry run python examples/synthaml_feature_flow_audit.py \
  --alerts data/raw/synthetic_alerts.csv \
  --transactions data/raw/synthetic_transactions.csv \
  --output-directory data/review/feature_flow
```

See the [Calculation Trace Walkthrough](docs/CALCULATION_TRACE_WALKTHROUGH.md).

---

## 8. Validation lifecycle

| Boundary | Primary authority | Examples |
|---|---|---|
| API and configuration | Pydantic | clocks, enums, probability/decision consistency, and temporal policy grids |
| Large lazy or in-memory batch | Polars | nulls, uniqueness, ranges, temporal order, and label visibility |
| Persisted batch asset | Great Expectations | checkpoint evidence and operational reports |
| Historical commit | SQL plus manifest | idempotency, uniqueness, counts, checksums, and watermarks |
| Feature calculation | Property auditor | mass conservation, row laws, direct reconstructions, and reference moments |
| Feature publication | Feast integration gates | schema, point-in-time retrieval, materialization, and offline/online parity |
| Serving state | Pydantic plus Redis monotonicity | stale-write rejection and non-regressing supervision or watermarks |

Pydantic does not instantiate one object per row of a multi-million-row source. Great Expectations does not replace mathematical feature tests. Feast does not own raw-event feature engineering.

See [Validation Lifecycle](docs/VALIDATION_LIFECYCLE.md).

---

## 9. Feast release boundary

Default Feast objects:

```text
entity:          aml_alert
join key:        AlertID
event timestamp: evaluation_timestamp
feature view:    aml_temporal_detection_features_v3_1
feature service: aml_temporal_detection_service_v3_1
```

Release flow:

```text
approved feature snapshot
        ↓
versioned Feast definitions
        ↓
point-in-time historical retrieval
        ↓
materialization into the online store
        ↓
online lookup by AlertID
        ↓
offline/online parity report
```

Labels, label-availability timestamps, raw support rows, private audit structures, and non-model metadata are excluded from the published feature schema.

The local reference uses a file offline source and SQLite online store. The broader platform can replace these with environment-specific infrastructure while retaining the same entity, timestamp, feature-service, and parity contracts.

See [Feature Repository](feature_repo/README.md) and [Redis, PostgreSQL, and Feast](docs/REDIS_POSTGRESQL_AND_FEAST.md).

---

## 10. Evidence model

Evidence is separated by responsibility.

### Examples generate inspectable artifacts

The end-to-end, Feast, calculation-trace, audit, and local integration examples produce Parquet, CSV, and JSON evidence.

### Tests establish executable acceptance

Tests verify invariants, regressions, and integration behavior. Test output may be captured for a tagged release, but ordinary test logs are not permanent source artifacts.

### Tools orchestrate and bind releases

Tools verify environments, run gate profiles, export schemas, bind a Feast source to a hash and schema version, and perform repository audits.

Generated runtime artifacts under `data/`, local Feast registries, SQLite databases, MLflow stores, BentoML stores, and notebook checkpoints are intentionally excluded from source control.

A tagged release may include a small curated evidence bundle containing:

- Git commit and environment versions;
- test result counts;
- final snapshot shape and integrity result;
- Feast comparison count and parity result;
- release-manifest and source-hash summaries;
- a bounded human-readable feature sample.

See the [Release Checklist](docs/RELEASE_CHECKLIST.md).

---

## 11. Relationship to the Lifelong MLE platform

This repository owns the independently testable data and feature subsystem.

```text
Repo 1: Temporal MLE Data Contract
  ├── source normalization
  ├── temporal and label clocks
  ├── feature computation
  ├── integrity evidence
  ├── approved feature snapshot
  └── Feast publication contract
```

The platform repository owns operational productionization.

```text
Repo 2: Lifelong MLE platform
  ├── orchestration and schedules
  ├── PostgreSQL and Redis topology
  ├── remote MLflow infrastructure
  ├── model promotion policy
  ├── BentoML HTTP serving
  ├── Evidently monitoring schedules
  ├── Docker Compose and deployment
  └── health, observability, and rollback
```

The handoff boundary is the approved anchor-grain feature snapshot and its Feast feature service.

See [LifeLong Platform Handoff](docs/LIFELONG_PLATFORM_HANDOFF.md).

---

## 12. Notebooks

Guided inspection notebooks:

- `notebooks/historical_periodicity_feature_flow_audit.ipynb`
- `notebooks/synthaml_four_anchor_feature_flow_audit.ipynb`

Notebooks are review surfaces, not calculation authorities. Long-form Parquet tables, executable examples, source modules, and property tests remain authoritative.

---

## 13. Known limitations

The bounded local release intentionally leaves several concerns to future work or to the platform repository:

- the smoke population is contract evidence, not AML model-performance evidence;
- local file and SQLite stores do not establish distributed reliability;
- alert-level serving supports alert prioritization, not pre-alert detection;
- offline/online parity proves retrieval equivalence, not independent batch-versus-streaming formula equivalence;
- model-facing feature services should use explicit versioned feature lists rather than broad development catalogs;
- full SynthAML performance and memory behavior require separately recorded execution evidence.

These are explicit release boundaries rather than hidden caveats behind “production-ready” language.

---

## 14. Documentation path

Recommended reading order:

1. [Repository Walkthrough](docs/REPOSITORY_WALKTHROUGH.md)
2. [System Encyclopedia](docs/SYSTEM_ENCYCLOPEDIA.md)
3. [Property and Integrity Contracts](docs/PROPERTY_AND_INTEGRITY_CONTRACTS.md)
4. [Release Runbook](docs/RELEASE_RUNBOOK.md)
5. [LifeLong Platform Handoff](docs/LIFELONG_PLATFORM_HANDOFF.md)

Additional references:

- [Authority Map](docs/AUTHORITY_MAP.md)
- [Feature Catalog](docs/FEATURE_CATALOG.md)
- [Delayed Supervision](docs/DELAYED_SUPERVISION.md)
- [Evolution and Migration](docs/EVOLUTION_AND_MIGRATION.md)
- [Operations Runbook](docs/OPERATIONS_RUNBOOK.md)

---

## 15. Growth rule

Every new source, class, feature, or persisted asset must declare:

- row grain;
- governing clock;
- system authority;
- information boundary;
- exact, approximate, and null semantics;
- integrity properties;
- validation stage;
- persistence stage;
- schema-version impact;
- calculation trace.

This is how the repository can grow as a durable MLE asset without becoming an unstructured collection of implementations.

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
