# v4.0.0 • As-known snapshots and guarded publication

Signed ratings now expose a [training revision](src/temporal_reference/training.py). The [BatchScope adapter](docs/evidence-replay.md) verifies source eligibility and labels before audit. Paper evaluation checks citation locations, including repeated text.

Added [OTTO prefix snapshots](docs/otto.md), [blinded evidence review](docs/paper_reviewer.md) and a [paired offline Ollama diagnostic](docs/paper-ollama.md). All are opt-in. The deployment boundary remains in Lifelong.

Added independent signed-rating and purchase parity checks, a pinned BatchScope bridge, licensed paper retrieval and an optional offline QA experiment. See [reproduction and limitations](docs/evidence-replay.md). The compaction tool can bind all four streams to a verified Lifelong observation log using `--replay`. The standalone reference retains its existing imports.

Added [signed-edge replay](docs/edges.md), day-level purchase features, bounded streaming sinks, a cadence study and disposable PostgreSQL and Redis compaction tests.

A [standalone JSONL reference](docs/reference.md) now works without extras. SQL compaction checks all expected offsets and binds stream payloads. Read [data integrity](docs/data-integrity.md) before upgrading writers. [MLflow registration](docs/policy.md) requires a maturity cutoff and no longer accepts alias parameters. Match these changes with the companion platform before upgrading cross-repository workflows.

# v3.1.1 — Temporal MLE Data Contract

This release publishes a bounded local reference implementation of the
temporal data and feature boundary for delayed-supervision transaction-risk
workloads.

The repository transforms SynthAML alert and transaction histories into
immutable, point-in-time-correct feature snapshots and validates their
publication through Feast historical and online retrieval.

## What this release establishes

- event-anchored transaction histories whose terminal boundary is the latest
  transaction timestamp;
- explicit separation of event time, alert time, evaluation time, and
  label-availability time;
- static, rolling, historical-context, pooled-trajectory, and scientific
  sequence feature families;
- immutable `AlertID × evaluation_timestamp` feature snapshots;
- mass-conservation, endpoint-cardinality, rolling-state, weighted-moment,
  and standardized-deviation reconstruction checks;
- delayed-supervision eligibility in which pending labels are never
  temporarily treated as negative outcomes;
- versioned Feast entities, feature views, feature services, and
  release-source contracts;
- point-in-time historical retrieval, online materialization, and
  entity-feature parity;
- bounded local MLflow, BentoML, and Evidently handoff boundaries;
- a versioned, executable handoff into the companion
  `mle-platform-lifelong` repository.

## v3.1.1 release improvements

- Added release-specific Feast configuration and source-hash verification.
- Removed import-time relative-Parquet schema discovery from the checked-in
  Feast repository.
- Bound Feast retrieval to the exact registered model feature list.
- Added a negative-control parity test so deliberately changed values must
  fail comparison.
- Added exact Feast-feature versus MLflow-training-feature contract checks.
- Corrected event-anchor-relative coarsening in the scientific sequence
  engine.
- Added a two-hour known-period scientific calculation trace and focused
  scientific tests.
- Added Feast release-contract tests and an optional-SDK environment doctor.
- Corrected the BentoML integration fixture.
- Added explicit insufficient-class-support monitoring evidence.
- Simplified the public source tree by removing obsolete copies, caches,
  generated outputs, and package-boundary ambiguity.

## Release evidence

The attached release-evidence archive records:

- the final Git commit and environment versions;
- final snapshot shape and integrity status;
- exact model-feature contract ordering;
- Feast historical and online comparison counts;
- zero failed parity comparisons;
- model release and source-hash summaries; and
- a bounded human-readable feature sample.

Generated runtime stores, raw logs, local registries, and large intermediate
datasets remain outside source control.

## Explicit non-claims

This release does not claim production-scale throughput, distributed
availability, cloud deployment, high-concurrency online serving, independent
streaming-feature calculation parity, or production model quality.

Those operational responsibilities belong to the companion MLE platform or
to later scale-specific validation.
