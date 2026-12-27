# [4.0.0]

Build training snapshots using event and label availability times. The training API now requires a maturity cutoff and no longer accepts alias arguments. See [migration instructions](docs/policy.md).

# 3.1.1 — Demo-sleek source polish

* Added release-specific Feast configuration and source-hash verification.
* Removed import-time relative-Parquet schema discovery from the checked-in Feast repository.
* Corrected event-anchor-relative coarsening in the scientific sequence engine.
* Added a two-hour known-period scientific trace and five focused scientific tests.
* Added three Feast release-contract tests and an optional-SDK environment doctor.
* Fixed the BentoML integration fixture's undefined interarrival variable.
* Added explicit insufficient-class-support monitoring evidence.
* Simplified the release tree by removing obsolete copies, caches, and generated outputs.

# Changelog

## 3.1.0

### Correctness and preparation

- Corrected transaction-level effective-sample-size integrity bounds to compare
  with transaction count rather than time-bin count.
- Removed the constant `seconds_since_last_transaction_at_event_anchor` feature;
  retained the informative previous-to-terminal transaction gap.
- Canonicalized case/verb variants of SynthAML outcomes to `Reported` and
  `Dismissed`.
- Added pre-detection and detection-horizon support floors to development entity
  selection.
- Added `PolarsTemporalHistorySampler` with exact coverage-preserving,
  recent-tail, deterministic-hash, and phase-balanced inspection policies.
- Reworked the four-anchor example and notebook to materialize complete selected
  histories once and to use the 100-row table only for inspection.
- Added first/last, containment, quota, and aggregate-mass sampling tests.

### Feature-store and model-lifecycle slices

- Added executable Feast registry application, point-in-time retrieval,
  materialization, online retrieval, and offline/online parity evidence.
- Versioned Feast objects as `aml_temporal_detection_*_v3_1`.
- Added a bounded MLflow tracking/registry adapter with a time-ordered holdout,
  model signature, dataset manifest, aliases, and immutable release manifest.
- Added immutable MLflow-to-BentoML model-store import and prediction-trace
  contracts.
- Added delayed-supervision monitoring and Evidently feature-drift plus
  matured-label performance reports.
- Added one complete local Feast → MLflow → BentoML → Evidently demo.

### Packaging and documentation

- Updated Python 3.13 / Poetry 2.3 dependency groups and optional extras.
- Added a previous-engine reconciliation and development-sampling guide.
- Added a contract-first handoff guide for the lifelong platform scaffold.
- Replaced outdated validation claims with executed Python 3.13 evidence.

## 3.0.0

- Anchor-relative right-closed base intervals.
- Explicit calculation-policy Pydantic contracts.
- Effective-support weighted decay variance and ESS.
- Historical availability/degeneracy flags and null standardized deviations.
- Reconstructible weighted second moments.
- Property/integrity auditor and thematic test suites.
- Full-history four-anchor audit and end-to-end feature-materialization demo.
- Monotonic Redis supervision/watermarks/latest-state guards.
- Four-stream validated nightly compaction and manifests.
- Feast v3 publication names and boundary documentation.
- Encyclopedic system, feature, property, provenance, review, and demo docs.
- “Circuit” renamed to calculation trace / feature-flow audit.
