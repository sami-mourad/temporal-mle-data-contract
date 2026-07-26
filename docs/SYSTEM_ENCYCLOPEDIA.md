# Temporal MLE System Encyclopedia

This document is the semantic index for the repository. A term is accepted only
when its **authority**, **table grain**, **clock**, **upstream source**, and
**downstream use** are explicit.

## 1. The four clocks

### `transaction_timestamp`
Event time of one transaction. It is source evidence and is immutable after
normalization, except for an auditable source correction.

### `event_anchor_timestamp`
The maximum transaction timestamp in one complete transaction segment. It is
derived from events, not copied from an alert date. All terminal static features
and the final detection trajectory are anchored here.

### `evaluation_timestamp` / `state_timestamp`
A point at which the system asks, “what was observable now?” In the trajectory
engine, `state_timestamp` is the columnar name of an evaluation endpoint. It is
never later than the event anchor for offline reconstruction.

### `label_available_timestamp`
The time at which the final target becomes usable by supervised learning. It is
separate from event time and alert time. Before it, supervision is `pending`.

### `alert_raised_timestamp`
The institutional alert-generation time. In SynthAML this is the normalized
`Date`. It can lag the last transaction and is not the feature anchor or the
label-availability time.

## 2. Core identities and grains

### Transaction event
Grain: `entity × transaction_timestamp × transaction_id` where an event ID is
available. Carries amount and channel.

### Transaction segment
Grain: one row per `AlertID` in the SynthAML reference. It is an arbitrary-length
ordered event sequence with one derived event anchor.

### Base interval
A right-closed, anchor-relative interval of width Δ:

`(T-(k+1)Δ, T-kΔ]`, where `T` is the event anchor.

The terminal bin `k=0` ends exactly at the anchor. This is stronger than a
wall-clock bin because an anchor at 12:03 is not silently snapped to 12:05.

### Detection endpoint lattice
Grain: `entity × channel × evaluation endpoint`. For horizon H and base interval
Δ, the expected endpoint mass is exactly `H / Δ`. A seven-day horizon at five
minutes has 2,016 endpoints.

### Metric window
A trailing duration summarized at every endpoint. Metric width and endpoint
cadence are independent: 5m, 1h, 6h, 24h, and 7d windows may all be evaluated at
every five-minute endpoint.

### Detection state
Grain: `entity × channel × state_timestamp × metric_window`. It contains literal
and decayed metrics observable at that endpoint.

### Historical state
The same metric definition evaluated before the detection horizon. Equal-width
states are compared: a detection 1h count is referenced to historical 1h counts,
not historical daily counts.

### Historical reference window
A named eligible region such as 90d, 180d, or all available pre-detection
history. It controls historical recency independently from calendar weighting.

### Calendar periodicity coordinate
An independent cyclic decomposition of a timestamp:

- subhour slot;
- hour of day;
- weekday;
- ordinal week of month;
- ISO week of year;
- month of year.

The ordinal week of month is a billing-cycle coordinate, not an ISO standard.

### Periodicity component authority
The normalized importance assigned to an entire coordinate family. It answers
how much hour, weekday, billing week, season, and so on influence the baseline.

### Periodicity bandwidth
The Gaussian smoothness inside one coordinate family. It does not represent
recency decay. A wider bandwidth makes neighboring calendar values more alike.

### Decay half-life
The recency parameter inside a metric window. At one half-life, a historical bin
inside that trailing window has weight 0.5. Literal, fast-decayed, and
slow-decayed features are separate estimands.

### Historical weighted support mass
The total effective observation weight contributing to one historical metric.
A reference with no support is unavailable; a reference with zero weighted
standard deviation is degenerate. Neither should produce an explosive z-score.

### Standardized deviation
`(current - weighted historical mean) / weighted historical standard deviation`.
It is null when the current value, mean, or nondegenerate standard deviation is
unavailable.

### Calculation trace
A bounded executable path that exposes every intermediate table required to
reconstruct a final feature. This replaces the ambiguous term “circuit.”

### Feature-flow audit
A calculation trace applied to realistic selected histories, with full
calculation data separated from a small human-visible evidence sample.

## 3. Static, trajectory, and scientific feature families

### Static transaction-segment feature
One descriptor of the complete segment at the event anchor: support duration,
counts, amount distribution, IAT distribution, activity density, and channel
diversity.

### Detection-trajectory feature
A local state evaluated repeatedly over the final detection horizon. It retains
change timing and can later be pooled.

### Pooled trajectory feature
An anchor-level summary of an endpoint sequence: last, mean, standard deviation,
minimum, maximum, p95, mean absolute value, slope, first differences, threshold
counts, and crossing times.

### Scientific sequence feature
A bounded array calculation after Polars compression: Sample Entropy,
Lomb–Scargle, and optionally Welch spectral summaries. Detection blocks are
compared only with equal-duration historical blocks at equal cadence.

## 4. Supervision vocabulary

### Pending
The final outcome is not yet available to training. Pending is not Dismissed.

### Observed
A label event has arrived and may be joined to its original prediction-time
feature snapshot.

### Matured training example
A point-in-time feature/prediction record whose label became available by the
training cutoff. The feature clock remains the original evaluation time; the
label clock records later availability.

## 5. Storage authorities

### PostgreSQL historical authority
Durable event, segment, feature, prediction, label, manifest, watermark, and
zone records. It is the source for reproducible training and audits.

### Redis operational state
Bounded recent events, latest feature/prediction state, per-entity watermarks,
zone assignments, and pending/observed supervision metadata. It is not the
long-term training authority.

### Feast feature publication boundary
Registers already validated feature tables, performs point-in-time retrieval,
and materializes approved recent values online. Feast does not own raw-event
transformation or delayed-label semantics.

### DVC release authority
Versions immutable or reproducible quarterly artifacts, manifests, validation
evidence, and matured training tables. It does not version a live Redis cache.

## 6. Validation authorities

- **Pydantic:** bounded records, API payloads, commands, and configuration.
- **Polars:** large-batch relational, temporal, numerical, and uniqueness laws.
- **Great Expectations:** persisted asset/checkpoint evidence and operational
  reporting.
- **SQL constraints/manifests:** durable uniqueness, referential integrity,
  idempotency, and committed watermarks.
- **Feast smoke tests:** entity/timestamp/schema compatibility and offline/online
  retrieval agreement.
- **Property auditor:** mathematical conservation, cardinality, range,
  reconstruction, and relationship laws for features.

## 7. Extension rule

A new class or feature must declare:

1. the input grain;
2. the output grain;
3. the authoritative clock;
4. information allowed at computation time;
5. exact/null/approximate semantics;
6. mass, range, and relationship invariants;
7. validation stage;
8. persistence boundary;
9. feature-schema version impact;
10. a calculation trace or known-answer test.
