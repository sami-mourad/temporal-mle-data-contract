# Property and Integrity Contracts

Examples prove selected outcomes. Properties prove relationships that must hold
for every admissible dataset. This repository treats both as required evidence.

## 1. Source and bin conservation

For every entity/channel partition:

- `Σ base_interval_transaction_count = source transaction rows`;
- `Σ base_interval_transaction_amount_flow = Σ Size`;
- `Σ base_interval_absolute_transaction_amount_flow = Σ |Size|`;
- absolute flow is never less than the absolute signed flow;
- base-interval IAT count is at most transaction count minus one.

## 2. Anchor-relative interval integrity

For base interval Δ and anchor T:

- bin `k` is `(T-(k+1)Δ, T-kΔ]`;
- a transaction exactly at T belongs to bin 0;
- every emitted bin right edge is no later than T;
- the terminal bin right edge equals T when it contains a terminal event;
- no post-anchor event enters any feature.

## 3. Endpoint cardinality

For horizon H divisible by Δ:

- expected endpoints per entity/channel/window = `H/Δ`;
- endpoint indices are exactly `1..H/Δ`;
- endpoint timestamps are unique;
- the last endpoint equals the anchor;
- all metric windows share the same endpoint lattice.

## 4. Rolling-state domains and relations

- counts and observed interval counts are nonnegative;
- observed interval count ≤ possible interval count;
- amount standard deviation and IAT standard deviation are nonnegative or null;
- means/medians/stds are null when their observation population is absent;
- transaction-level decayed effective sample size lies in `[0, transaction_count]`;
- interarrival-level decayed effective sample size lies in `[0, interarrival_count]`;
- direct raw-event filtering of `(t-window, t]` reconstructs literal count,
  flow, absolute flow, mean, and standard deviation.

## 5. Decay properties

For `w(a)=2^(-a/h)`:

- `w(0)=1`;
- `w(h)=0.5`;
- weights are positive and monotone decreasing with age;
- an infinite-half-life limit approaches the literal state;
- fast and slow profiles remain separately named and are compared with matching
  historical feature definitions.

## 6. Periodicity kernel properties

For a cyclic coordinate with period P:

- kernel cardinality is `P²`;
- values span `0..P-1` on both axes;
- circular distance is symmetric and at most `floor(P/2)`;
- every detection-coordinate probability row sums to one;
- component contribution rows sum to component authority;
- advancing a detection coordinate rotates the wrapped kernel row;
- active component authorities normalize to one.

## 7. Historical moment reconstruction

The diagnostic trace must reconstruct production output:

- `S_w = Σ w`;
- `S_wx = Σ wx`;
- `S_wx2 = Σ wx²`;
- `mean = S_wx/S_w`;
- `variance = max(0, S_wx2/S_w - mean²)`;
- `std = sqrt(variance)`;
- `z = (current-mean)/std` when std is materially positive.

No support yields null mean/std/z and `is_available=false`. Zero dispersion yields
null z and `is_degenerate=true`.

## 8. Pooling properties

- pooled row grain is entity/channel/metric-window;
- last equals the terminal endpoint value;
- minimum ≤ mean ≤ maximum for finite values;
- p95 lies between minimum and maximum;
- threshold count is between zero and endpoint count;
- threshold fraction equals count divided by valid endpoint count;
- crossing timestamps, if present, lie inside the detection horizon.

## 9. Static-feature properties

- segment start ≤ previous terminal transaction ≤ event anchor;
- the event anchor equals the maximum eligible transaction timestamp;
- `seconds_since_previous_transaction_at_event_anchor` equals the final event gap
  when at least two transactions exist and is null otherwise;
- transaction count ≥ active interval count only when at least one event occupies
  each active interval; active intervals never exceed transactions;
- amount IQR and standard deviations are nonnegative;
- transaction frequency equals count divided by the documented support duration.

## 10. Delayed-supervision and serving properties

- pending rows expose no target;
- observed rows require a label-availability timestamp;
- appending later transactions cannot regress observed supervision to pending;
- event-time, feature-time, and prediction-time watermarks are monotonic;
- stale feature/prediction writes cannot replace newer online state by default;
- nightly stream watermarks advance only after the complete historical commit;
- each Redis stream advances independently.

## 11. Feature-store properties

- one entity/evaluation timestamp identifies one feature snapshot;
- point-in-time retrieval never returns a future feature row;
- online latest values equal the most recent offline eligible values after
  materialization;
- schema version, service name, and feature vocabulary are immutable for one
  published contract.


## 12. Development-sampling properties

- selected entity counts equal requested label targets when enough eligible
  entities exist;
- complete selected history contains every point-in-time-correct row for every
  selected entity;
- every inspection row is contained in complete selected history;
- exact rank-spaced quotas are met whenever partition support is sufficient;
- coverage-preserving samples retain first and last rows when quota ≥ 2;
- recent-tail samples retain the latest source timestamp;
- deterministic-hash samples are identical for the same seed and identity
  columns;
- the default four-entity inspection table has 40 historical + 60 detection =
  100 rows; and
- inspection samples never become implicit feature-calculation populations.

## 13. Registry, serving, and monitoring properties

- the logged feature list equals the release manifest feature list;
- the registered model version is immutable and aliases resolve to an explicit
  version;
- BentoML imports the manifest's immutable MLflow model URI, not a mutable
  `latest` path;
- Bento and MLflow predictions agree for the same ordered feature vector;
- prediction decisions equal `fraud_probability >= decision_threshold`;
- every prediction records release ID, model version, feature schema, entity,
  evaluation timestamp, and sample ID;
- pending labels remain present in monitoring counts but absent from supervised
  performance metrics; and
- Evidently performance reports use only labels mature at the monitoring cutoff.


> **Inspection-quota clarification:** the values 10 historical and 15 detection are absolute per-entity row quotas. They are not one-in-ten or one-in-fifteen sampling fractions. The phase-count evidence table records available rows, sampled rows, and the realized sampling fraction.
