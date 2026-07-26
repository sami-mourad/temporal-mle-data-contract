# Evolution and Migration

## v1 — outcome/snapshot-oriented prototype

The first feature engine manufactured a special current state at an outcome time.
This was mechanically valid but conceptually mismatched to one complete
transaction segment with one event-derived anchor.

## v2 — event-anchor and delayed-supervision separation

The event anchor became `max(transaction_timestamp)`. Alert time and label
availability moved into an independent supervision stream. Redis/PostgreSQL,
nightly compaction, validation, and Feast boundaries were introduced.

## v2.1 — decomposed periodicity

A single weekly phase was replaced by independent subhour, hour, weekday,
ordinal-week-of-month, week-of-year, and month coordinates. Additive wrapped
kernels and diagnostic contribution rows made the baseline reconstructible.

## v3 — integrity-first reference contract

Breaking feature-definition changes:

- wall-clock bins replaced by anchor-relative right-closed bins;
- unsupported/degenerate historical references yield null z-scores;
- weighted decay variance uses effective support and unbiased denominators;
- historical diagnostics expose squared contributions;
- policy configuration is Pydantic-versioned;
- a first-class property auditor verifies mass, cardinality, ranges, and
  reconstructions;
- Redis supervision and latest-state updates are monotonic;
- “circuit” artifacts are renamed calculation traces and feature-flow audits;
- the four-anchor example calculates from complete histories;
- an end-to-end feature-materialization vertical slice is included.

A model trained on v2.1 feature values must not silently consume v3 values under
the same schema version.
