# Calculation Trace Walkthrough

The review unit is one feature, one entity, one channel, one metric window, and
one endpoint. Full tables are persisted; narrow tables are displayed.

## Trace A — raw event to rolling state

1. Select one entity/channel.
2. Reconcile raw counts and amount masses with anchor-relative bins.
3. Confirm the endpoint lattice count and terminal timestamp.
4. Select one endpoint and filter raw events directly to `(t-window, t]`.
5. Independently compute count, signed flow, absolute flow, mean, and standard
   deviation.
6. Compare with `detection_states()`; any material difference is a blocker.

## Trace B — historical context

1. Select one detection state and one metric.
2. Materialize marginal historical profiles for hour and weekday only.
3. View each wrapped kernel as a small matrix.
4. View the contribution table with distance, probability, support count, slot
   mean, slot second moment, effective weight, weighted value, and weighted
   squared value.
5. Reconstruct mean, variance, standard deviation, and z-score.
6. Compare with `historical_features()`.

## Trace C — pooled anchor feature

1. Preserve the full endpoint trajectory.
2. Compute last, mean, standard deviation, extrema, p95, absolute summaries,
   slope, first differences, and threshold statistics.
3. Verify last against the terminal endpoint and threshold fractions against raw
   counts.
4. Widen only after channel/window/metric vocabulary is approved.

## Recommended display strategy

- Full evidence: Parquet.
- Human preview: ≤500 CSV rows.
- Terminal/notebook: 3 endpoints × 2 windows × 8–12 columns.
- Kernel visualization: one coordinate matrix at a time.
- Never print a 100-column production LazyFrame from inside the engine.
