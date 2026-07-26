# Development Sampling and Transaction-History Trimming

## 1. Authority boundary

`PolarsTemporalDatasetPreparer` is the source and population authority. It owns:

- source-column normalization;
- canonical `Reported` / `Dismissed` labels;
- channel construction;
- `event_anchor_timestamp = max(transaction_timestamp)`;
- point-in-time transaction eligibility;
- entity support profiles;
- detection-horizon and pre-detection support floors;
- label-target counts; and
- label-relative central-quantile selection.

`PolarsTemporalHistorySampler` operates only after that authority has produced a
valid transaction population. It creates bounded views for local execution and
human inspection. It never changes the identity of the selected entities and it
never becomes the feature-calculation authority unless a run contract explicitly
states that it is a resource-constrained approximation.

## 2. Reconciliation with the previous Polars time-series engines

The earlier engines contained useful ideas:

- minimum entities per label;
- transaction-count and interarrival support floors;
- quantile reports for choosing cutoffs;
- first/last timestamp preservation;
- recent-tail retention;
- deterministic pseudo-random sampling;
- per-entity row caps; and
- entity summaries used to understand density, span, modality, and amount flow.

Version 3.1 adopts those ideas as narrow policies rather than reviving a second
large preparation engine.

### Adopted

- explicit minimum support before entity ranking;
- pre-detection and detection-period support counts;
- label-controlled target counts;
- label-relative quantile ranges;
- exact evenly spaced rank sampling;
- recent-tail trimming;
- deterministic hash trimming;
- first/last and aggregate-mass reports; and
- separate complete-history and inspection populations.

### Renamed or constrained

The previous terms `stationary` and `nonstationary` are not used for simple row
sampling. Those terms describe data-generating processes and require a stronger
statistical argument. Version 3.1 names each policy by its mechanical behavior:

- `coverage_preserving`;
- `recent_tail`; and
- `deterministic_hash`.

### Retired as duplicate authority

- source normalization outside `PolarsTemporalDatasetPreparer`;
- a second definition of the anchor clock;
- feature calculations inside a sampling engine;
- random row samples used as if they were complete trajectories; and
- implicit trimming without a run manifest.

## 3. Three populations that must not be confused

### Complete selected history

All point-in-time-correct transactions for the selected entities. This is the
default input to static, trajectory, historical, and scientific feature engines.

### Bounded calculation population

An explicitly trimmed population used only when local resource constraints make
the complete population infeasible. The trimming strategy and cap are part of
the calculation-policy version and therefore change the feature definition.

### Inspection sample

A small table designed for notebooks and code review. The default four-entity
sample contains:

- ten rank-spaced pre-detection rows per entity; and
- fifteen rank-spaced detection-horizon rows per entity.

For four entities, the expected mass is exactly:

- 40 historical rows;
- 60 detection rows; and
- 100 total rows.

These rows do not drive feature calculation.

## 4. Integrity properties

For every bounded sample:

1. every sampled row must be contained in the source population;
2. every entity must respect the requested quota when support permits;
3. `coverage_preserving` includes first and last rows when quota ≥ 2;
4. `recent_tail` includes the latest source timestamp;
5. repeated deterministic-hash calls with the same seed are identical;
6. no timestamp may exceed the entity anchor; and
7. the first/last timestamps and signed/absolute amount masses are recorded for
   both source and bounded populations.

## 5. Bounded release recipe

Run:

```bash
python examples/synthaml_population_selection_recipes.py \
  --alerts data/raw/synthetic_alerts.csv \
  --transactions data/raw/synthetic_transactions.csv \
  --output-directory data/demo/population_selection \
  --reported 2 \
  --dismissed 2 \
  --minimum-transaction-count 2000 \
  --detection-horizon 7d \
  --maximum-rows-per-entity 500
```

Review `complete_selected_history` before any trimmed table. Then compare each
bounded recipe through its first row, last row, row mass, signed amount mass,
and absolute amount mass.


> **Inspection-quota clarification:** the values 10 historical and 15 detection are absolute per-entity row quotas. They are not one-in-ten or one-in-fifteen sampling fractions. The phase-count evidence table records available rows, sampled rows, and the realized sampling fraction.
