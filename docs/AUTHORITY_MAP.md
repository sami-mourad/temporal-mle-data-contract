# Authority Map

| Information | Authoritative component/store | Cache/derived copies |
|---|---|---|
| Raw transaction event history | PostgreSQL `transaction_events` or immutable source Parquet | Redis recent-event sorted sets and streams |
| Transaction segment extent | PostgreSQL `transaction_segment_metadata` | feature artifacts |
| Final label and availability | PostgreSQL `label_events` | Redis supervision status/reference |
| Prediction-time feature vector | PostgreSQL/Parquet `feature_snapshots` | Feast online store / Redis feature hash |
| Model prediction | PostgreSQL `prediction_events` | Redis latest prediction |
| Replay ingress ordering | Redis Streams until compacted | batch manifests and stream watermarks |
| Feature definition/type contract | Feature repository + code schema version | model artifact signature |
| Batch validation evidence | GX validation results/Data Docs + manifests | logs |
| Quarterly immutable release | DVC-tracked Parquet + manifest | database imports |

## Non-authorities

- The source alert date is not the transaction event anchor.
- Redis is not the sole durable label or training-history store.
- Feast is not a raw transaction ingestion system.
- Pydantic is not a distributed dataframe validator.
- DVC is not a real-time event log.

## Historical periodicity authority

The `PolarsDetectionTrajectoryFeatureEngine` is authoritative for the
mathematical transformation from endpoint-level metric states to decomposed
calendar-periodicity historical references.  The component authorities,
bandwidths, and coordinate vocabulary are feature-contract parameters and must
be logged with model runs and persisted feature artifacts.  Training code may
pool resulting trajectories but must not silently redefine the historical
kernel.

## Feature-integrity authority

`PolarsTrajectoryFeatureIntegrityAuditor` is authoritative for executable
reconciliation evidence: source-to-bin masses, endpoint cardinality, direct
raw-window reconstruction, and historical moment reconstruction. It does not
redefine feature mathematics; it independently checks the engine's output.

## Calculation-policy authority

`DetectionTrajectoryPolicyContract` and
`HistoricalPeriodicityPolicyContract` are the serializable configuration
contracts that must accompany materialized feature assets and model runs.
