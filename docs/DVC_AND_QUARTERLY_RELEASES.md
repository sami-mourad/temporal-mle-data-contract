# DVC and Quarterly Banking Releases

Quarterly customer/transaction extracts are a sensible historical delivery
model for many banking engagements. Treat closed quarterly partitions as
immutable releases.

## Version with DVC

- raw Parquet partition directories;
- curated feature partitions;
- source and feature manifests;
- validation reports;
- data fingerprints;
- policy/schema versions;
- train/validation/test entity manifests.

## Do not use DVC for

- individual Redis stream entries;
- mutable operational database state;
- low-latency feature serving;
- secrets or PII-bearing exports without governed storage.

## Dual partitioning clocks

Maintain event-time partitions for transactions/features and availability-time
partitions for label events. This allows accurate backfills and training-set
reconstruction as of a historical cutoff.
