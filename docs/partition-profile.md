# Measure all SynthAML transactions on a single host

This experiment measures parsing, normalization, partitioning, exact five-minute temporal bins, mass reconciliation and label eligibility. A wide feature build, model fit and serving are separate workloads. In a Temporal development environment on Linux or WSL2 use the two original SynthAML CSV files in one directory. The input stays local.

```bash
cd ~/github-release/temporal-mle-data-contract
out=$(mktemp -d)
POLARS_MAX_THREADS=4 python -B tools/profile_synthaml.py "$HOME/datasets/synthaml" > "$out/profile.json"
cat "$out/profile.json"
python -m pytest -q tests/test_generated_trajectories.py tests/test_feature_integrity_properties.py tests/test_detection_trajectory_review_contract.py tests/test_scientific_sequence_feature_engine.py tests/test_historical_periodicity_weighting.py
```

The profiler streams a normalized Parquet staging copy to a private temporary directory. It starts one fresh worker per partition, serially. Each partition contains all events for IDs with the same remainder of (ID − 1) divided by four. Each worker visits blocks of 1,000 consecutive IDs, retaining the entire history of each selected alert. This limits simultaneous entities. A very large history for one entity still needs memory. Each worker reports its Linux VmHWM in KiB. A worker timer runs from opening its prepared partition through its temporal audits. Total elapsed time includes staging, interpreter startup and cleanup. Input hashes are checked separately at the beginning and end.

## Observed scale on WSL2

One Python 3.13.14 run with Polars 1.43.0 and four Polars threads took 34.445 seconds including 11.499 seconds for staging. The parent reached 1,163,408 KiB. Workers ran one at a time. Their peaks and the parent peak cannot be added to estimate concurrent system memory.

| Partition | Input rows | Worker seconds | Worker peak KiB |
| ---: | ---: | ---: | ---: |
| 0 | 4,100,353 | 4.585 | 394,088 |
| 1 | 4,026,901 | 4.158 | 407,208 |
| 2 | 4,058,246 | 3.259 | 417,768 |
| 3 | 4,047,455 | 3.419 | 405,796 |

All 16,232,955 events were assigned to 14,924,421 observed bins across 143,651 alert and channel pairs. Counts, signed flows and absolute flows reconciled. The feature clock is each alert's latest transaction. The independent label clock uses simulated review delays of 30–120 days for reports and 7–30 days for dismissals. At midnight UTC on July 1, 2021, 15,895 earlier alerts were eligible, 859 earlier labels remained pending and 3,246 alerts were future cases. The independent row-wise oracle checks membership, including the equality rule for disclosure. The simulated delay depends on the outcome, so observed labels can be a biased subset.

## How to challenge the result

For anchor T and width Δ, bin k covers (T − (k+1)Δ, T − kΔ]. Eligibility for these bins includes T. An inference contract that predicts before an event must exclude that event first. The generated tests compare shuffled histories at 48 exact anchors, two channels, ties, one-microsecond boundary perturbations and future events against raw interval membership. Counts, flows, means and sample standard deviations must agree. Removing a channel must fail reconciliation. Other tests reproduce the historical weighted moments and a known period.

No support means the reference mass is below or equal to the configured epsilon. Zero dispersion means mass is present and variation is negligible. Both leave the standardized deviation undefined. The audit emits an explicit reference state so the two causes remain distinct. Sample entropy and Lomb–Scargle features have separate known-answer checks. Their presence alone provides no evidence of lift.
