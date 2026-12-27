# OTTO sessions and the first minute

This stand-alone adapter reads a bounded slice of [OTTO's research release](https://github.com/otto-de/recsys-dataset). Attribution goes to Philipp Normann, Sophie Baumeister and Timo Wilm, [OTTO Recommender Systems Dataset](https://doi.org/10.34740/KAGGLE/DSV/4991874), 2023, version 1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include extracting two prefixes of the source files, re-anchoring training sessions and constructing new label horizons and aggregate metrics. This is a local diagnostic. It is unsuitable for leaderboard comparisons.

## Fetch or verify

Run from Temporal under Linux, Python 3.12 or 3.13. Use the public dataset endpoint. The commands use no API token. Keep data and all temporary stores outside Git.

```bash
export OTTO_SOURCE="$(mktemp -d)"
PYTHONPATH=src python3 -S -m temporal_reference.otto fetch "$OTTO_SOURCE"
PYTHONPATH=src python3 -S -m temporal_reference.otto audit "$OTTO_SOURCE"
PYTHONPATH=src python3 -S -m unittest discover -s tests -p 'test_temporal_reference_otto.py'
```

The first command requests the first 8 MiB of the published training ZIP and first 1 MiB of the test ZIP. It requires a partial response and checks SHA-256 before bounded DEFLATE decoding. It then checks the exact complete JSONL row prefixes against a second pair of pins. See `PARTS` in [otto.py](../src/temporal_reference/otto.py). Changed archive packing or payloads fail closed. If file ranges are unavailable, an existing copy of the exact first 47,456,032 and 1,993,977 bytes of the two uncompressed version-1 files also works. Store these prefixes as `train.jsonl` and `test.jsonl` respectively. The adapter refuses different existing files.

| Source-order sample | Sessions | Events | Eligible queries |
| --- | ---: | ---: | ---: |
| Train | 15,975 | 933,927 | 6,073 |
| Test | 3,072 | 37,672 | 3,072 |

Selection by file position overrepresents early starters. The first starts span about 13 minutes of training and 25 minutes of test. Users are not sampled uniformly. Session length, positivity and future outcomes never choose test eligibility.

## Clock and action contract

All timestamps are Unix milliseconds. The adapter checks ordering, action names, unique sessions and disjoint train/test partitions. Event time stands in for observability. Independent arrival and correction timestamps are unavailable.

1. Build the catalog only from training events strictly before 1661119200000. In the following week, start each training query at the first observed event of that week. Earlier history is excluded from the current prefix.
2. Start test queries at the first session event on or after 1661724000000. Hold the catalog fixed. No refit uses test events.
3. Expose the first 60 seconds beginning at each origin. Every event at the exclusive end is future evidence. Make the query even when the rest of the session contains zero positives. Require the complete three-day horizon to fit inside the relevant observation week.
4. The click target contains every distinct item tied at the first new click during the next hour. Carts and orders contain distinct future items during the next 24 and 72 hours respectively. All three intervals include their start and exclude their end.

The companion Lifelong `docs/otto.md` shows how to use these frozen prefixes with three fitted rankers and Feast.
