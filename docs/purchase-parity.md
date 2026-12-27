# Independent purchase reconstruction

Run this optional cross-repository test in the shared Python 3.13 environment
with NumPy and scikit-learn. Start from the Temporal checkout. The source must
be the original H&M transaction ZIP. Its filename can end in `.csv`.

```bash
export PYTHONPATH="$PWD/src:$PWD/../mle-platform-lifelong/src"
export HM_PARITY_ZIP="$HOME/datasets/hm-personalized/transactions_train.csv"
export HM_PARITY_REPORT="$(mktemp -d)/hm-parity.json"
python -m unittest discover -v -s tests -p 'test_temporal_reference_purchase_parity.py'
cat "$HM_PARITY_REPORT"
```

The report is optional and refuses to replace an existing file. With
`HM_PARITY_ZIP` unset, only the synthetic contract checks run. The integration
test imports the platform retriever. The Temporal module remains independent
of platform packages.

## What passed

The platform consumes three complete weeks from Temporal's digest-verified
archive reader. The reference path independently parses the same CSV member
into an in-memory SQLite database. The two readers agreed on all 983,591
buyer, day and article records including duplicates. Both stop at the first
record of day 22. A test confirms that reversing tied baskets or changing a
later article leaves earlier features unchanged.

| Cutoff | Catalog articles | Sampled buyers | Ordered candidate rows | First-day positives | Week positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018-09-27 | 22,147 | 1,024 | 30,638 | 3,178 | 3,564 |
| 2018-10-04 | 23,339 | 512 | 15,502 | 1,492 | 1,625 |

SQL groups transactions by buyer, day and article before counting pairs.
Only the preceding seven days supply catalog counts, popularity, recent
purchases and co-purchase votes. Future purchases select the evaluation
cohort and define both targets. Each stratum samples buyers in sorted key
order. Cold means no prior-week purchase.

Both paths matched candidate order, all five feature values and the two
complete target sets for every sampled query. The diagnostic score recorded
in the report checks ties, missed items and recall at 12 for cold and
returning buyers. These fixed scores have no deployment role. The report
contains aggregate counts and digests only.

The benchmark is conditional on a later purchase. H&M provides no evidence
of within-day action order, click or cart events, or session boundaries.
Evaluation of OTTO session prefixes remains separate.
