# From evidence to a bounded signed-edge feature

This retrospective experiment combines a small, versioned arXiv index with the actual training schema. The companion Lifelong project runs the paired comparisons described in its `docs/edge-ideation.md`. Neither process writes a registry or mutates the scheduler.

## Source ledger

[The retrieval module](../src/temporal_reference/edge_ideation.py) includes four short passages. Whitespace and a PDF line-break hyphen are normalized. Each query must yield a unique positive top hit by token overlap with the reviewed source identity. A corpus digest detects changed text.

* [Leskovec, Huttenlocher and Kleinberg, page 3](https://arxiv.org/pdf/1003.2429v1#page=3) discuss the outgoing and incoming edges available to a sign predictor.
* [Yue et al., abstract](https://arxiv.org/abs/2202.12713v1) use two temporal windows in training. Their task concerns link occurrence. Our experiment transfers the idea of two scales to *features* for sign prediction.
* [Yang and Shami, section 7.3.1](https://arxiv.org/pdf/2209.08018v1#page=48) discuss contracting a window in response to change. Lifelong uses a fixed, interpretable rate threshold. It makes no ADWIN guarantee.
* [Leskovec, Huttenlocher and Kleinberg, abstract](https://arxiv.org/abs/1003.2424v1) provide a competing structural-balance passage, which the three queries leave out.

The retrieval test covers this curated corpus only. The 2022 publications postdate the historical observations. This is a modern retrospective hypothesis and cannot establish what would have been known to an operator in 2013. No paper metric enters the evaluation.

## Inspect or generate

From Temporal, use Python 3.12 or 3.13 with the [pinned archive](edges.md) and a fresh temporary folder.

```bash
export PYTHONPATH="$PWD/src"
archive=../mle-platform-lifelong/.data/soc-sign-bitcoinalpha.csv.gz
work=$(mktemp -d)
python3 -SB -m temporal_reference.edge_ideation "$archive" --context-only > "$work/context.json"
python3 -SB -m unittest discover -s tests -p 'test_temporal_reference_edge_ideation.py'
```

The context contains the four retrieved field descriptions from the mature training profile and the three article passages. The prompt omits identifiers, individual examples, future outcomes and holdout scores. To generate a fresh proposal with the existing [pinned Qwen setup](paper-ollama.md) on loopback, run

```bash
python3 -SB -m temporal_reference.edge_ideation "$archive" --port 11434 > "$work/proposal.json"
python3 -SB -c 'import json,sys; from temporal_reference.records import digest; print(digest(json.load(open(sys.argv[1]))))' "$work/proposal.json"
```

Keep the canonical digest outside the proposal directory before evaluating. A local digest cannot authenticate the author. The model may choose a sender or recipient, a negative fraction or log support, and either 7/28 or 28/112 days. Unsupported keys, changed context, missing token counts, unresolved citations and incomplete generations abort the experiment. Each allowed combination maps to reviewed Python functions. Generated code cannot execute. The base signed-edge schema stays unchanged.

## Mathematical audit

[The compiler](../src/temporal_reference/edge_windows.py) works on release time. At prediction instant T, each interval contains feedback released in (T − w, T]. The adapter simulates delays of one to seven days. A simultaneous rating cannot reveal its own sign. All events with the same prediction timestamp see the same history for an endpoint.

For each width, prefix differences over sorted release times count total n and negative k. A separate row scan counts recent releases and the older, disjoint remainder. Both counts must equal their prefix counterparts and satisfy 0 ≤ k ≤ n. The check runs on every row and stops above three million pairwise comparisons in the reference fixture. Counts reported across overlapping windows include multiplicity.

The rate uses (k + 1) / (n + 2) with a separate empty-window indicator. The alternative support feature is log(1 + n). Every value must be finite. Temporal binds the audit to the archive, recipe, proposal and vector digests before Lifelong fits a model.
