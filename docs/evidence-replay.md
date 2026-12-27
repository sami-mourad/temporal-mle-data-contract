# Replaying the signed-edge audit and paper evaluation

Run these optional checks from the Temporal checkout in WSL2. Put the
artifacts outside both repositories. Use a unique, disposable index directory
per replay. The comparison deliberately switches the active collection twice.

```bash
export PYTHONPATH="$PWD/src"
export EDGE_SNAP_GZ="$PWD/../mle-platform-lifelong/.data/soc-sign-bitcoinalpha.csv.gz"
export BATCHSCOPE_SOURCE="$PWD/../batchscope/batchscope.py"
work=$(mktemp -d)
python -m temporal_reference.edge_parity "$EDGE_SNAP_GZ" > "$work/parity.json"
```

The oracle independently parses each directed pair and recomputes the
simulated 1–7 day release delay. It uses binary searches over cumulative
counts. The production iterator sees reversed input. Two chronological folds
require exact equality of keys, timestamps, vectors, pending masks, labels and
revision payloads. The threshold at 0.1 is a diagnostic check on the target
rate. It has no serving authority.

## Verify a separate BatchScope checkout

The first command below uses only a tiny synthetic fixture and the Python
standard library. The second expects the local signed-rating archive. Both
accept arbitrary absolute paths. Set the variables above to the matching
locations on the host. This adapter was tested under Python 3.12 and 3.13.

```bash
python3 -SB -m temporal_reference.batchscope_bridge "$BATCHSCOPE_SOURCE"
python3 -SB -m temporal_reference.batchscope_bridge "$BATCHSCOPE_SOURCE" --archive "$EDGE_SNAP_GZ"
python3 -SB -m unittest discover -s tests -p 'test_temporal_reference_profile_bridge.py'
```

Expect 120 mature and one pending sign in the fixture. The archive has 18,135
mature and 77 pending signs across four UTC calendar years at the fit boundary.
Its masked projection digest starts with `beb62b9d991e`. The adapter rejects a
changed training sign, revision, prediction time or outcome time even when
the case IDs match. It checks the snapshot digest, withholds post-fit rows,
clears both fields of pending outcomes and projects only the seven fields of
the binary event contract. It compares eligible IDs and reports in two orders
at chunk sizes 1 and 257, retaining all entity groups. At least two years must
have 50 mature signs each. The adapter keeps the bounded projection in memory.

A fresh Python interpreter loads only the bytes reviewed in
[the bridge](../src/temporal_reference/batchscope_bridge.py). It accepts
the versioned `batchscope-binary/v1` script and one earlier pin labelled
`legacy`. The current script validates clocks and labels directly. The legacy
script is supported for this adapter's validated projection only. The child
uses isolated imports in a private directory. It runs with the caller's
operating-system permissions. Treat source review as part of the trust
boundary and retain LF line endings. Install the updated Temporal adapter
before replacing an older script.

With the environment variable set, Lifelong's `python run_real.py study`
passes the path to Temporal. Unset it to use the built-in profile in a new
study. Identical verified bytes may move. Switching implementations requires
a new study directory. A sealed legacy study can be inspected with its
original source. The profiler checks coverage, while the proposal remains
fixed by the methods notes. The profile-guided arm had log loss 0.27375
against 0.27156 for the schema-only arm over 3,288 predictions. This outcome
does not establish a benefit from profile guidance.

## Optional paper evaluation

Use a separate Python 3.13 environment. The only data acquisition command is
`paper_sources`. It verifies existing bytes and fails closed if the pinned
XML or model changes. Omit the tokenizer and ONNX dependencies, `--with-qa`
and `--qa` for retrieval alone.

```bash
python -m venv "$work/env"
py="$work/env/bin/python"
"$py" -m pip install scikit-learn==1.9.0 qdrant-client==1.21.0 \
  onnxruntime==1.32.0 tokenizers==0.22.2
export PLOS_HOME="$work/sources" QA_HOME="$work/sources"
"$py" -m temporal_reference.paper_sources "$PLOS_HOME" --with-qa
"$py" -m temporal_reference.paper_replay "$PLOS_HOME" "$work/index" \
  --qa "$QA_HOME" > "$work/summary.json"
"$py" -m unittest discover -s tests -p 'test_temporal_reference_paper_replay.py'
"$py" -m unittest discover -s tests -p 'test_temporal_reference_profile_bridge.py'
```

The five articles are from [Sheu et al. (2017)](https://doi.org/10.1371/journal.pone.0171518),
[Saganowski et al. (2019)](https://doi.org/10.1371/journal.pone.0224194),
[Kandanaarachchi et al. (2020)](https://doi.org/10.1371/journal.pone.0236331),
[Jung et al. (2022)](https://doi.org/10.1371/journal.pone.0265001) and
[Gong et al. (2024)](https://doi.org/10.1371/journal.pone.0311133).
Source XML and derived evaluation labels use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The extractor joins inline text, collapses whitespace and separates
paragraphs with a newline. Offsets are half-open Unicode character positions
in this normalized text. Flattened equations require independent review.

The first collection holds abstracts. The second adds selected body paragraphs.
Each manifest binds source digests, paragraph ordinals, spans, client version
and TF-IDF vocabulary, weights and vectors. The Qdrant client reopens its
local store and verifies the entire collection before switching the active
pointer. A failed source check aborts ingestion. Stale citations and altered
manifests fail. Rolling back and restoring must reproduce exact evidence.

On ten hand-selected document queries, TF-IDF cosine retrieved the intended
document first 10 times and keyword overlap did so nine times. Both found it in
the top three every time. All 28 positive-scoring Qdrant hits were reconstructed.
This is a small regression set.

### Extraction limitations

An optional [quantized DistilBERT reader](https://huggingface.co/Xenova/distilbert-base-cased-distilled-squad)
uses ONNX Runtime locally on selected passages. The versioned labels in
`paper_qa.py` include 17 positives and five unsupported questions. They await
independent expert review. The model sees only the question and context.

The initial CPU run encoded 3,720 tokens with zero API calls. It refused three
questions and returned 19 spans, with no schema failures. Nine were exact
(47.4% precision, 52.9% recall). Three answers to unsupported questions survived
the confidence threshold. Benchmark scoring discards every nonmatch. Exact
offsets cannot establish entailment. This reader has no authority to propose
production features. Paper-reported improvements stay separate from measured
model outcomes. The [paired Ollama comparison](paper-ollama.md) uses these same questions. Use the [blinded passage exercise](paper_reviewer.md) for independent review.
