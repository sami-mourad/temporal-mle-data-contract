# Compare two local readers on the same paper passages

On 22 questions about five licensed papers, the ONNX reader matched more of
the authored spans. Keep both readers in evaluation only. Each tried to
answer most questions that the passage could not answer. The labels await
independent human review.

| Reader | Exact | Attempted | Abstained | Attempted on 5 unsupported | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DistilBERT via ONNX Runtime | 9 | 19 | 3 | 3 | 47.4% | 52.9% |
| Qwen2.5 0.5B via Ollama | 5 | 21 | 1 | 4 | 23.8% | 29.4% |

Precision divides exact matches by attempted answers. Recall divides exact
matches by 17 answerable questions. Four questions matched both ways, five
only with ONNX and one only with Ollama. All 14 retained spans were reconstructed
from the pinned sources. Five Ollama attempts lacked a literal match in the
passage. Both readers had zero schema failures.

## Why the measured count changed

An earlier run credited six matching strings to Ollama. In the
[Checkerboard paper](https://doi.org/10.1371/journal.pone.0311133) the same
percentage also describes another dataset, comparator and metric. A quote alone
cannot tell these apart. The new scorer counts the answer as an attempt and
withholds citation credit. It records `ambiguous` and retains no answer.
Both occurrences of the repeated window duration in the
[mail filtering paper](https://doi.org/10.1371/journal.pone.0171518)
support the same fact, so either counts.

The reference questions stay fixed. A separate `citation_policy` digest
pins the position rules. When evaluating archived reports, `reconstructed`,
`metrics` and `exact_overlap` describe their original exact-match evidence.
Use `citation_exact` and `ambiguous_quotes` for the location check.
A deliberately shifted span that still spells the same percentage fails
verification. The experiment is a post-hoc correction to scoring. Independent
readers still need to verify the reference labels and supporting locations.

## Reproduce the comparison

Follow [the paper replay instructions](evidence-replay.md#optional-paper-evaluation)
through the ONNX run. Keep the same shell, `PLOS_HOME` and `work` directory.
Prepare a trusted local Ollama server with
[Qwen2.5 0.5B](https://ollama.com/library/qwen2.5:0.5b) cached. If needed,
run `ollama pull qwen2.5:0.5b` during setup. The model file is about 398 MB.
The evaluation checks the full local manifest digest before and after the
run. If the tag changes, use the verified cache that matches `PIN` in
`paper_ollama.py`.

Run both the server and client in the same isolated environment. The
client calls the [native generation API](https://docs.ollama.com/api/generate)
directly over IPv4 loopback. Use `--port` for an alternate local port. The
client never downloads a model or follows redirects. Disable external
networking after setup to enforce offline operation for the server too.

```bash
export PYTHONPATH="$PWD/src"
export ONNX_STUDY="$work/summary.json"
export OLLAMA_REPORT="$work/paper-ollama.json"
python -BS -m temporal_reference.paper_ollama "$PLOS_HOME" > "$OLLAMA_REPORT"
python -BS -m temporal_reference.paper_ollama_compare \
  "$PLOS_HOME" "$ONNX_STUDY" "$OLLAMA_REPORT"
python -BS -m unittest discover -s tests -p 'test_temporal_reference_paper_ollama.py'
```

The recorded WSL2 runs used the executable from the
[Ollama 0.11.11 image](https://hub.docker.com/r/ollama/ollama)
and the CPU backend built from the [matching release](https://github.com/ollama/ollama/tree/v0.11.11).
Each ran in a fresh read-only Docker container with networking disabled,
three CPUs, a 2,200 MiB memory limit and a disposable home. Ollama used two
threads, seed 7, temperature zero and a 96-token output limit. The two runs
took 46.2 and 44.5 seconds. Both reported 5,045 prompt tokens and 365
generated tokens. The two original reports matched after removing elapsed time. A new offline
run with the location check took 42.8 seconds with the same token totals.

## Evidence boundaries

This test supplies each model with a preselected paragraph and question.
The expected answer stays with the scorer. Only an exact match to a positive
label can retain an answer digest and half-open Unicode offsets within the
normalized source. Repeated text requires an explicit
position rule. A quote without a location can receive credit only if all
occurrences in its passage support the answer. Every other outcome retains only diagnostics and the input citation.
The comparison checks ordered questions, source versions, input digests,
retained spans and aggregate precision and recall. No generated text or
features go into training. The small sample cannot establish general quality,
retrieval accuracy or a downstream improvement.
