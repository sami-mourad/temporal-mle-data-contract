# Independent passage review

The literature exercise pairs the pinned [PLOS source collection](evidence-replay.md) with blinded questions. Prepare the offline kit using the companion platform's `docs/field_trial.md`. The host imports the question prompts and hides the expected text. The issued kit omits `paper_qa.py`, model predictions, ranking results and every gold answer as a label. The source excerpts necessarily contain some answers.

Reviewers run `python3 -IS field_trial.py papers` in a trusted, extracted kit. Each item shows its DOI and normalized paragraph. A participant can paste an exact span, indicate that the answer is absent or mark it uncertain. Repeated text requires occurrence selection. The resulting response contains a packet digest, per-question IDs, elapsed times and half-open Unicode character offsets or nulls. The chosen text stays in the source document. The host retains the expected labels until after collection.

From Temporal with the original verified XML files available, import one voluntarily returned file at a time.

```bash
PYTHONPATH=src python3 -S -m temporal_reference.paper_reviewer "$PLOS_HOME" "$paper_return"
```

The importer regenerates every citation, checks the packet, requires all 22 distinct question IDs and reconstructs exact spans in their original paragraphs. Nonpositive or nonfinite durations, noninteger offsets, stale data and unexpected answer fields fail. The output distinguishes equal text, equal absence, disagreement and uncertainty. For repeated text the selected location must also match the question-specific occurrence policy. Its digest is separate from the unchanged question packet. Positions are half-open Unicode code-point offsets from the start of the normalized document. Unique matches are inferred from the paragraph. An unreviewed repeated answer requires a new explicit rule. Neither agreement nor the location check establishes independent expertise or the correctness of a flattened equation.

The [paired comparison](paper-ollama.md) explains why two identical numbers may describe different experiments. Return files from previously issued kits still work. Keep this coordinator guide away from blinded participants.

Review flagged passages against the original article, retain the original benchmark digest, and record any adjudicated version separately with reviewer rationale. Do not revise a comparison after reading a model's mistakes without reporting the revision and rerunning evaluation. The command does not write to a live index, change training inputs, approve a release or authenticate a reviewer.

For the pinned-corpus test run the following from Temporal.

```bash
PYTHONPATH=src PLOS_HOME="$PLOS_HOME" python3 -S -m unittest discover -s tests \
  -p 'test_temporal_reference_paper_reviewer.py'
```

## Freeze a separate key and rerun both readers

The adjudicator works in a private directory with the XML and the authorized returns. Keep the original files and their checksums independently. Hold model results back until decisions are recorded. Use Python 3.12 or 3.13 from Temporal with the same pinned [reader setup](paper-ollama.md). Each command writes to standard output. Choose new filenames for each version.

```bash
export PYTHONPATH="$PWD/src"
review=$(mktemp -d)
python -BS -m temporal_reference.paper_adjudication "$PLOS_HOME" prepare \
  "$return_one" "$return_two" > "$review/open.json"
cp "$review/open.json" "$review/resolved.json"
```

The worksheet includes the returned offsets, timing and the original question identities. It flags disagreements, uncertain answers and different locations, even if both locations carry the same text. Check **every** selection against the article. A repeated number can refer to a different experiment. Confirm formula notation against the published rendering. If the evidence cannot be resolved, leave that decision empty and defer the benchmark.

In `resolved.json` replace only the null `decision` in each question. The following examples illustrate the format with fictional offsets.

```json
{"choice":"span","starts":[120,138],"length":5,"reason":"Both locations describe the same five-character result for the requested arm."}
```

```json
{"choice":"absent","starts":[],"length":null,"reason":"The passage gives counts but never identifies the method."}
```

List every acceptable start of the **same** literal answer in increasing order. Length counts Unicode code points. A quote without a location cannot earn credit when only some occurrences support the claim. A distinct alternative text requires a new question design. The worksheet rejects unresolved decisions, invalid offsets and altered selections. The scorer preserves the original authored key.

```bash
flags=(--worksheet "$review/resolved.json")
python -BS -m temporal_reference.paper_adjudication "$PLOS_HOME" freeze \
  "${flags[@]}" > "$review/version.json"
cat "$review/version.json"
```

This defaults to an exercise. For a real review, verify consent, independent participants, the original returned files and adjudication before adding `--attest-independent` to the flags array **before freezing**. The attestation records the coordinator's assertion. Software cannot authenticate people. Save the resulting `pin` outside the editable directory. It covers the exact worksheet, origin, packet, parent key, revised labels and supporting positions. Any change requires a new pin, a recorded rationale and a fresh evaluation.

With the independent record in `pin`, run ONNX with the local model directory and Qwen with the pinned loopback service. The two commands can run in separate isolated environments with the same XML and worksheet. The caller evaluates the labels locally. No selections, labels or reasons enter the generation prompt.

```bash
flags+=(--pin "${pin:?copy the verified version pin}")
python -B -m temporal_reference.paper_adjudication "$PLOS_HOME" onnx \
  "$QA_HOME" "${flags[@]}" > "$review/onnx.json"
python -BS -m temporal_reference.paper_adjudication "$PLOS_HOME" ollama \
  "${flags[@]}" > "$review/ollama.json"
python -BS -m temporal_reference.paper_adjudication "$PLOS_HOME" audit \
  "$review/onnx.json" "$review/ollama.json" "${flags[@]}" > "$review/result.json"
```

To audit the original authored reports, omit the worksheet, pin and attestation from the last command and supply the two original files. Archived reports discarded rejected answers. Substituting a different key would give incomplete metrics and fails validation. New runs record field-level attempted answers, precision, recall, abstentions, schema failures and token usage. Undefined rates are null. ONNX counts encoded inputs. Ollama counts prompt and generated tokens separately. Old ONNX files with only a total cannot establish per-field token usage. None of these counts establishes a billing amount.

### Machine review as a separate sensitivity check

When comparing automated selections, use `study` equal to `passage-machine/v1` and provide the same `packet` digest and answer IDs, choices and absolute Unicode positions. Omit `seconds` entirely. Use `prepare` with only machine responses. The standard participant importer rejects this format, mixed worksheets fail and `--attest-independent` is unavailable. A version created this way records `origin` equal to `machine-review`. Keep this comparison separate from any human benchmark. Two runs of the same model can share systematic errors even when neither has access to the other's output.

## Optional offline browser form

Generate a standalone HTML file in a fresh directory. The generator checks each original XML file against its pin. If you have issued a kit, pass its existing packet to ensure the questions and citations match. Omit the last option for a new issue.

```bash
review=$(mktemp -d)
python3 -ISB tools/passage_review.py "$PLOS_HOME" "$review/passages.html" \
  --issued "$kit/passages.json"
```

Only share `passages.html` with consenting reviewers. The page contains the passages, question prompts, identifiers and source credits. It embeds no expected answers or predictions. It runs locally with JavaScript enabled. External DOI and license links are optional. A reviewer can highlight an exact span with a mouse or keyboard, use **Find next** to choose among repeated occurrences, or record **Absent** or **Unsure**. The review screen permits revisions. Responses remain in memory until downloaded. Closing the page clears them.

The downloaded `passage-response.json` uses the same participant format as the terminal kit. Locations count Unicode code points in the normalized document. Time measures visible-tab seconds through an answer, including revisions and excluding the summary. It does not measure attention or authenticate participation. Inspect the returned file using the importer above. Keep automated test responses out of any participant study.
