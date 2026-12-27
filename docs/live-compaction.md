# Replay signed edges through real Redis and PostgreSQL

Use a non-root Linux or WSL2 session with a trusted Docker daemon at `/var/run/docker.sock`, Python 3.12 or 3.13 and the Temporal `postgres` and `redis` extras. The [reference guide](reference.md) identifies the SNAP Bitcoin Alpha gzip file. Keep that source outside the checkout. Cache the two images once if needed.

```bash
docker pull postgres:16-alpine
docker pull redis:7-alpine
PYTHONPATH=src python tools/live_compaction.py /path/to/soc-sign-bitcoinalpha.csv.gz > live-compaction.json
```

The command starts disposable containers with random names and loopback-only mapped ports. It uses no existing database or cache. Use a trusted single-user machine. The drill stops its own containers on exit, including ordinary exceptions. A forced termination of the outer process can leave a `temporal-drill-` container. Inspect its full ID and creation time before cleanup.

The Temporal signed-edge adapter verifies the pinned uncompressed CSV and computes the full snapshot. The command projects the first 1,024 evaluation cases by default. `--limit` accepts 2 through 2,048. This is a historical transport exercise. The seven features are computed as of each disclosure. The score is the smoothed historical global negative rate. A unit transaction denotes a disclosed pair, and the inherited Reported label encodes a negative rating. Simulated feedback arrives after one to seven days. These rows make no claim about fraud, actual review time or production performance.

The drill exits unsuccessfully if any of the following checks fail.

* A child exits abruptly with code 91 after the manifest insert and before commit. PostgreSQL retains zero events, manifests and watermark rows.
* Two writers read the same starting positions and request different ranges. Exactly one commits. The pinned retry returns its original receipt. The final drain verifies all four stream tails.
* The four table counts match the selected population. Joining by case reproduces every feature vector, prediction, sign and label time.
* In a separate Redis namespace, expiring both online values leaves both clocks intact. Earlier data can enter history only through the explicit backfill path.

One or two manifests are valid, depending on which slice wins. Batch hashes include runtime Redis IDs. Compare `source.input_digest` and verified counts across runs. This exercise uses one zone, one primary database and one Redis server. It does not test replica failover or loss of the state hashes.

## Use the actual SDK decisions

Use a completed, trusted signed-rating run from the companion platform. For the automated run, select the date printed by the platform's `operations.py status`. Run from the Temporal checkout in the shared SDK environment.

```bash
platform=../mle-platform-lifelong
day=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["day"])' "$platform/.artifacts/automation/latest.json")
PYTHONPATH=src python tools/live_compaction.py "$platform/.data/soc-sign-bitcoinalpha.csv.gz" \
  --limit 1420 --replay "$platform/.artifacts/automation/cycles/$day/release"
```

This option replaces the illustrative score with the original monitored challenger probability, threshold and version. It requires a verified observation digest, the exact full cohort, a unique generation-2 receipt per case, matching bundle and artifact, feature time and vector, finite probability and a consistent referral. A label joins on its own simulated availability clock. The platform compares the returned artifact, observation digest, referral count and cursor positions with the corresponding release. No registry or SDK model is loaded by this bridge. Digest checks assume a trusted report.
