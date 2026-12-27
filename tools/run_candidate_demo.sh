#!/usr/bin/env bash
# Local SDK exercise with synthetic feature histories and explicit label delays.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# -ne 1 ]]; then
    echo "Usage: bash tools/run_candidate_demo.sh NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
output=$(realpath -m "$1")
mkdir -p "$(dirname "$output")"
mkdir "$output"  # refuse reuse, including prior evidence or an active release
export PYTHONPATH="$repo/src:$repo${PYTHONPATH:+:$PYTHONPATH}"
export MLFLOW_DISABLE_TELEMETRY=true BENTOML_DO_NOT_TRACK=true FEAST_USAGE=False
export BENTOML_HOME="$output/platform/03_bentoml_home"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-4}"
cd "$repo"
python examples/generate_synthaml_smoke_fixture.py --stagger --output-directory "$output/source"
python examples/synthaml_end_to_end_feature_pipeline.py \
    --alerts "$output/source/synthetic_alerts_smoke.csv" \
    --transactions "$output/source/synthetic_transactions_smoke.csv" \
    --output-directory "$output/data" --reported 8 --dismissed 8 \
    --minimum-transaction-count 50 --minimum-pre-detection-transaction-count 10 \
    --minimum-detection-horizon-transaction-count 10 --base-interval 1h \
    --detection-horizon 1d --history-window 2d --historical-evaluation-interval 1h \
    --sequence-interval 1h --metric-window 1h
python examples/local_complete_platform_demo.py \
    --feature-snapshot "$output/data/13_final_feature_snapshot_table.parquet" \
    --output-directory "$output/platform" --maximum-feature-count 3 \
    --simulate-label-delay-hours 1 --maturity-cutoff 2025-02-01T00:00:00Z
