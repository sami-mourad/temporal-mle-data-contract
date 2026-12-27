# Handoff from Temporal to Lifelong

## 1. Purpose

Temporal 4.0.0 builds training snapshots and checks label availability. Lifelong 0.2.0 decides whether a candidate can be released. The projects stay independent and share versioned files. The optional BatchScope 0.1.0 audit summarizes eligible outcomes. Temporal verifies the profiler digest and counts before accepting its report.

See the [training API migration](policy.md). Training requires a maturity cutoff. Service credentials and operator votes remain outside the training process.

## 2. Ownership matrix

| Capability | Authority | Consumed by |
|---|---|---|
| SynthAML normalization and canonical labels | temporal data contract | orchestration assets |
| event anchors and point-in-time histories | temporal data contract | features, replay, training |
| development entity selection | temporal data contract | bounded demos |
| optional transaction-history trimming | temporal data contract | notebook/smoke recipes |
| static, trajectory, historical, pooled, scientific features | temporal data contract | Feast/training/serving |
| delayed-label visibility and maturity | temporal data contract | retraining and monitoring |
| approved feature snapshot schema | temporal data contract | Feast |
| Feast registry and PIT/online parity test | temporal data contract | training and Bento service |
| training orchestration and schedules | lifelong platform | MLflow adapter |
| MLflow server/store and promotion workflow | lifelong platform | release authority |
| BentoML HTTP service and Bento build | lifelong platform | imported immutable model |
| Evidently scheduled reports and alerts | lifelong platform | prediction/label tables |
| Dagster assets/jobs, Compose, health checks | lifelong platform | all slices |
| cloud deployment, secrets, TLS, IAM | lifelong platform | production runtime |

## 3. Integration adapters

### Feast

`FeastPointInTimeMaterializer` proves:

1. registry application;
2. point-in-time historical retrieval;
3. materialization into an online store;
4. online retrieval; and
5. offline/online parity by entity and feature.

The lifelong repository should wrap this in a Dagster asset/job rather than
copy the implementation.

### MLflow

`MLflowLocalRegistryTrainer` proves one production-shaped lifecycle:

- finite and non-null feature validation;
- a holdout fixed by time with tied clocks grouped and labels mature at the fit cutoff,
- model signature and input example;
- feature-list and dataset-manifest logging;
- registered model version creation;
- version-only lookup without any alias writes from training, and
- immutable `ModelReleaseManifest` publication.

Read [Candidate policy](policy.md) for a runnable handoff. The lifelong repository should supply its own tracking URI, artifact store,
promotion policy, and orchestration schedule.

### BentoML

`BentoModelReleaseAdapter` imports the immutable MLflow model URI carried by the
release manifest. The lifelong service should then:

- retrieve the declared Feast feature service;
- preserve the ordered feature list from the training manifest;
- call the imported Bento model;
- apply the release threshold; and
- persist `PredictionTraceContract` records.

The adapter intentionally does not duplicate your existing HTTP service.

### Evidently

`DelayedSupervisionMonitoringBuilder` joins prediction and label events at a
monitoring cutoff. Pending labels remain visible in counts but are excluded from
classification metrics. It writes:

- a feature-drift report;
- a matured-label classification report; and
- a compact operational summary.

The lifelong platform should schedule this from durable PostgreSQL tables and
publish the resulting observation through its alerting/observability layer.

## 4. Suggested target paths in the lifelong repository

```text
projects/synthaml/
    adapter.py
    feature_contract.py
    training.py
    serving.py
    monitoring.py

platform/
    orchestration/assets/temporal_features.py
    orchestration/assets/model_training.py
    orchestration/assets/model_release.py
    orchestration/assets/monitoring.py
    registry/mlflow.py
    serving/bentoml.py
    monitoring/evidently.py

contracts/
    feature_snapshot_v3_1.json
    model_release_v1.json
    prediction_event_v1.json
```

The temporal package should be installed as a versioned dependency:

```bash
python -m pip install -e ../temporal-mle-data-contract
```

Do not copy its source modules into the lifelong repository.

## 5. Integration journeys

### Cold-start training

```text
quarterly source release
→ normalize and validate
→ select development/training entities
→ compute complete feature snapshots
→ Feast historical retrieval
→ temporal split with matured labels
→ MLflow training and evaluation
→ registered model version
→ immutable candidate manifest
→ recommendation for independent release review
```

### Real-time serving

```text
recent transaction/event update
→ approved online feature computation/materialization
→ Feast online retrieval
→ Bento model version from release manifest
→ probability and decision
→ prediction event
```

Weight updates do not need to happen in real time.

### Delayed monitoring and retraining

```text
prediction event
→ pending supervision
→ independent label event
→ matured prediction/label pair
→ Evidently performance
→ retraining eligibility
```

## 6. What remains deliberately outside this repository

- Dagster definitions and schedules;
- Dockerfiles and Compose topology;
- remote MLflow deployment;
- Redis/PostgreSQL service configuration;
- Bento HTTP service implementation already present in the lifelong repo;
- Prometheus/Grafana dashboards;
- cloud infrastructure;
- production concurrency and transaction isolation;
- secrets, IAM, TLS, and data-residency enforcement.

Those are not missing data-contract features. They are platform-owned work.

## 7. Check the handoff

Keep all three checkouts side by side. Run these commands in the Lifelong directory with Python 3.12 or 3.13.

```bash
python3 -ISB tools/check_public_commands.py --batchscope ../batchscope
python3 -ISB tools/verify_cross_repository_contract.py --repository-1 ../temporal-mle-data-contract
```

The first command verifies synthetic fixtures and replays the decision log. The second compares the Temporal package pin and shared schemas. For a complete local SDK check, generate the [candidate fixture](policy.md) and follow the paired release instructions in Lifelong’s `evidence/README.md`.
