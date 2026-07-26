-- Temporal MLE historical data layer (PostgreSQL reference schema)
--
-- The SQLAlchemy repository can create equivalent tables automatically.  This
-- file exists for code review, database governance, and migration planning.

CREATE TABLE IF NOT EXISTS transaction_events (
    transaction_event_id TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL,
    transaction_timestamp TIMESTAMP NOT NULL,
    transaction_amount DOUBLE PRECISION NOT NULL,
    channel TEXT NOT NULL,
    zone TEXT NOT NULL,
    source_partition TEXT,
    ingestion_timestamp TIMESTAMP NOT NULL,
    payload JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_transaction_events_entity_time
    ON transaction_events(entity_id, transaction_timestamp);
CREATE INDEX IF NOT EXISTS ix_transaction_events_zone_time
    ON transaction_events(zone, transaction_timestamp);

CREATE TABLE IF NOT EXISTS transaction_segment_metadata (
    entity_id TEXT PRIMARY KEY,
    segment_start_timestamp TIMESTAMP NOT NULL,
    event_anchor_timestamp TIMESTAMP NOT NULL,
    previous_transaction_timestamp_at_anchor TIMESTAMP,
    transaction_count BIGINT NOT NULL CHECK (transaction_count >= 1),
    observed_channel_count INTEGER NOT NULL CHECK (observed_channel_count >= 1),
    alert_raised_timestamp TIMESTAMP,
    final_outcome TEXT,
    alert_generation_lag_seconds BIGINT,
    updated_timestamp TIMESTAMP NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_segment_event_anchor
    ON transaction_segment_metadata(event_anchor_timestamp);

CREATE TABLE IF NOT EXISTS label_events (
    label_event_id TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL,
    label_value TEXT NOT NULL CHECK (label_value IN ('Reported', 'Dismissed')),
    label_available_timestamp TIMESTAMP NOT NULL,
    alert_raised_timestamp TIMESTAMP,
    label_source TEXT NOT NULL,
    label_availability_policy_version TEXT,
    label_delay_is_simulated BOOLEAN NOT NULL,
    payload JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_label_events_entity_availability
    ON label_events(entity_id, label_available_timestamp);

CREATE TABLE IF NOT EXISTS feature_snapshots (
    sample_id TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL,
    evaluation_timestamp TIMESTAMP NOT NULL,
    event_anchor_timestamp TIMESTAMP,
    feature_service_name TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    features JSONB NOT NULL,
    created_timestamp TIMESTAMP NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_feature_snapshots_entity_time
    ON feature_snapshots(entity_id, evaluation_timestamp);

CREATE TABLE IF NOT EXISTS prediction_events (
    prediction_id TEXT PRIMARY KEY,
    sample_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    prediction_timestamp TIMESTAMP NOT NULL,
    evaluation_timestamp TIMESTAMP NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    fraud_probability DOUBLE PRECISION NOT NULL,
    decision_threshold DOUBLE PRECISION NOT NULL,
    predicted_positive BOOLEAN NOT NULL,
    feature_schema_version TEXT NOT NULL,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS historical_batch_manifests (
    batch_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    zone TEXT NOT NULL,
    started_timestamp TIMESTAMP NOT NULL,
    completed_timestamp TIMESTAMP NOT NULL,
    source_stream_start_id TEXT,
    source_stream_end_id TEXT,
    transaction_stream_start_id TEXT,
    transaction_stream_end_id TEXT,
    label_stream_start_id TEXT,
    label_stream_end_id TEXT,
    feature_stream_start_id TEXT,
    feature_stream_end_id TEXT,
    prediction_stream_start_id TEXT,
    prediction_stream_end_id TEXT,
    transaction_event_count BIGINT NOT NULL,
    label_event_count BIGINT NOT NULL,
    feature_snapshot_count BIGINT NOT NULL,
    prediction_event_count BIGINT NOT NULL,
    validation_disposition TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    checksum TEXT,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS ingestion_watermarks (
    source_name TEXT NOT NULL,
    zone TEXT NOT NULL,
    last_transaction_stream_id TEXT NOT NULL,
    last_label_stream_id TEXT NOT NULL,
    last_feature_stream_id TEXT NOT NULL,
    last_prediction_stream_id TEXT NOT NULL,
    updated_timestamp TIMESTAMP NOT NULL,
    PRIMARY KEY (source_name, zone)
);

CREATE TABLE IF NOT EXISTS entity_zone_assignments (
    entity_id TEXT PRIMARY KEY,
    zone TEXT NOT NULL,
    assignment_policy_version TEXT NOT NULL,
    assigned_timestamp TIMESTAMP NOT NULL
);
