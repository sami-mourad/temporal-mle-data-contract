# Delayed Supervision Contract

A prediction-time feature snapshot is created before the label is known. The
snapshot remains immutable. When a label event arrives, training assembly joins
it back by entity/sample identity and includes it only if
`label_available_timestamp <= training_assembly_cutoff_timestamp`.

## Forbidden shortcut

Never assign `Dismissed` to a pending sample. This creates false negatives for
later reported cases and obscures the distinction between operational absence of
an alert and confirmed negative supervision.

## SynthAML simulation

SynthAML does not contain outcome-resolution time. The simulator therefore
creates deterministic outcome-dependent latency and records:

- `label_delay_is_simulated = true`;
- policy name/version;
- simulated delay days;
- label source.

These fields must remain available in experiment reports.
