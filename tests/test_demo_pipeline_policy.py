"""Regression contracts for the public end-to-end demo configuration."""

from pathlib import Path


def test_momentum_is_gated_by_required_metric_windows() -> None:
    source = (
        Path(__file__).parents[1]
        / "examples"
        / "synthaml_end_to_end_feature_pipeline.py"
    ).read_text()
    assert 'required_momentum_windows = {"1h", "6h", "24h"}' in source
    assert "include_momentum_features=include_momentum_features" in source


def test_v31_overlay_package_initializers_exist() -> None:
    root = Path(__file__).parents[1]
    assert (root / "examples" / "__init__.py").exists()
    assert (
        root / "src" / "temporal_mle" / "platform_integration" / "__init__.py"
    ).exists()


def test_scientific_periods_are_derived_from_demo_cadence_and_horizon() -> None:
    source = (
        Path(__file__).parents[1]
        / "examples"
        / "synthaml_end_to_end_feature_pipeline.py"
    ).read_text()
    assert (
        'spectral_minimum_period = f"{int(2 * sequence_interval_seconds)}s"' in source
    )
    assert "min(3 * 86_400, detection_horizon_seconds)" in source
    assert "spectral_minimum_period=spectral_minimum_period" in source
    assert "spectral_maximum_period=spectral_maximum_period" in source


def test_wide_artifacts_use_bounded_csv_previews() -> None:
    source = (
        Path(__file__).parents[1]
        / "examples"
        / "synthaml_end_to_end_feature_pipeline.py"
    ).read_text()
    assert "maximum_preview_columns: int = 40" in source
    assert "table.select(preview_columns).head(500).write_csv" in source
    assert "table.write_parquet" in source


def test_final_snapshot_assembles_from_persisted_wide_boundaries() -> None:
    source = (
        Path(__file__).parents[1]
        / "examples"
        / "synthaml_end_to_end_feature_pipeline.py"
    ).read_text()
    assert '"05_static_channel_features_wide"' in source
    assert '"11_pooled_detection_features_wide"' in source
    assert '"12_scientific_sequence_features_wide"' in source
    assert 'pl.scan_parquet(out / "05_static_channel_features_wide.parquet")' in source
