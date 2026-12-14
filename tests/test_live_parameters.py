import json

import numpy as np
import pandas as pd
import pytest

from pnl_trace.live_parameters import condense_joined_udv_csv, parse_prometheus_series


def _series(metric: str, algo: str, template: str | None = None, **labels: str) -> str:
    values = {
        "__name__": metric,
        "accounts": "V5_CLASSIC",
        "algo": algo,
        "algo_name": algo.removesuffix("_2"),
        "algo_template": template or algo,
        **labels,
    }
    return "{" + ", ".join(f'{key}={json.dumps(value)}' for key, value in values.items()) + "}"


def test_parse_prometheus_series_preserves_exact_names_and_escapes() -> None:
    parsed = parse_prometheus_series(
        _series("udv_Z_puton", "V5_A", products='ES|NQ|contract "A"')
    )

    assert parsed["__name__"] == "udv_Z_puton"
    assert parsed["algo"] == "V5_A"
    assert parsed["products"] == 'ES|NQ|contract "A"'


def test_condenses_each_parameter_independently_and_ignores_missing_observations(
    tmp_path,
) -> None:
    timestamps = pd.date_range("2026-12-11 07:00:00", periods=6, freq="15s")
    timestamps = timestamps.delete(4)  # one missing scrape creates a diagnosed 30-second gap
    oma_a = _series("udv_ENABLE_OMA", "V5_A")
    z_a = _series("udv_Z_puton", "V5_A")
    oma_b = _series("udv_ENABLE_OMA", "V5_B")
    source = tmp_path / "grafana.csv"
    pd.DataFrame(
        {
            "Time": timestamps,
            oma_a: [0, 0, np.nan, 1, 1],
            z_a: [2, 2, 2, 2, 2],
            oma_b: [np.nan, 0, 0, 0, 1],
        }
    ).to_csv(source, index=False)

    result = condense_joined_udv_csv(source)

    assert len(result.initial_parameters) == 3
    assert result.initial_parameters.set_index(["algo", "parameter_name"]).loc[
        ("V5_A", "udv_ENABLE_OMA"), "value"
    ] == 0
    assert list(
        result.parameter_changes[
            ["algo", "parameter_name", "previous_value", "value"]
        ].itertuples(index=False, name=None)
    ) == [
        ("V5_A", "udv_ENABLE_OMA", 0.0, 1.0),
        ("V5_B", "udv_ENABLE_OMA", 0.0, 1.0),
    ]
    sessions = result.sessions.set_index("algo")
    assert sessions.loc["V5_A", "present_at_export_start"]
    assert not sessions.loc["V5_B", "present_at_export_start"]
    assert result.manifest["cadence_seconds"] == 15.0
    assert result.manifest["gap_count"] == 1
    assert result.manifest["warning_count"] == 1
    warning = result.manifest["warnings"][0]
    assert warning["code"] == "live_parameter_observation_gap"
    assert warning["severity"] == "warning"
    assert warning["fails_run"] is False
    assert warning["periods"][0]["duration_seconds"] == 30.0
    assert "Parameter changes during a gap may be unobservable" in warning["slack_text"]
    assert result.gaps.iloc[0]["missing_intervals"] == 1


def test_identical_duplicate_economic_series_are_collapsed(tmp_path) -> None:
    first = _series("udv_ENABLE_OMA", "V5_A", instance="host-a")
    second = _series("udv_ENABLE_OMA", "V5_A", instance="host-b")
    source = tmp_path / "duplicates.csv"
    pd.DataFrame(
        {
            "Time": ["2026-12-11 07:00:00", "2026-12-11 07:00:15"],
            first: [0, 1],
            second: [0, 1],
        }
    ).to_csv(source, index=False)

    result = condense_joined_udv_csv(source)

    assert result.manifest["duplicate_series_collapsed"] == 1
    assert len(result.initial_parameters) == 1
    assert len(result.parameter_changes) == 1


def test_conflicting_duplicate_economic_series_are_rejected(tmp_path) -> None:
    first = _series("udv_ENABLE_OMA", "V5_A", instance="host-a")
    second = _series("udv_ENABLE_OMA", "V5_A", instance="host-b")
    source = tmp_path / "conflict.csv"
    pd.DataFrame(
        {
            "Time": ["2026-12-11 07:00:00", "2026-12-11 07:00:15"],
            first: [0, 1],
            second: [0, 0],
        }
    ).to_csv(source, index=False)

    with pytest.raises(ValueError, match="Conflicting series"):
        condense_joined_udv_csv(source)


def test_write_creates_compact_parquets_and_manifest(tmp_path) -> None:
    source = tmp_path / "grafana.csv"
    pd.DataFrame(
        {
            "Time": ["2026-12-11 07:00:00", "2026-12-11 07:00:15"],
            _series("udv_ENABLE_OMA", "V5_A"): [0, 1],
        }
    ).to_csv(source, index=False)
    result = condense_joined_udv_csv(source, source_timezone="Europe/London")

    paths = result.write(tmp_path / "normalised")

    assert all(path.exists() for path in paths.values())
    assert paths["raw_source"].read_bytes() == source.read_bytes()
    saved = json.loads(paths["manifest"].read_text())
    assert saved["source_sha256"] == result.manifest["source_sha256"]
    assert saved["source_timezone"] == "Europe/London"
    assert pd.read_parquet(paths["parameter_changes"]).iloc[0]["value"] == 1


def test_continuous_export_has_no_parameter_feed_warning(tmp_path) -> None:
    source = tmp_path / "continuous.csv"
    pd.DataFrame(
        {
            "Time": [
                "2026-12-11 07:00:00",
                "2026-12-11 07:00:15",
                "2026-12-11 07:00:30",
            ],
            _series("udv_ENABLE_OMA", "V5_A"): [0, 0, 1],
        }
    ).to_csv(source, index=False)

    result = condense_joined_udv_csv(source)

    assert result.manifest["warning_count"] == 0
    assert result.manifest["warnings"] == []
