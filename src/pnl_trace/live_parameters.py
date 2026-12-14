"""Parse and condense Grafana's Prometheus "series joined by time" UDV exports.

The raw CSV remains the audit source.  This module turns repeated scrape observations
into an initial value and subsequent changes for each exact algo/UDV parameter pair.
Missing observations are never interpreted as parameter changes.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

_LABEL = re.compile(
    r'\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*("(?:\\.|[^"\\])*")\s*(?:,|$)'
)
_REQUIRED_LABELS = {"__name__", "algo", "algo_template"}
_IDENTITY_COLUMNS = ["account", "algo", "algo_name", "algo_template"]
_PARAMETER_COLUMNS = [*_IDENTITY_COLUMNS, "parameter_name", "value", "observed_at"]
_CHANGE_COLUMNS = [
    *_IDENTITY_COLUMNS,
    "parameter_name",
    "previous_value",
    "value",
    "observed_at",
]


def parse_prometheus_series(series: str) -> dict[str, str]:
    """Parse one Prometheus label set from a joined-CSV column heading."""
    text = str(series).strip()
    if not (text.startswith("{") and text.endswith("}")):
        raise ValueError(f"Prometheus series heading is not a label set: {series!r}")
    inner = text[1:-1]
    labels: dict[str, str] = {}
    position = 0
    while position < len(inner):
        match = _LABEL.match(inner, position)
        if not match:
            raise ValueError(
                f"Could not parse Prometheus series heading at character {position}: {series!r}"
            )
        name, quoted_value = match.groups()
        if name in labels:
            raise ValueError(f"Prometheus series heading repeats label {name!r}: {series!r}")
        labels[name] = json.loads(quoted_value)
        position = match.end()
    missing = _REQUIRED_LABELS - labels.keys()
    if missing:
        raise ValueError(f"Prometheus series heading is missing labels: {sorted(missing)}")
    if not labels["__name__"].startswith("udv_"):
        raise ValueError(f"Metric does not start with 'udv_': {labels['__name__']!r}")
    if not labels["algo"] or not labels["algo_template"]:
        raise ValueError("algo and algo_template labels must not be empty")
    return labels


def _source_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _headers(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        try:
            headers = next(csv.reader(source))
        except StopIteration as exc:
            raise ValueError(f"UDV export is empty: {path}") from exc
    duplicates = sorted({header for header in headers if headers.count(header) > 1})
    if duplicates:
        raise ValueError(f"UDV export contains duplicate columns: {duplicates[:5]}")
    return headers


def _timestamps(values: pd.Series, source_timezone: str) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    zone = ZoneInfo(source_timezone)
    if parsed.dt.tz is None:
        parsed = parsed.dt.tz_localize(zone, ambiguous="raise", nonexistent="raise")
    return parsed.dt.tz_convert("UTC")


def _python_value(value):
    return value.item() if isinstance(value, np.generic) else value


def _identity(labels: dict[str, str]) -> dict[str, str]:
    return {
        "account": labels.get("accounts", ""),
        "algo": labels["algo"],
        "algo_name": labels.get("algo_name", ""),
        "algo_template": labels["algo_template"],
    }


def _cadence_and_gaps(timestamps: pd.Series) -> tuple[float | None, pd.DataFrame]:
    differences = timestamps.diff().dropna()
    if differences.empty:
        return None, pd.DataFrame(
            columns=["gap_start", "gap_end", "gap_seconds", "missing_intervals"]
        )
    positive = differences[differences.gt(pd.Timedelta(0))]
    if positive.empty:
        raise ValueError("UDV export timestamps do not advance")
    cadence = float(positive.dt.total_seconds().mode().iloc[0])
    gap_rows = []
    for index in positive[positive.dt.total_seconds().gt(cadence * 1.5)].index:
        gap_seconds = float((timestamps.loc[index] - timestamps.loc[index - 1]).total_seconds())
        gap_rows.append(
            {
                "gap_start": timestamps.loc[index - 1],
                "gap_end": timestamps.loc[index],
                "gap_seconds": gap_seconds,
                "missing_intervals": max(0, round(gap_seconds / cadence) - 1),
            }
        )
    return cadence, pd.DataFrame(
        gap_rows,
        columns=["gap_start", "gap_end", "gap_seconds", "missing_intervals"],
    )


def _gap_warnings(gaps: pd.DataFrame) -> list[dict[str, object]]:
    """Build machine-readable, non-failing warnings for parameter-feed downtime."""
    if gaps.empty:
        return []
    periods = [
        {
            "start": row.gap_start.isoformat(),
            "end": row.gap_end.isoformat(),
            "duration_seconds": float(row.gap_seconds),
            "estimated_missing_observations": int(row.missing_intervals),
        }
        for row in gaps.itertuples(index=False)
    ]
    longest = max(periods, key=lambda period: period["duration_seconds"])
    count = len(periods)
    noun = "gap" if count == 1 else "gaps"
    slack_text = (
        f"Live parameter feed had {count} observation {noun}; longest was "
        f"{longest['duration_seconds']:g}s from {longest['start']} to {longest['end']}. "
        "Parameter changes during a gap may be unobservable."
    )
    return [
        {
            "code": "live_parameter_observation_gap",
            "severity": "warning",
            "fails_run": False,
            "slack_text": slack_text,
            "periods": periods,
        }
    ]


def _consistent_identity(series: list[dict[str, str]], algo: str) -> dict[str, str]:
    result = {"algo": algo}
    for source, target in (
        ("accounts", "account"),
        ("algo_name", "algo_name"),
        ("algo_template", "algo_template"),
    ):
        values = {labels.get(source, "") for labels in series}
        if len(values) != 1:
            raise ValueError(f"Algo {algo!r} has conflicting {source} labels: {sorted(values)}")
        result[target] = values.pop()
    return result


@dataclass(frozen=True)
class CondensedUdvExport:
    """Compact, validated products derived from one immutable Grafana CSV."""

    source_path: Path
    sessions: pd.DataFrame
    initial_parameters: pd.DataFrame
    parameter_changes: pd.DataFrame
    gaps: pd.DataFrame
    manifest: dict[str, object]

    def write(self, output_dir: str | Path) -> dict[str, Path]:
        """Write deterministic parquet tables plus the JSON import manifest."""
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        paths = {
            "raw_source": root / "raw_udv_export.csv",
            "sessions": root / "algo_sessions.parquet",
            "initial_parameters": root / "initial_parameters.parquet",
            "parameter_changes": root / "parameter_changes.parquet",
            "gaps": root / "observation_gaps.parquet",
            "manifest": root / "parameter_import.json",
        }
        # Keep the immutable source beside its derivatives so a later audit does not
        # depend on a Downloads-folder file still existing at the original path.
        if self.source_path.resolve() != paths["raw_source"].resolve():
            shutil.copy2(self.source_path, paths["raw_source"])
        self.sessions.to_parquet(paths["sessions"], index=False)
        self.initial_parameters.to_parquet(paths["initial_parameters"], index=False)
        self.parameter_changes.to_parquet(paths["parameter_changes"], index=False)
        self.gaps.to_parquet(paths["gaps"], index=False)
        paths["manifest"].write_text(
            json.dumps(self.manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return paths


def condense_joined_udv_csv(
    source: str | Path, *, source_timezone: str = "UTC"
) -> CondensedUdvExport:
    """Condense a Grafana joined-series export into initial values and real changes.

    ``source_timezone`` applies only to naive exported timestamps.  Every output timestamp
    is UTC.  Consecutive nulls and later reappearances do not create parameter changes;
    the next observed value is compared with the preceding observed value.
    """
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"UDV export does not exist: {path}")
    headers = _headers(path)
    if not headers or headers[0] != "Time":
        raise ValueError("UDV export must have Time as its first column")

    frame = pd.read_csv(path)
    if list(frame.columns) != headers:
        raise ValueError("CSV reader changed the UDV export headings")
    if frame.empty:
        raise ValueError("UDV export has no observations")
    timestamps = _timestamps(frame.pop("Time"), source_timezone)
    if timestamps.duplicated().any():
        duplicate = timestamps[timestamps.duplicated(keep=False)].iloc[0]
        raise ValueError(f"UDV export contains duplicate timestamp {duplicate.isoformat()}")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("UDV export timestamps must be increasing")

    labels_by_column = {column: parse_prometheus_series(column) for column in frame.columns}
    numeric: dict[str, pd.Series] = {}
    for column in frame.columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].notna() & values.isna()
        if invalid.any():
            example = frame.loc[invalid, column].iloc[0]
            raise ValueError(f"UDV series {column!r} contains non-numeric value {example!r}")
        numeric[column] = values

    # instance/job/products labels can create duplicate series for the same economic
    # parameter.  Collapse them only when every observation agrees exactly.
    selected: dict[tuple[str, str, str, str, str], str] = {}
    duplicate_series_collapsed = 0
    for column, labels in labels_by_column.items():
        # Infrastructure labels such as instance/job/products do not identify a
        # parameter, but the account and TT algo identity do.  Include all economic
        # identity labels so unrelated series can never be collapsed by coincidence.
        key = (
            labels.get("accounts", ""),
            labels["algo"],
            labels.get("algo_name", ""),
            labels["algo_template"],
            labels["__name__"],
        )
        existing = selected.get(key)
        if existing is None:
            selected[key] = column
            continue
        left = numeric[existing].to_numpy(dtype=float)
        right = numeric[column].to_numpy(dtype=float)
        if not np.array_equal(left, right, equal_nan=True):
            raise ValueError(
                f"Conflicting series for algo={key[1]!r}, parameter={key[4]!r}"
            )
        duplicate_series_collapsed += 1

    initial_rows = []
    change_rows = []
    presence: dict[str, pd.Series] = {}
    labels_for_algo: dict[str, list[dict[str, str]]] = {}
    empty_series = []
    for column in selected.values():
        labels = labels_by_column[column]
        algo = labels["algo"]
        labels_for_algo.setdefault(algo, []).append(labels)
        observed = numeric[column].dropna()
        presence.setdefault(algo, pd.Series(False, index=frame.index))
        presence[algo] |= numeric[column].notna()
        if observed.empty:
            empty_series.append(column)
            continue

        identity = _identity(labels)
        first_index = observed.index[0]
        initial_rows.append(
            {
                **identity,
                "parameter_name": labels["__name__"],
                "value": _python_value(observed.iloc[0]),
                "observed_at": timestamps.iloc[first_index],
            }
        )
        previous = observed.shift()
        changed = observed.ne(previous)
        for index in observed.index[changed][1:]:
            change_rows.append(
                {
                    **identity,
                    "parameter_name": labels["__name__"],
                    "previous_value": _python_value(previous.loc[index]),
                    "value": _python_value(observed.loc[index]),
                    "observed_at": timestamps.iloc[index],
                }
            )

    session_rows = []
    export_start = timestamps.iloc[0]
    for algo in sorted(presence):
        mask = presence[algo]
        if not mask.any():
            continue
        identity = _consistent_identity(labels_for_algo[algo], algo)
        observed_indexes = mask.index[mask]
        first_seen = timestamps.iloc[observed_indexes[0]]
        session_rows.append(
            {
                **identity,
                "first_seen": first_seen,
                "last_seen": timestamps.iloc[observed_indexes[-1]],
                "present_at_export_start": bool(first_seen == export_start),
            }
        )

    sessions = pd.DataFrame(
        session_rows,
        columns=[*_IDENTITY_COLUMNS, "first_seen", "last_seen", "present_at_export_start"],
    ).sort_values("algo", ignore_index=True)
    initial = pd.DataFrame(initial_rows, columns=_PARAMETER_COLUMNS).sort_values(
        ["algo", "parameter_name"], ignore_index=True
    )
    changes = pd.DataFrame(change_rows, columns=_CHANGE_COLUMNS).sort_values(
        ["observed_at", "algo", "parameter_name"], ignore_index=True
    )
    cadence, gaps = _cadence_and_gaps(timestamps)
    warnings = _gap_warnings(gaps)
    manifest = {
        "schema_version": 1,
        "source_file": str(path.resolve()),
        "source_sha256": _source_sha256(path),
        "source_bytes": path.stat().st_size,
        "source_timezone": source_timezone,
        "normalised_timezone": "UTC",
        "export_start": timestamps.iloc[0].isoformat(),
        "export_end": timestamps.iloc[-1].isoformat(),
        "source_rows": len(frame),
        "source_series": len(frame.columns),
        "parameter_series": len(initial),
        "algo_count": len(sessions),
        "parameter_change_count": len(changes),
        "cadence_seconds": cadence,
        "gap_count": len(gaps),
        "warning_count": len(warnings),
        "warnings": warnings,
        "duplicate_series_collapsed": duplicate_series_collapsed,
        "empty_series": empty_series,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    return CondensedUdvExport(path.resolve(), sessions, initial, changes, gaps, manifest)
