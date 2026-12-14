"""Deterministic daily Attila and production-PnL orchestration."""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from pnl_trace.attila_adapter import (
    discover_exdiv_run,
    discover_runs,
)
from pnl_trace.comparison import compare_bass_day, compare_exdiv_day
from pnl_trace.database import PostgresSource
from pnl_trace.slack import SlackClient, SlackDeliveryError


@dataclass(frozen=True)
class StrategySpec:
    account_name: str
    attila_strategy: str
    comparison_folder: str
    slack_charts: tuple[str, str] = ("comparison_slack.png", "position_comparison_slack.png")


STRATEGIES = {
    "BASS": StrategySpec(
        "BASS", "bass/v1", "BASS", ("daily_comparison.png", "daily_position_comparison.png")
    ),
    "EXDIV": StrategySpec("EXDIV", "exdiv/v1", "EXDIV"),
}


def previous_weekday(today: date) -> date:
    """Return the prior Monday-Friday date; event probes handle exchange holidays."""
    candidate = today - timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate


def tick_token(trade_date: date) -> str:
    return trade_date.strftime("%Y%m%d")


def completion_marker(tick_root: Path, trade_date: date) -> Path:
    return tick_root / "complete" / f"{tick_token(trade_date)}.done"


def _probe_expected(attila_repo: Path, trade_date: date, spec: StrategySpec) -> dict[str, object]:
    python = attila_repo / ".venv" / "Scripts" / "python.exe"
    if spec.account_name == "BASS":
        code = """
import json, sys
import pandas as pd
from strategies.bass.v1.events import load_selected_events
day = sys.argv[1]
try:
    events = load_selected_events(day, day)
except ValueError as exc:
    if str(exc).startswith("No confirmed BASS auction sessions"):
        print(json.dumps({"expected": False, "bases": [], "ready_until": None}))
        raise SystemExit(0)
    raise
cutoffs = [pd.Timestamp(f"{day} {str(value).split('+')[0]}", tz="UTC") + pd.Timedelta(minutes=40)
           for value in events["auction_time"]]
print(json.dumps({"expected": True,
                  "bases": sorted(set(events["product"]) | set(events["hedge_product"])),
                  "ready_until": max(cutoffs).isoformat()}))
"""
    else:
        code = """
import json, sys
import pandas as pd
from strategies.exdiv.v1.constants import ASSETS, FINAL_STOP_TIME
from strategies.exdiv.v1.events import load_event_table
day = sys.argv[1]
events = load_event_table()
selected = events[events["date"].eq(pd.Timestamp(day))]
if selected.empty:
    print(json.dumps({"expected": False, "bases": [], "ready_until": None}))
else:
    clock, zone = FINAL_STOP_TIME.split('+', 1)
    cutoff = pd.Timestamp(f"{day} {clock}", tz=zone).tz_convert("UTC")
    print(json.dumps({"expected": True, "bases": sorted(ASSETS),
                      "ready_until": cutoff.isoformat()}))
"""
    result = subprocess.run(
        [str(python), "-c", code, trade_date.isoformat()],
        cwd=attila_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"Could not inspect {spec.attila_strategy} events: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    return json.loads(result.stdout.strip().splitlines()[-1])


def _latest_parquet_timestamp(paths: list[Path], column: str) -> pd.Timestamp | None:
    latest = None
    for path in paths:
        values = pd.read_parquet(path, columns=[column])[column]
        if values.empty:
            continue
        candidate = pd.to_datetime(values, utc=True, errors="raise").max()
        latest = candidate if latest is None else max(latest, candidate)
    return latest


def tick_readiness(
    tick_root: Path,
    trade_date: date,
    bases: set[str],
    ready_until: pd.Timestamp,
    *,
    require_marker: bool,
) -> dict[str, object]:
    """Validate the marker and the actual files; a folder alone never means complete."""
    marker = completion_marker(tick_root, trade_date)
    problems = []
    files: dict[str, dict[str, object]] = {}
    if require_marker and not marker.exists():
        problems.append(f"missing completion marker {marker}")
    token = tick_token(trade_date)
    for base in sorted(bases):
        quote_paths = sorted((tick_root / "100_ms" / base / token).glob("*.parquet"))
        trade_paths = sorted((tick_root / "trades" / base / token).glob("*.parquet"))
        quote_latest = (
            _latest_parquet_timestamp(quote_paths, "bucket_time") if quote_paths else None
        )
        trade_latest = (
            _latest_parquet_timestamp(trade_paths, "exchange_time") if trade_paths else None
        )
        files[base] = {
            "quote_files": [str(path) for path in quote_paths],
            "trade_files": [str(path) for path in trade_paths],
            "quote_latest": quote_latest.isoformat() if quote_latest is not None else None,
            "trade_latest": trade_latest.isoformat() if trade_latest is not None else None,
        }
        if quote_latest is None:
            problems.append(f"{base}: missing/read-empty 100_ms parquet")
        elif quote_latest < ready_until:
            problems.append(f"{base}: quotes end {quote_latest.isoformat()}")
        if trade_latest is None:
            problems.append(f"{base}: missing/read-empty trades parquet")
        elif trade_latest < ready_until:
            problems.append(f"{base}: trades end {trade_latest.isoformat()}")
    return {
        "ready": not problems,
        "marker": str(marker),
        "marker_exists": marker.exists(),
        "ready_until": ready_until.isoformat(),
        "problems": problems,
        "files": files,
    }


def _run_attila(attila_repo: Path, trade_date: date, spec: StrategySpec) -> Path:
    runner = attila_repo / ".venv" / "Scripts" / "attila.exe"
    result = subprocess.run(
        [str(runner), "run", spec.attila_strategy, "--date", trade_date.isoformat()],
        cwd=attila_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    print(result.stdout, end="")
    print(result.stderr, end="")
    if result.returncode:
        raise RuntimeError(
            f"{spec.attila_strategy} failed: {result.stderr.strip() or result.stdout.strip()}"
        )
    clean = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout + "\n" + result.stderr)
    matches = re.findall(r"Results and code in (.+)", clean)
    if not matches:
        raise RuntimeError(f"Could not find the {spec.attila_strategy} output path")
    return Path(matches[-1].strip())


def validate_attila_job(job_dir: Path, trade_date: date) -> dict[str, list[str]]:
    """Require every result to finish flat and return warnings by parameter UUID."""
    token = tick_token(trade_date)
    results = sorted((job_dir / "results").glob(f"*/{token}.parquet"))
    params = sorted((job_dir / "params").glob("*.json"))
    if not results or len(results) != len(params):
        raise ValueError(
            f"Attila wrote {len(results)} result files for {len(params)} parameter sets"
        )
    alerts_by_uuid: dict[str, list[str]] = {}
    for path in results:
        alerts = alerts_by_uuid.setdefault(path.parent.name, [])
        frame = pd.read_parquet(path)
        final = frame[frame["metric"].eq("position")].groupby("asset").tail(1)
        nonflat = final[final["value"].abs().gt(1e-9)]
        if not nonflat.empty:
            positions = dict(zip(nonflat["asset"], nonflat["value"], strict=True))
            raise ValueError(f"Attila result {path.parent.name} finished non-flat: {positions}")
        if frame["metric"].eq("nonflat_final_stop").any():
            raise ValueError(f"Attila result {path.parent.name} logged nonflat_final_stop")
        durations = frame[frame["metric"].eq("position_overshoot_duration_seconds")]
        maximums = frame[frame["metric"].eq("position_overshoot_max_excess")]
        for row in durations.itertuples():
            maximum = maximums[maximums["asset"].eq(row.asset)]["value"]
            maximum_text = f", max excess {float(maximum.max()):g}" if not maximum.empty else ""
            alerts.append(
                f"{row.asset} overshoot recovered in {float(row.value):.2f}s{maximum_text}"
            )
    return alerts_by_uuid


def _activity_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records"))


def publish_daily_charts(
    manifest: dict, *, output_root: Path, client: SlackClient
) -> dict[str, dict[str, str]]:
    """Send one account-level chart pair per strategy in a completed daily run."""
    if manifest["status"] != "complete":
        raise ValueError("Slack delivery requires a completed daily comparison")
    trade_date = manifest["trade_date"]
    deliveries = {}
    for account, result in manifest["strategies"].items():
        if result["summary"].get("status") == "attila_only":
            deliveries[account] = {"status": "skipped_no_comparison"}
            continue
        spec = STRATEGIES[account]
        # The manifest may have been created from another working directory.
        comparison_dir = output_root / spec.comparison_folder / trade_date
        pnl_chart, position_chart = spec.slack_charts
        receipt = output_root / "slack" / trade_date / f"{account}-{client.channel_id}.json"
        try:
            status = client.post_chart_pair(
                label=f"{account} PnL Trace | {trade_date}",
                charts=(comparison_dir / pnl_chart, comparison_dir / position_chart),
                receipt=receipt,
            )
        except (SlackDeliveryError, OSError) as exc:
            deliveries[account] = {"status": "failed", "error": str(exc)}
        else:
            deliveries[account] = {"status": status}
    return deliveries


def run_daily(
    *,
    trade_date: date,
    source: PostgresSource,
    attila_repo: Path,
    tick_root: Path,
    output_root: Path,
    wait_for_ticks: bool,
    require_marker: bool,
    poll_seconds: int,
    timeout_minutes: int,
    force: bool,
    observed_only: bool = False,
) -> dict[str, object]:
    manifest_path = output_root / "manifests" / f"{trade_date.isoformat()}.json"
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("status") == "complete":
            return existing

    deadline = time.monotonic() + timeout_minutes * 60
    while True:
        activity = source.strategy_activity(trade_date)
        observed = set(activity["account_name"].astype(str)) if not activity.empty else set()
        expected = {
            account: _probe_expected(attila_repo, trade_date, spec)
            for account, spec in STRATEGIES.items()
        }
        supported_observed = observed & set(STRATEGIES)
        scheduled = {account for account, probe in expected.items() if probe["expected"]}
        selected = supported_observed if observed_only else scheduled | supported_observed
        missing_schedule = sorted(supported_observed - scheduled)
        if missing_schedule:
            readiness = {
                "ready": False,
                "problems": [
                    f"{account}: production fills exist but the maintained event source is missing"
                    for account in missing_schedule
                ],
            }
        elif not selected and observed_only:
            skipped = {
                "status": "complete",
                "outcome": "skipped_no_production_activity",
                "trade_date": trade_date.isoformat(),
                "activity": _activity_records(activity),
                "expected": expected,
                "strategies": {},
                "created_at": datetime.now().astimezone().isoformat(),
                "completed_at": datetime.now().astimezone().isoformat(),
            }
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(skipped, indent=2), encoding="utf-8")
            return skipped
        elif not selected:
            readiness = {"ready": False, "problems": ["no expected or observed supported strategy"]}
        else:
            bases = set()
            cutoffs = []
            for account in selected:
                bases.update(expected[account]["bases"])
                if expected[account]["ready_until"]:
                    cutoffs.append(pd.Timestamp(expected[account]["ready_until"]))
            readiness = tick_readiness(
                tick_root,
                trade_date,
                bases,
                max(cutoffs),
                require_marker=require_marker,
            )
        if readiness["ready"]:
            break
        if not wait_for_ticks:
            return {
                "status": "waiting",
                "trade_date": trade_date.isoformat(),
                "activity": _activity_records(activity),
                "expected": expected,
                "readiness": readiness,
            }
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for daily event sources and tick data")
        time.sleep(poll_seconds)

    unsupported = sorted(observed - set(STRATEGIES))
    manifest: dict[str, object] = {
        "status": "running",
        "trade_date": trade_date.isoformat(),
        "activity": _activity_records(activity),
        "expected": expected,
        "readiness": readiness,
        "unsupported_accounts": unsupported,
        "strategies": {},
        "created_at": datetime.now().astimezone().isoformat(),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for account in sorted(selected):
        spec = STRATEGIES[account]
        strategy_alerts = []
        if account not in observed:
            strategy_alerts.append("no production fills found for an expected strategy")
        job_dir = _run_attila(attila_repo, trade_date, spec)
        alerts_by_uuid = validate_attila_job(job_dir, trade_date)
        strategy_alerts.extend(
            alert for uuid_alerts in alerts_by_uuid.values() for alert in uuid_alerts
        )
        comparison_root = output_root / spec.comparison_folder
        if account not in observed:
            summary = {"status": "attila_only", "alerts": strategy_alerts}
        elif account == "BASS":
            runs = discover_runs(job_dir, trade_date)
            summary = compare_bass_day(
                trade_date=trade_date,
                runs=runs,
                source=source,
                tick_root=tick_root,
                output_root=comparison_root,
                alerts=[
                    alert
                    for alert in strategy_alerts
                    if not any(alert in values for values in alerts_by_uuid.values())
                ],
                alerts_by_uuid=alerts_by_uuid,
            )
        else:
            run = discover_exdiv_run(job_dir, trade_date)
            summary = compare_exdiv_day(
                trade_date=trade_date,
                run=run,
                source=source,
                tick_root=tick_root,
                output_root=comparison_root,
                alerts=strategy_alerts,
            )
        manifest["strategies"][account] = {
            "attila_strategy": spec.attila_strategy,
            "job_dir": str(job_dir),
            "comparison_dir": str(comparison_root / trade_date.isoformat()),
            "alerts": strategy_alerts,
            "summary": summary,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    manifest["status"] = "complete"
    manifest["completed_at"] = datetime.now().astimezone().isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
