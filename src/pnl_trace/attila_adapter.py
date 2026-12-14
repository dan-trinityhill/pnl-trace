"""Read strategy results without importing or modifying the Attila runtime."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from pnl_trace.bass import TemplateSpec, template_for_pair


@dataclass(frozen=True)
class AttilaRun:
    job_dir: Path
    uuid: str
    config: dict[str, object]
    template: TemplateSpec
    result_path: Path


@dataclass(frozen=True)
class ExdivRun:
    job_dir: Path
    uuid: str
    config: dict[str, object]
    result_path: Path


def resolve_job_dir(output_root: str | Path, job: str | Path | None = None) -> Path:
    """Resolve an explicit job directory or the newest local BASS v1 job."""
    root = Path(output_root)
    if job:
        candidate = Path(job)
        if not candidate.is_absolute():
            candidate = root / "local" / "bass" / candidate
        if not candidate.is_dir():
            raise FileNotFoundError(f"Attila job directory not found: {candidate}")
        return candidate
    candidates = sorted((root / "local" / "bass").glob("v1_*"), reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No BASS v1 Attila jobs under {root}")
    return candidates[0]


def resolve_exdiv_job_dir(output_root: str | Path, job: str | Path | None = None) -> Path:
    """Resolve an explicit job directory or the newest local EXDIV v1 job."""
    root = Path(output_root)
    if job:
        candidate = Path(job)
        if not candidate.is_absolute():
            candidate = root / "local" / "exdiv" / candidate
        if not candidate.is_dir():
            raise FileNotFoundError(f"Attila job directory not found: {candidate}")
        return candidate
    candidates = sorted((root / "local" / "exdiv").glob("v1_*"), reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No EXDIV v1 Attila jobs under {root}")
    return candidates[0]


def discover_runs(job_dir: str | Path, trade_date: date) -> list[AttilaRun]:
    """Find every successful BASS config in a job for the requested date."""
    job_dir = Path(job_dir)
    date_token = trade_date.strftime("%Y%m%d")
    runs: list[AttilaRun] = []
    for param_path in sorted((job_dir / "params").glob("*.json")):
        config = json.loads(param_path.read_text(encoding="utf-8"))
        if config.get("strategy") != "bass/v1":
            continue
        strategy_params = config.get("strategy_params", {})
        underlying = str(strategy_params.get("underlying_asset"))
        hedge = str(strategy_params.get("hedge_asset"))
        spec = template_for_pair(underlying, hedge)
        result_path = job_dir / "results" / param_path.stem / f"{date_token}.parquet"
        if result_path.exists():
            runs.append(AttilaRun(job_dir, param_path.stem, config, spec, result_path))
    if not runs:
        raise FileNotFoundError(f"No successful BASS results for {trade_date} in {job_dir}")
    return runs


def discover_exdiv_run(job_dir: str | Path, trade_date: date) -> ExdivRun:
    """Find the single successful EXDIV v1 parameter set for the requested date."""
    job_dir = Path(job_dir)
    date_token = trade_date.strftime("%Y%m%d")
    runs: list[ExdivRun] = []
    for param_path in sorted((job_dir / "params").glob("*.json")):
        config = json.loads(param_path.read_text(encoding="utf-8"))
        if config.get("strategy") != "exdiv/v1":
            continue
        result_path = job_dir / "results" / param_path.stem / f"{date_token}.parquet"
        if result_path.exists():
            runs.append(ExdivRun(job_dir, param_path.stem, config, result_path))
    if not runs:
        raise FileNotFoundError(f"No successful EXDIV results for {trade_date} in {job_dir}")
    if len(runs) != 1:
        raise ValueError(
            f"EXDIV v1 should have one parameter set for {trade_date}; found {len(runs)}"
        )
    return runs[0]


def load_attila_trace(run: AttilaRun | ExdivRun) -> pd.DataFrame:
    """Return one-second per-leg and combined gross/fee/net Attila traces."""
    raw = pd.read_parquet(run.result_path)
    required = {"ts", "asset", "metric", "value"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Attila result missing columns: {sorted(required - set(raw.columns))}")
    selected = raw[raw["metric"].isin(["pnl", "fees", "position"])].copy()
    wide = selected.pivot_table(
        index=["ts", "asset"], columns="metric", values="value", aggfunc="last"
    ).reset_index()
    wide.columns.name = None
    wide["timestamp"] = pd.to_datetime(wide.pop("ts"), utc=True)
    for column in ("pnl", "fees", "position"):
        if column not in wide:
            wide[column] = 0.0
    wide = wide.sort_values(["asset", "timestamp"], kind="stable")
    wide["incremental_gross_usd"] = wide["pnl"].fillna(0.0)
    wide["incremental_fees_usd"] = wide["fees"].fillna(0.0)
    wide["gross_pnl_usd"] = wide.groupby("asset")["incremental_gross_usd"].cumsum()
    wide["cumulative_fees_usd"] = wide.groupby("asset")["incremental_fees_usd"].cumsum()
    wide["net_pnl_usd"] = wide["gross_pnl_usd"] - wide["cumulative_fees_usd"]
    return wide[
        [
            "timestamp",
            "asset",
            "position",
            "incremental_gross_usd",
            "incremental_fees_usd",
            "gross_pnl_usd",
            "cumulative_fees_usd",
            "net_pnl_usd",
        ]
    ].reset_index(drop=True)


def load_attila_fills(run: AttilaRun | ExdivRun, trade_date: date) -> pd.DataFrame:
    """Load exact simulated fill events for one completed Attila run."""
    path = run.job_dir / "fills" / run.uuid / f"{trade_date:%Y%m%d}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Attila fill file not found: {path}")
    fills = pd.read_parquet(path)
    required = {"ts", "asset", "order_id", "side", "price", "qty", "uuid"}
    if not required.issubset(fills.columns):
        raise ValueError(f"Attila fills missing columns: {sorted(required - set(fills.columns))}")
    result = fills.copy()
    # Attila writes naive timestamps that represent UTC; make that convention
    # explicit in the comparison output so they align safely with production.
    result["timestamp"] = pd.to_datetime(result.pop("ts"), utc=True)
    return (
        result[["timestamp", "asset", "order_id", "side", "price", "qty", "uuid"]]
        .sort_values(["timestamp", "order_id"], kind="stable")
        .reset_index(drop=True)
    )


def combined_trace(trace: pd.DataFrame) -> pd.DataFrame:
    """Sum leg PnL while retaining a compact JSON-friendly position map."""
    pnl = trace.groupby("timestamp", as_index=False)[
        ["gross_pnl_usd", "cumulative_fees_usd", "net_pnl_usd"]
    ].sum()
    positions = (
        trace.pivot_table(index="timestamp", columns="asset", values="position", aggfunc="last")
        .sort_index()
        .ffill()
        .fillna(0.0)
    )
    positions["positions"] = positions.apply(
        lambda row: json.dumps({str(k): float(v) for k, v in row.items()}), axis=1
    )
    return pnl.merge(positions[["positions"]].reset_index(), on="timestamp", how="left")
