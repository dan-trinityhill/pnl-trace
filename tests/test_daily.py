from datetime import date
from types import SimpleNamespace

import pandas as pd

from pnl_trace.daily import (
    completion_marker,
    previous_weekday,
    run_daily,
    tick_readiness,
    tick_token,
)


def test_previous_weekday_skips_weekend() -> None:
    assert previous_weekday(date(2026, 12, 7)) == date(2026, 12, 4)
    assert tick_token(date(2026, 12, 4)) == "20261204"


def test_tick_readiness_checks_marker_and_latest_timestamps(tmp_path) -> None:
    trade_date = date(2026, 12, 8)
    token = tick_token(trade_date)
    quote_dir = tmp_path / "100_ms" / "R" / token
    trade_dir = tmp_path / "trades" / "R" / token
    quote_dir.mkdir(parents=True)
    trade_dir.mkdir(parents=True)
    pd.DataFrame({"bucket_time": pd.to_datetime(["2026-12-08T11:00:00Z"], utc=True)}).to_parquet(
        quote_dir / "FUT_RH27.parquet", index=False
    )
    pd.DataFrame({"exchange_time": pd.to_datetime(["2026-12-08T11:00:01Z"], utc=True)}).to_parquet(
        trade_dir / "FUT_RH27.parquet", index=False
    )
    marker = completion_marker(tmp_path, trade_date)
    marker.parent.mkdir(parents=True)
    marker.write_text("complete\n", encoding="utf-8")

    result = tick_readiness(
        tmp_path,
        trade_date,
        {"R"},
        pd.Timestamp("2026-12-08T10:40:00Z"),
        require_marker=True,
    )

    assert result["ready"] is True
    assert result["marker_exists"] is True


def test_tick_readiness_rejects_a_folder_before_data_is_complete(tmp_path) -> None:
    trade_date = date(2026, 12, 8)
    token = tick_token(trade_date)
    quote_dir = tmp_path / "100_ms" / "R" / token
    trade_dir = tmp_path / "trades" / "R" / token
    quote_dir.mkdir(parents=True)
    trade_dir.mkdir(parents=True)
    pd.DataFrame({"bucket_time": pd.to_datetime(["2026-12-08T10:00:00Z"], utc=True)}).to_parquet(
        quote_dir / "FUT_RH27.parquet", index=False
    )
    pd.DataFrame({"exchange_time": pd.to_datetime(["2026-12-08T10:00:00Z"], utc=True)}).to_parquet(
        trade_dir / "FUT_RH27.parquet", index=False
    )

    result = tick_readiness(
        tmp_path,
        trade_date,
        {"R"},
        pd.Timestamp("2026-12-08T10:40:00Z"),
        require_marker=False,
    )

    assert result["ready"] is False
    assert any("quotes end" in problem for problem in result["problems"])
    assert any("trades end" in problem for problem in result["problems"])


def test_observed_only_records_clean_noop_when_production_did_not_run(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "pnl_trace.daily._probe_expected",
        lambda *_args: {"expected": True, "bases": ["R"], "ready_until": "2026-12-08T11:00:00Z"},
    )
    source = SimpleNamespace(
        strategy_activity=lambda _trade_date: pd.DataFrame(
            columns=["account_name", "base", "fill_count", "contract_count"]
        )
    )

    result = run_daily(
        trade_date=date(2026, 12, 8),
        source=source,
        attila_repo=tmp_path / "attila",
        tick_root=tmp_path / "ticks",
        output_root=tmp_path / "outputs",
        wait_for_ticks=False,
        require_marker=True,
        poll_seconds=1,
        timeout_minutes=1,
        force=False,
        observed_only=True,
    )

    assert result["status"] == "complete"
    assert result["outcome"] == "skipped_no_production_activity"
    assert result["strategies"] == {}
    assert (tmp_path / "outputs" / "manifests" / "2026-12-08.json").exists()
