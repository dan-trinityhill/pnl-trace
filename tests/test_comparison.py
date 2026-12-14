from datetime import date

import pandas as pd
import pytest

from pnl_trace.comparison import (
    _clock_timestamp,
    _fill_positions,
    _revalue_closed_attila_trace,
    build_fill_comparison,
)


def test_fill_comparison_aggregates_without_pairing_individual_fills() -> None:
    production = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-11-27T09:30:00.100Z", "2026-11-27T09:30:00.300Z"], utc=True
            ),
            "base": ["FBTP", "FBTP"],
            "side": ["Sell", "Sell"],
            "quantity": [2, 3],
            "price": [100.0, 101.0],
        }
    )
    attila = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-11-27T09:30:00.900Z"], utc=True),
            "asset": ["FBTP"],
            "side": ["SELL"],
            "qty": [4],
            "price": [100.5],
        }
    )
    result = build_fill_comparison(production, attila)
    row = result.iloc[0]
    assert row["production_fill_count"] == 2
    assert row["production_quantity"] == 5
    assert row["production_vwap"] == pytest.approx(100.6)
    assert row["attila_fill_count"] == 1
    assert row["attila_quantity"] == 4
    assert row["attila_vwap"] == 100.5
    assert row["quantity_difference"] == 1
    assert row["vwap_difference"] == pytest.approx(0.1)


def test_fill_positions_reconstructs_each_asset_independently() -> None:
    fills = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-12-01T10:00:00Z",
                    "2026-12-01T10:00:01Z",
                    "2026-12-01T10:00:02Z",
                ],
                utc=True,
            ),
            "base": ["FGBM", "R", "FGBM"],
            "side": ["SELL", "BUY", "BUY"],
            "quantity": [10.0, 3.0, 20.0],
        }
    )

    result = _fill_positions(fills, asset_column="base", quantity_column="quantity")

    assert result[result["asset"].eq("FGBM")]["position"].tolist() == [-10.0, 10.0]
    assert result[result["asset"].eq("R")]["position"].tolist() == [3.0]


def test_attilla_named_clock_is_converted_to_utc() -> None:
    assert _clock_timestamp(date(2026, 7, 2), "08:00:00+Europe/London") == pd.Timestamp(
        "2026-07-02T07:00:00Z"
    )


def test_closed_attila_trace_is_revalued_to_dated_fx() -> None:
    trace = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-12-03T08:00:00Z"]),
            "asset": ["FT"],
            "position": [0.0],
            "incremental_gross_usd": [120.0],
            "incremental_fees_usd": [1.0],
            "gross_pnl_usd": [120.0],
            "cumulative_fees_usd": [1.0],
            "net_pnl_usd": [119.0],
        }
    )
    fills = pd.DataFrame(
        {
            "asset": ["FT", "FT"],
            "side": ["BUY", "SELL"],
            "price": [100.0, 101.0],
            "qty": [10.0, 10.0],
        }
    )
    specs = pd.DataFrame({"base": ["FT"], "point_value": [10.0], "instrument_currency": ["GBP"]})
    result, audit = _revalue_closed_attila_trace(trace, fills, specs, {"GBP": {"rate": 1.3}})
    assert result.iloc[-1]["gross_pnl_usd"] == pytest.approx(130.0)
    assert result.iloc[-1]["net_pnl_usd"] == pytest.approx(129.0)
    assert audit["FT"]["engine_fx"] == pytest.approx(1.2)
    assert audit["FT"]["multiplier"] == pytest.approx(1.3 / 1.2)
