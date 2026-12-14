import pandas as pd
import pytest

from pnl_trace.fills import normalize_fills
from pnl_trace.market_data import build_second_grid
from pnl_trace.replay import replay_one_second
from pnl_trace.validation import validate_flat_finish


def test_average_open_replay_finishes_with_expected_realized_pnl() -> None:
    fills = normalize_fills(
        pd.DataFrame(
            {
                "timestamp": [
                    "2026-01-01T09:00:00.200Z",
                    "2026-01-01T09:00:01.200Z",
                    "2026-01-01T09:00:02.200Z",
                ],
                "account_id": ["A"] * 3,
                "instrument_id": ["I"] * 3,
                "side": ["BUY", "SELL", "SELL"],
                "quantity": [2, 1, 1],
                "price": [100, 102, 104],
                "unique_exec_id": ["e1", "e2", "e3"],
            }
        )
    )
    quotes = pd.DataFrame(
        {
            "bucket_time": pd.to_datetime(
                [
                    "2026-01-01T09:00:00.900Z",
                    "2026-01-01T09:00:01.900Z",
                    "2026-01-01T09:00:02.900Z",
                ],
                utc=True,
            ),
            "exchange_time": pd.to_datetime(
                [
                    "2026-01-01T09:00:00.850Z",
                    "2026-01-01T09:00:01.850Z",
                    "2026-01-01T09:00:02.850Z",
                ],
                utc=True,
            ),
            "bid_price": [99, 101, 103],
            "ask_price": [101, 103, 105],
        }
    )
    marks = build_second_grid(
        quotes,
        start=pd.Timestamp("2026-01-01T09:00:01Z"),
        end=pd.Timestamp("2026-01-01T09:00:03Z"),
    )
    replay = replay_one_second(fills, marks, point_value=1, mark_method="midpoint")

    assert replay["position"].tolist() == [2, 1, 0]
    assert replay["realized_pnl_native"].tolist() == pytest.approx([0, 2, 6])
    assert replay["unrealized_pnl_native"].tolist() == pytest.approx([0, 2, 0])
    assert replay["total_pnl_native"].tolist() == pytest.approx([0, 4, 6])
    validate_flat_finish(replay)


def test_quote_matching_never_looks_forward() -> None:
    quotes = pd.DataFrame(
        {
            "bucket_time": pd.to_datetime(
                ["2026-01-01T09:00:00.900Z", "2026-01-01T09:00:01.100Z"], utc=True
            ),
            "exchange_time": pd.to_datetime(
                ["2026-01-01T09:00:00.850Z", "2026-01-01T09:00:01.050Z"], utc=True
            ),
            "bid_price": [99, 109],
            "ask_price": [101, 111],
        }
    )
    marks = build_second_grid(
        quotes,
        start=pd.Timestamp("2026-01-01T09:00:01Z"),
        end=pd.Timestamp("2026-01-01T09:00:01Z"),
    )
    assert marks.loc[0, "mid_price"] == 100
    assert marks.loc[0, "bucket_time"] == pd.Timestamp("2026-01-01T09:00:00.900Z")


def _one_second_ltp_replay(*, last_price: float, bid: float, ask: float) -> pd.DataFrame:
    fills = normalize_fills(
        pd.DataFrame(
            {
                "timestamp": ["2026-01-01T09:00:00.200Z"],
                "account_id": ["A"],
                "instrument_id": ["I"],
                "side": ["BUY"],
                "quantity": [1],
                "price": [100],
                "unique_exec_id": ["e1"],
            }
        )
    )
    marks = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-01-01T09:00:01Z"], utc=True),
            "bid_price": [bid],
            "ask_price": [ask],
            "mid_price": [(bid + ask) / 2],
            "last_price": [last_price],
            "quote_age_seconds": [0.1],
            "trade_age_seconds": [0.2],
        }
    )
    return replay_one_second(fills, marks, point_value=1, mark_method="ltp-waterfall")


def test_ltp_waterfall_uses_valid_last_price() -> None:
    replay = _one_second_ltp_replay(last_price=100, bid=99, ask=101)
    assert replay.loc[0, "mark_price"] == 100
    assert replay.loc[0, "pnl_price_type"] == "Last"
    assert replay.loc[0, "total_pnl_native"] == 0


def test_ltp_waterfall_uses_midpoint_when_last_is_outside_spread() -> None:
    replay = _one_second_ltp_replay(last_price=100, bid=105, ask=107)
    assert replay.loc[0, "mark_price"] == 106
    assert replay.loc[0, "pnl_price_type"] == "Midpoint"
    assert replay.loc[0, "total_pnl_native"] == 6


def test_replay_charges_fee_for_every_contract() -> None:
    fills = normalize_fills(
        pd.DataFrame(
            {
                "timestamp": ["2026-01-01T09:00:00.200Z", "2026-01-01T09:00:01.200Z"],
                "account_id": ["A", "A"],
                "instrument_id": ["I", "I"],
                "side": ["BUY", "SELL"],
                "quantity": [2, 2],
                "price": [100, 101],
                "unique_exec_id": ["e1", "e2"],
            }
        )
    )
    marks = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-01-01T09:00:01Z", "2026-01-01T09:00:02Z"], utc=True),
            "bid_price": [100, 101],
            "ask_price": [100, 101],
        }
    )
    replay = replay_one_second(
        fills, marks, point_value=1, fee_per_contract=0.5, mark_method="midpoint"
    )
    assert replay["cumulative_fees_native"].tolist() == pytest.approx([1, 2])
    assert replay["net_pnl_native"].tolist() == pytest.approx([-1, 0])
