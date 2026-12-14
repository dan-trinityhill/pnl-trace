import pandas as pd

from pnl_trace.market_data import build_second_grid, read_trades


def test_trade_matching_never_looks_forward() -> None:
    quotes = pd.DataFrame(
        {
            "bucket_time": pd.to_datetime(["2026-01-01T09:00:00.900Z"], utc=True),
            "exchange_time": pd.to_datetime(["2026-01-01T09:00:00.850Z"], utc=True),
            "bid_price": [99.0],
            "ask_price": [101.0],
        }
    )
    trades = pd.DataFrame(
        {
            "exchange_time": pd.to_datetime(
                ["2026-01-01T09:00:00.800Z", "2026-01-01T09:00:01.200Z"],
                utc=True,
            ),
            "price": [100.0, 110.0],
            "size": [1.0, 1.0],
            "aggressor": ["B", "S"],
            "trade_id": ["t1", "t2"],
        }
    )
    marks = build_second_grid(
        quotes,
        trades=trades,
        start=pd.Timestamp("2026-01-01T09:00:01Z"),
        end=pd.Timestamp("2026-01-01T09:00:01Z"),
    )
    assert marks.loc[0, "last_price"] == 100
    assert marks.loc[0, "last_trade_id"] == "t1"
    assert marks.loc[0, "trade_age_seconds"] == 0.2


def test_split_trade_rows_with_same_market_facts_are_combined(tmp_path) -> None:
    path = tmp_path / "trades.parquet"
    pd.DataFrame(
        {
            "exchange_time": pd.to_datetime(["2026-01-01T09:00:00Z"] * 2, utc=True),
            "price": [100.0, 100.0],
            "size": [2.0, 3.0],
            "aggressor": ["B", "B"],
            "trade_id": ["t1", "t1"],
        }
    ).to_parquet(path, index=False)
    trades = read_trades(path)
    assert len(trades) == 1
    assert trades.loc[0, "size"] == 5
