"""Historical quote/trade loading and no-lookahead one-second marking."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_QUOTE_COLUMNS = {
    "bucket_time",
    "exchange_time",
    "is_valid",
    "bid_price",
    "ask_price",
}

REQUIRED_TRADE_COLUMNS = {
    "exchange_time",
    "price",
    "size",
    "aggressor",
    "trade_id",
}


def read_quotes(
    path: str | Path,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Read valid quotes from one Parquet file, retaining one-sided states."""
    path = Path(path)
    columns = sorted(REQUIRED_QUOTE_COLUMNS)
    filters = []
    if start is not None:
        filters.append(("bucket_time", ">=", pd.Timestamp(start).to_pydatetime()))
    if end is not None:
        filters.append(("bucket_time", "<=", pd.Timestamp(end).to_pydatetime()))

    quotes = pd.read_parquet(path, columns=columns, filters=filters or None)
    missing = REQUIRED_QUOTE_COLUMNS - set(quotes.columns)
    if missing:
        raise ValueError(f"Missing required quote columns: {sorted(missing)}")

    quotes["bucket_time"] = pd.to_datetime(quotes["bucket_time"], utc=True, errors="raise")
    quotes["exchange_time"] = pd.to_datetime(quotes["exchange_time"], utc=True, errors="coerce")
    quotes = quotes[
        quotes["is_valid"].fillna(False)
        & (quotes["bid_price"].notna() | quotes["ask_price"].notna())
    ].copy()
    if quotes.empty:
        raise ValueError(f"No valid quotes in {path}")
    two_sided = quotes["bid_price"].notna() & quotes["ask_price"].notna()
    if (quotes.loc[two_sided, "bid_price"] > quotes.loc[two_sided, "ask_price"]).any():
        raise ValueError(f"Crossed quotes found in {path}")

    return (
        quotes.sort_values(["bucket_time", "exchange_time"], kind="stable")
        .drop_duplicates("bucket_time", keep="last")
        .reset_index(drop=True)
    )


def read_trades(
    path: str | Path,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Read and validate market-wide trade prints from one Parquet file."""
    path = Path(path)
    columns = sorted(REQUIRED_TRADE_COLUMNS)
    filters = []
    if start is not None:
        filters.append(("exchange_time", ">=", pd.Timestamp(start).to_pydatetime()))
    if end is not None:
        filters.append(("exchange_time", "<=", pd.Timestamp(end).to_pydatetime()))

    trades = pd.read_parquet(path, columns=columns, filters=filters or None)
    missing = REQUIRED_TRADE_COLUMNS - set(trades.columns)
    if missing:
        raise ValueError(f"Missing required trade columns: {sorted(missing)}")
    if trades.empty:
        raise ValueError(f"No trades in {path}")

    trades["exchange_time"] = pd.to_datetime(trades["exchange_time"], utc=True, errors="raise")
    trades["price"] = pd.to_numeric(trades["price"], errors="raise").astype(float)
    trades["size"] = pd.to_numeric(trades["size"], errors="raise").astype(float)
    trades["trade_id"] = trades["trade_id"].astype("string")
    trades["aggressor"] = trades["aggressor"].astype("string")

    if trades[["exchange_time", "price", "trade_id"]].isna().any().any():
        raise ValueError(f"Null time, price or trade_id in {path}")
    if (trades["price"] <= 0).any():
        raise ValueError(f"Non-positive trade price in {path}")
    if (trades["size"] <= 0).any():
        raise ValueError(f"Non-positive trade size in {path}")
    duplicate = trades["trade_id"].duplicated(keep=False)
    if duplicate.any():
        duplicated = trades.loc[duplicate]
        # The feed can split one exchange event into multiple size rows with the
        # same ID, timestamp, price and aggressor. They represent one observable
        # Last price, so combine their size. A reused ID with conflicting market
        # facts is still rejected because its ordering would be ambiguous.
        facts_per_id = duplicated.groupby("trade_id")[
            ["exchange_time", "price", "aggressor"]
        ].nunique()
        if (facts_per_id > 1).any(axis=None):
            sample = facts_per_id[(facts_per_id > 1).any(axis=1)].head(10).index.tolist()
            raise ValueError(f"Conflicting duplicate market trade IDs in {path}: {sample}")
        trades = trades.groupby(
            ["exchange_time", "price", "aggressor", "trade_id"],
            as_index=False,
            dropna=False,
        )["size"].sum()

    return trades.sort_values(["exchange_time", "trade_id"], kind="stable").reset_index(drop=True)


def build_second_grid(
    quotes: pd.DataFrame,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    trades: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build one-second market states using backward matching only."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("Replay start and end must be timezone-aware")
    start = start.tz_convert("UTC").as_unit("ns").ceil("s")
    end = end.tz_convert("UTC").as_unit("ns").ceil("s")
    if start > end:
        raise ValueError("Replay start is after replay end")

    seconds = pd.DataFrame({"timestamp": pd.date_range(start, end, freq="1s", tz="UTC")})
    seconds["timestamp"] = seconds["timestamp"].astype("datetime64[ns, UTC]")
    source = (
        quotes[["bucket_time", "exchange_time", "bid_price", "ask_price"]]
        .sort_values("bucket_time")
        .copy()
    )
    source["bucket_time"] = source["bucket_time"].astype("datetime64[ns, UTC]")
    marks = pd.merge_asof(
        seconds,
        source,
        left_on="timestamp",
        right_on="bucket_time",
        direction="backward",
        allow_exact_matches=True,
    )
    marks["mid_price"] = (marks["bid_price"] + marks["ask_price"]) / 2.0
    marks["quote_age_seconds"] = (marks["timestamp"] - marks["exchange_time"]).dt.total_seconds()
    # Backward-compatible alias used by the initial replay output.
    marks["mark_age_seconds"] = marks["quote_age_seconds"]

    if trades is not None:
        trade_source = (
            trades[["exchange_time", "price", "size", "aggressor", "trade_id"]]
            .rename(
                columns={
                    "exchange_time": "last_trade_time",
                    "price": "last_price",
                    "size": "last_trade_size",
                    "aggressor": "last_trade_aggressor",
                    "trade_id": "last_trade_id",
                }
            )
            .copy()
        )
        trade_source["last_trade_time"] = trade_source["last_trade_time"].astype(
            "datetime64[ns, UTC]"
        )
        marks = pd.merge_asof(
            marks.sort_values("timestamp"),
            trade_source.sort_values("last_trade_time"),
            left_on="timestamp",
            right_on="last_trade_time",
            direction="backward",
            allow_exact_matches=True,
        )
        marks["trade_age_seconds"] = (
            marks["timestamp"] - marks["last_trade_time"]
        ).dt.total_seconds()
    else:
        marks["last_trade_time"] = pd.NaT
        marks["last_price"] = float("nan")
        marks["last_trade_size"] = float("nan")
        marks["last_trade_aggressor"] = pd.NA
        marks["last_trade_id"] = pd.NA
        marks["trade_age_seconds"] = float("nan")
    return marks


def quote_summary(path: str | Path) -> dict[str, object]:
    """Return basic validation metrics for a quote file."""
    quotes = read_quotes(path)
    gaps = quotes["bucket_time"].diff().dt.total_seconds().dropna()
    return {
        "path": str(Path(path)),
        "rows": len(quotes),
        "two_sided_rows": int((quotes["bid_price"].notna() & quotes["ask_price"].notna()).sum()),
        "first_bucket": quotes["bucket_time"].min().isoformat(),
        "last_bucket": quotes["bucket_time"].max().isoformat(),
        "maximum_gap_seconds": float(gaps.max()) if not gaps.empty else 0.0,
    }


def trade_summary(path: str | Path) -> dict[str, object]:
    """Return basic validation metrics for a market-trade file."""
    trades = read_trades(path)
    gaps = trades["exchange_time"].diff().dt.total_seconds().dropna()
    return {
        "path": str(Path(path)),
        "rows": len(trades),
        "first_trade": trades["exchange_time"].min().isoformat(),
        "last_trade": trades["exchange_time"].max().isoformat(),
        "maximum_gap_seconds": float(gaps.max()) if not gaps.empty else 0.0,
        "unique_trade_ids": int(trades["trade_id"].nunique()),
    }
