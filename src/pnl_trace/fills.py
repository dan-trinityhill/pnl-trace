"""Canonical fill loading and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_FILL_COLUMNS = {
    "timestamp",
    "account_id",
    "instrument_id",
    "side",
    "quantity",
    "price",
    "unique_exec_id",
}

SIDE_MAP = {
    "BUY": 1,
    "B": 1,
    "1": 1,
    "SELL": -1,
    "S": -1,
    "2": -1,
}


def read_fills(path: str | Path) -> pd.DataFrame:
    """Read canonical fills from CSV or Parquet and validate their schema."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        fills = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        fills = pd.read_csv(
            path,
            dtype={
                "account_id": "string",
                "instrument_id": "string",
                "unique_exec_id": "string",
            },
        )
    else:
        raise ValueError(f"Unsupported fills format: {path.suffix}")
    return normalize_fills(fills)


def normalize_fills(fills: pd.DataFrame) -> pd.DataFrame:
    """Return sorted canonical fills with signed quantities."""
    missing = REQUIRED_FILL_COLUMNS - set(fills.columns)
    if missing:
        raise ValueError(f"Missing required fill columns: {sorted(missing)}")

    result = fills.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, errors="raise")
    result["account_id"] = result["account_id"].astype("string")
    result["instrument_id"] = result["instrument_id"].astype("string")
    result["unique_exec_id"] = result["unique_exec_id"].astype("string")
    result["quantity"] = pd.to_numeric(result["quantity"], errors="raise").astype(float)
    result["price"] = pd.to_numeric(result["price"], errors="raise").astype(float)
    result["side"] = result["side"].astype("string").str.strip().str.upper()
    result["side_sign"] = result["side"].map(SIDE_MAP)

    if result["side_sign"].isna().any():
        bad = sorted(result.loc[result["side_sign"].isna(), "side"].dropna().unique())
        raise ValueError(f"Unrecognized fill sides: {bad}")
    if (result["quantity"] <= 0).any():
        raise ValueError("Fill quantities must be positive incremental quantities")
    if result[["account_id", "instrument_id", "unique_exec_id"]].isna().any().any():
        raise ValueError("Fill identifiers cannot be null")

    duplicate_key = ["account_id", "instrument_id", "unique_exec_id"]
    duplicate = result.duplicated(duplicate_key, keep=False)
    if duplicate.any():
        sample = result.loc[duplicate, duplicate_key].head(10).to_dict("records")
        raise ValueError(f"Duplicate fill identifiers found: {sample}")

    result["signed_quantity"] = result["quantity"] * result["side_sign"].astype(int)
    return result.sort_values(["timestamp", "unique_exec_id"], kind="stable").reset_index(drop=True)


def select_fill_stream(
    fills: pd.DataFrame,
    *,
    account_id: str,
    instrument_id: str,
) -> pd.DataFrame:
    """Select one account/instrument stream from normalized fills."""
    selected = fills[
        (fills["account_id"] == str(account_id)) & (fills["instrument_id"] == str(instrument_id))
    ].copy()
    if selected.empty:
        raise ValueError(f"No fills for account_id={account_id!r}, instrument_id={instrument_id!r}")
    return selected.reset_index(drop=True)
