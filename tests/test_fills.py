import pandas as pd
import pytest

from pnl_trace.fills import normalize_fills


def test_duplicate_fill_id_is_rejected() -> None:
    fills = pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z"],
            "account_id": ["A", "A"],
            "instrument_id": ["I", "I"],
            "side": ["BUY", "SELL"],
            "quantity": [1, 1],
            "price": [100, 101],
            "unique_exec_id": ["same", "same"],
        }
    )
    with pytest.raises(ValueError, match="Duplicate fill identifiers"):
        normalize_fills(fills)


def test_identifier_columns_remain_strings() -> None:
    fills = pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z"],
            "account_id": [123],
            "instrument_id": [16622479948898305146],
            "side": ["1"],
            "quantity": [1],
            "price": [100],
            "unique_exec_id": [456],
        }
    )
    normalized = normalize_fills(fills)
    assert str(normalized.loc[0, "account_id"]) == "123"
    assert str(normalized.loc[0, "unique_exec_id"]) == "456"
