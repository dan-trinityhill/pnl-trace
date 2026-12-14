"""Replay output controls."""

from __future__ import annotations

import pandas as pd


def validate_flat_finish(replay: pd.DataFrame, *, tolerance: float = 1e-9) -> None:
    """Require the final position to be flat."""
    if replay.empty:
        raise ValueError("Replay output is empty")
    final_position = float(replay.iloc[-1]["position"])
    if abs(final_position) > tolerance:
        raise ValueError(f"Final position is not flat: {final_position}")


def validation_summary(replay: pd.DataFrame) -> dict[str, object]:
    """Return concise replay control totals."""
    if replay.empty:
        raise ValueError("Replay output is empty")
    final = replay.iloc[-1]
    return {
        "rows": len(replay),
        "start": replay["timestamp"].min().isoformat(),
        "end": replay["timestamp"].max().isoformat(),
        "final_position": float(final["position"]),
        "final_realized_pnl_native": float(final["realized_pnl_native"]),
        "maximum_absolute_position": float(replay["position"].abs().max()),
        "stale_mark_rows": int(replay["mark_is_stale"].sum()),
        "missing_total_pnl_rows": int(replay["total_pnl_native"].isna().sum()),
    }
