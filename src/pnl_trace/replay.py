"""Deterministic average-open P&L replay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PositionState:
    quantity: float = 0.0
    average_open_price: float = np.nan
    realized_pnl: float = 0.0


def apply_fill(
    state: PositionState,
    *,
    signed_quantity: float,
    price: float,
    point_value: float,
) -> PositionState:
    """Apply one fill using deterministic average-open position accounting."""
    if signed_quantity == 0:
        raise ValueError("A fill cannot have zero signed quantity")

    old_qty = state.quantity
    old_avg = state.average_open_price
    fill_sign = np.sign(signed_quantity)
    old_sign = np.sign(old_qty)

    if old_qty == 0 or old_sign == fill_sign:
        old_abs = abs(old_qty)
        fill_abs = abs(signed_quantity)
        new_qty = old_qty + signed_quantity
        new_avg = (
            price
            if old_qty == 0
            else ((old_avg * old_abs) + (price * fill_abs)) / (old_abs + fill_abs)
        )
        return PositionState(new_qty, float(new_avg), state.realized_pnl)

    close_qty = min(abs(old_qty), abs(signed_quantity))
    realized_change = close_qty * (price - old_avg) * old_sign * point_value
    new_qty = old_qty + signed_quantity

    if new_qty == 0:
        new_avg = np.nan
    elif np.sign(new_qty) == old_sign:
        new_avg = old_avg
    else:
        new_avg = price

    return PositionState(
        float(new_qty),
        float(new_avg) if not np.isnan(new_avg) else np.nan,
        float(state.realized_pnl + realized_change),
    )


def _select_mark(
    mark: dict[str, object],
    *,
    position: float,
    mark_method: str,
) -> tuple[float, str]:
    """Select a P/L price and label from one historical market state."""
    bid = mark.get("bid_price")
    ask = mark.get("ask_price")
    last = mark.get("last_price")
    has_bid = pd.notna(bid)
    has_ask = pd.notna(ask)
    has_last = pd.notna(last)

    if mark_method == "midpoint":
        if has_bid and has_ask:
            return (float(bid) + float(ask)) / 2.0, "Midpoint"
        return np.nan, "Unavailable"

    if mark_method == "liquidation":
        if position > 0 and has_bid:
            return float(bid), "Bid"
        if position < 0 and has_ask:
            return float(ask), "Ask"
        if position == 0 and has_bid and has_ask:
            return (float(bid) + float(ask)) / 2.0, "Midpoint"
        return np.nan, "Unavailable"

    # Reproduce the observable portion of TT's LTP Waterfall. The local data
    # supplies Last/Bid/Ask but not indicative, settlement or closing prices.
    if has_last and has_bid and has_ask:
        if float(bid) <= float(last) <= float(ask):
            return float(last), "Last"
        return (float(bid) + float(ask)) / 2.0, "Midpoint"
    if has_last and has_bid:
        return (float(last), "Last") if float(last) >= float(bid) else (float(bid), "Bid")
    if has_last and has_ask:
        return (float(last), "Last") if float(last) <= float(ask) else (float(ask), "Ask")
    if has_last:
        return float(last), "Last"
    if has_bid:
        return float(bid), "Bid"
    if has_ask:
        return float(ask), "Ask"
    return np.nan, "Unavailable"


def replay_one_second(
    fills: pd.DataFrame,
    marks: pd.DataFrame,
    *,
    point_value: float,
    fee_per_contract: float = 0.0,
    mark_method: str = "midpoint",
    maximum_mark_age_seconds: float | None = None,
    maximum_quote_age_seconds: float | None = None,
    maximum_trade_age_seconds: float | None = None,
) -> pd.DataFrame:
    """Replay a single account/instrument stream onto one-second quote marks."""
    if fills.empty:
        raise ValueError("Cannot replay an empty fill stream")
    if point_value <= 0:
        raise ValueError("point_value must be positive")
    if fee_per_contract < 0:
        raise ValueError("fee_per_contract cannot be negative")
    if mark_method not in {"midpoint", "liquidation", "ltp-waterfall"}:
        raise ValueError("mark_method must be 'midpoint', 'liquidation' or 'ltp-waterfall'")
    if mark_method == "ltp-waterfall" and (
        "last_price" not in marks.columns or marks["last_price"].isna().all()
    ):
        raise ValueError("ltp-waterfall requires historical market trades")
    if maximum_quote_age_seconds is not None and maximum_mark_age_seconds is not None:
        raise ValueError(
            "Use maximum_quote_age_seconds or the legacy maximum_mark_age_seconds, not both"
        )
    if maximum_quote_age_seconds is None:
        maximum_quote_age_seconds = maximum_mark_age_seconds

    fills = fills.sort_values(["timestamp", "unique_exec_id"], kind="stable")
    marks = marks.sort_values("timestamp", kind="stable").copy()
    state = PositionState()
    fill_index = 0
    fill_records = fills.to_dict("records")
    output: list[dict[str, object]] = []
    cumulative_fees = 0.0

    for mark in marks.to_dict("records"):
        timestamp = mark["timestamp"]
        while fill_index < len(fill_records) and fill_records[fill_index]["timestamp"] <= timestamp:
            fill = fill_records[fill_index]
            state = apply_fill(
                state,
                signed_quantity=float(fill["signed_quantity"]),
                price=float(fill["price"]),
                point_value=point_value,
            )
            # Fees are charged per executed contract, including contracts used
            # to close or reverse a position.
            cumulative_fees += abs(float(fill["signed_quantity"])) * fee_per_contract
            fill_index += 1

        mark_price, pnl_price_type = _select_mark(
            mark,
            position=state.quantity,
            mark_method=mark_method,
        )
        quote_age = mark.get("quote_age_seconds", mark.get("mark_age_seconds"))
        trade_age = mark.get("trade_age_seconds")
        quote_is_stale = bool(
            maximum_quote_age_seconds is not None
            and pd.notna(quote_age)
            and float(quote_age) > maximum_quote_age_seconds
        )
        trade_is_stale = bool(
            maximum_trade_age_seconds is not None
            and pd.notna(trade_age)
            and float(trade_age) > maximum_trade_age_seconds
        )
        mark_is_stale = quote_is_stale or (pnl_price_type == "Last" and trade_is_stale)
        if state.quantity == 0:
            unrealized = 0.0
        elif pd.isna(mark_price) or mark_is_stale:
            unrealized = np.nan
        else:
            unrealized = (
                state.quantity * (float(mark_price) - state.average_open_price) * point_value
            )

        output.append(
            {
                **mark,
                "position": state.quantity,
                "average_open_price": state.average_open_price,
                "realized_pnl_native": state.realized_pnl,
                "unrealized_pnl_native": unrealized,
                "total_pnl_native": state.realized_pnl + unrealized,
                "cumulative_fees_native": cumulative_fees,
                "net_pnl_native": state.realized_pnl + unrealized - cumulative_fees,
                "mark_price": mark_price,
                "pnl_price_type": pnl_price_type,
                "quote_is_stale": quote_is_stale,
                "trade_is_stale": trade_is_stale,
                "mark_is_stale": mark_is_stale,
            }
        )

    return pd.DataFrame(output)
