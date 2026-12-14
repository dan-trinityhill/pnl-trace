"""Independent production PnL replay and comparison with Attila results."""

from __future__ import annotations

import json
import re
from datetime import UTC, date
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd
import plotly.graph_objects as go
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from plotly.subplots import make_subplots

from pnl_trace.attila_adapter import (
    AttilaRun,
    ExdivRun,
    combined_trace,
    load_attila_fills,
    load_attila_trace,
)
from pnl_trace.bass import validate_template_fills
from pnl_trace.database import PostgresSource
from pnl_trace.exdiv import validate_exdiv_fills
from pnl_trace.market_data import build_second_grid, read_quotes, read_trades
from pnl_trace.replay import replay_one_second


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_").lower()


def _clock_timestamp(trade_date: date, value: object) -> pd.Timestamp:
    """Convert Attila's ``HH:MM:SS+Timezone`` clock notation to UTC."""
    text = str(value)
    clock, separator, timezone = text.rpartition("+")
    if separator and timezone:
        return pd.Timestamp(f"{trade_date.isoformat()} {clock}", tz=timezone).tz_convert("UTC")
    return pd.to_datetime(f"{trade_date.isoformat()}T{text}", utc=True)


def _tick_paths(root: Path, base: str, symbol: str, trade_date: date) -> tuple[Path, Path]:
    token = trade_date.strftime("%Y%m%d")
    quote = root / "100_ms" / base / token / f"{symbol}.parquet"
    trade = root / "trades" / base / token / f"{symbol}.parquet"
    missing = [str(path) for path in (quote, trade) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing tick data: {missing}")
    return quote, trade


def _production_leg_trace(
    fills: pd.DataFrame,
    *,
    tick_root: Path,
    trade_date: date,
    start: pd.Timestamp,
    end: pd.Timestamp,
    fx_rate: float,
) -> pd.DataFrame:
    first = fills.iloc[0]
    symbol = str(first["instrument_symbol"])
    base = str(first["base"])
    if fills["point_value"].nunique() != 1 or fills["all_in_fee"].nunique() != 1:
        raise ValueError(f"Inconsistent reference data for {symbol}")
    quote_path, trade_path = _tick_paths(tick_root, base, symbol, trade_date)
    # Reading from the file's beginning lets the first comparison second inherit
    # an older observable quote/trade without looking into the future.
    quotes = read_quotes(quote_path, end=end)
    trades = read_trades(trade_path, end=end)
    marks = build_second_grid(quotes, start=start, end=end, trades=trades)
    replay = replay_one_second(
        fills,
        marks,
        point_value=float(first["point_value"]),
        fee_per_contract=float(first["all_in_fee"]),
        mark_method="ltp-waterfall",
    )
    replay.insert(1, "asset", base)
    replay.insert(2, "instrument_symbol", symbol)
    replay["gross_pnl_usd"] = replay["total_pnl_native"] * fx_rate
    # public.fee.all_in_fee is already an all-in USD amount per contract, as it
    # is in Attila; only price PnL requires the native-currency FX conversion.
    replay["cumulative_fees_usd"] = replay["cumulative_fees_native"]
    replay["net_pnl_usd"] = replay["gross_pnl_usd"] - replay["cumulative_fees_usd"]
    return replay


def _zero_production_trace(attila: pd.DataFrame) -> pd.DataFrame:
    timestamps = pd.DataFrame({"timestamp": sorted(attila["timestamp"].unique())})
    timestamps["gross_pnl_usd"] = 0.0
    timestamps["cumulative_fees_usd"] = 0.0
    timestamps["net_pnl_usd"] = 0.0
    timestamps["positions"] = "{}"
    return timestamps


def _combine_production(legs: pd.DataFrame) -> pd.DataFrame:
    pnl = legs.groupby("timestamp", as_index=False)[
        ["gross_pnl_usd", "cumulative_fees_usd", "net_pnl_usd"]
    ].sum(min_count=1)
    positions = (
        legs.pivot_table(index="timestamp", columns="asset", values="position", aggfunc="last")
        .sort_index()
        .ffill()
        .fillna(0.0)
    )
    positions["positions"] = positions.apply(
        lambda row: json.dumps({str(k): float(v) for k, v in row.items()}), axis=1
    )
    return pnl.merge(positions[["positions"]].reset_index(), on="timestamp", how="left")


def _revalue_closed_attila_trace(
    trace: pd.DataFrame,
    fills: pd.DataFrame,
    specs: pd.DataFrame,
    fx_rates: dict[str, dict[str, object]],
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Replace Attila's run-date FX with event-date FX while retaining its midpoint trace."""
    result = trace.copy()
    by_base = specs.set_index("base")
    audit = {}
    for asset, asset_fills in fills.groupby("asset", sort=True):
        asset_trace = result[result["asset"].eq(asset)]
        if asset_trace.empty:
            raise ValueError(f"Attila trace is missing filled asset {asset}")
        if float(asset_trace.iloc[-1]["position"]) != 0:
            raise ValueError(f"Cannot derive dated FX for non-flat Attila asset {asset}")
        spec = by_base.loc[asset]
        buys = asset_fills[asset_fills["side"].astype(str).str.upper().eq("BUY")]
        sells = asset_fills[asset_fills["side"].astype(str).str.upper().eq("SELL")]
        gross_native = (
            float((sells["price"] * sells["qty"]).sum())
            - float((buys["price"] * buys["qty"]).sum())
        ) * float(spec["point_value"])
        currency = str(spec["instrument_currency"])
        dated_fx = float(fx_rates[currency]["rate"])
        dated_gross_usd = gross_native * dated_fx
        engine_gross_usd = float(asset_trace.iloc[-1]["gross_pnl_usd"])
        if abs(engine_gross_usd) < 1e-12:
            if abs(dated_gross_usd) >= 1e-12:
                raise ValueError(f"Cannot infer Attila engine FX for {asset} from zero final PnL")
            multiplier = 1.0
            engine_fx = dated_fx
        else:
            multiplier = dated_gross_usd / engine_gross_usd
            engine_fx = engine_gross_usd / gross_native
        mask = result["asset"].eq(asset)
        result.loc[mask, "incremental_gross_usd"] *= multiplier
        result.loc[mask, "gross_pnl_usd"] *= multiplier
        result.loc[mask, "net_pnl_usd"] = (
            result.loc[mask, "gross_pnl_usd"] - result.loc[mask, "cumulative_fees_usd"]
        )
        audit[asset] = {
            "engine_fx": engine_fx,
            "dated_fx": dated_fx,
            "multiplier": multiplier,
        }
    return result, audit


def _comparison_table(production: pd.DataFrame, attila: pd.DataFrame) -> pd.DataFrame:
    actual = production.rename(
        columns={
            "gross_pnl_usd": "production_gross_usd",
            "cumulative_fees_usd": "production_fees_usd",
            "net_pnl_usd": "production_net_usd",
            "positions": "production_positions",
        }
    )
    simulated = attila.rename(
        columns={
            "gross_pnl_usd": "attila_gross_usd",
            "cumulative_fees_usd": "attila_fees_usd",
            "net_pnl_usd": "attila_net_usd",
            "positions": "attila_positions",
        }
    )
    result = pd.merge(actual, simulated, on="timestamp", how="outer").sort_values("timestamp")
    numeric = [column for column in result if column.endswith("_usd")]
    result[numeric] = result[numeric].ffill().fillna(0.0)
    result["net_difference_usd"] = result["production_net_usd"] - result["attila_net_usd"]
    return result.reset_index(drop=True)


def build_fill_comparison(
    production_fills: pd.DataFrame, attila_fills: pd.DataFrame
) -> pd.DataFrame:
    """Compare fills in one-second asset/side buckets without claiming a one-to-one match."""

    def aggregate(
        fills: pd.DataFrame,
        *,
        source: str,
        asset_column: str,
        quantity_column: str,
    ) -> pd.DataFrame:
        selected = fills[["timestamp", asset_column, "side", quantity_column, "price"]].copy()
        selected = selected.rename(columns={asset_column: "asset", quantity_column: "quantity"})
        selected["timestamp"] = pd.to_datetime(selected["timestamp"], utc=True).dt.floor("s")
        selected["side"] = selected["side"].astype(str).str.upper()
        selected["notional"] = selected["quantity"] * selected["price"]
        grouped = selected.groupby(["timestamp", "asset", "side"], as_index=False).agg(
            fill_count=("quantity", "size"),
            quantity=("quantity", "sum"),
            notional=("notional", "sum"),
        )
        grouped[f"{source}_vwap"] = grouped["notional"] / grouped["quantity"]
        return grouped.rename(
            columns={
                "fill_count": f"{source}_fill_count",
                "quantity": f"{source}_quantity",
            }
        ).drop(columns="notional")

    production = aggregate(
        production_fills,
        source="production",
        asset_column="base",
        quantity_column="quantity",
    )
    attila = aggregate(
        attila_fills,
        source="attila",
        asset_column="asset",
        quantity_column="qty",
    )
    comparison = pd.merge(
        production, attila, on=["timestamp", "asset", "side"], how="outer"
    ).sort_values(["timestamp", "asset", "side"], kind="stable")
    for column in (
        "production_fill_count",
        "production_quantity",
        "attila_fill_count",
        "attila_quantity",
    ):
        comparison[column] = comparison[column].fillna(0)
    comparison["production_fill_count"] = comparison["production_fill_count"].astype(int)
    comparison["attila_fill_count"] = comparison["attila_fill_count"].astype(int)
    comparison["quantity_difference"] = (
        comparison["production_quantity"] - comparison["attila_quantity"]
    )
    comparison["vwap_difference"] = comparison["production_vwap"] - comparison["attila_vwap"]
    return comparison[
        [
            "timestamp",
            "asset",
            "side",
            "production_fill_count",
            "production_quantity",
            "production_vwap",
            "attila_fill_count",
            "attila_quantity",
            "attila_vwap",
            "quantity_difference",
            "vwap_difference",
        ]
    ].reset_index(drop=True)


def _fill_positions(
    fills: pd.DataFrame,
    *,
    asset_column: str,
    quantity_column: str,
) -> pd.DataFrame:
    """Reconstruct positions directly from signed fills for position audit charts."""
    if fills.empty:
        return pd.DataFrame(columns=["timestamp", "asset", "position"])
    selected = fills[["timestamp", asset_column, "side", quantity_column]].copy()
    selected = selected.rename(columns={asset_column: "asset", quantity_column: "quantity"})
    selected["timestamp"] = pd.to_datetime(selected["timestamp"], utc=True)
    selected["side_sign"] = selected["side"].astype(str).str.upper().map({"BUY": 1.0, "SELL": -1.0})
    if selected["side_sign"].isna().any():
        sides = sorted(selected.loc[selected["side_sign"].isna(), "side"].astype(str).unique())
        raise ValueError(f"Unknown fill sides in position reconstruction: {sides}")
    selected["signed_quantity"] = selected["quantity"] * selected["side_sign"]
    positions = (
        selected.groupby(["timestamp", "asset"], as_index=False)["signed_quantity"]
        .sum()
        .sort_values(["asset", "timestamp"], kind="stable")
    )
    positions["position"] = positions.groupby("asset")["signed_quantity"].cumsum()
    return positions[["timestamp", "asset", "position"]].reset_index(drop=True)


def _draw_status_banner(
    figure: Figure, alerts: list[str] | None, *, x: float, y: float = 0.86
) -> None:
    """Put the same validation state on every Slack chart."""
    messages = [str(alert).strip() for alert in (alerts or []) if str(alert).strip()]
    if messages:
        label = "WARNING  |  " + "  |  ".join(messages)
        facecolor, edgecolor, textcolor = "#fff4d6", "#e0a100", "#7a4b00"
    else:
        label = "VALIDATED  |  complete inputs and flat Attila finish"
        facecolor, edgecolor, textcolor = "#e6f4ea", "#34a853", "#176b2c"
    figure.text(
        x,
        y,
        label,
        fontsize=9,
        color=textcolor,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": facecolor,
            "edgecolor": edgecolor,
        },
    )


def _write_position_slack_chart(
    production_fills: pd.DataFrame,
    attila_fills: pd.DataFrame,
    *,
    title: str,
    output: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    auction_times: list[pd.Timestamp],
    production_scope: str,
    alerts: list[str] | None = None,
) -> None:
    """Render fill-derived production and Attila positions for Slack review."""
    production = _fill_positions(production_fills, asset_column="base", quantity_column="quantity")
    attila = _fill_positions(attila_fills, asset_column="asset", quantity_column="qty")
    assets = sorted(set(production["asset"]) | set(attila["asset"]))
    if not assets:
        return

    figure = Figure(figsize=(16, 9), facecolor="#f7f8fa")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(
        len(assets),
        1,
        left=0.08,
        right=0.97,
        top=0.82,
        bottom=0.11,
        hspace=0.12,
    )
    axes = []
    final_values: list[str] = []
    for index, asset in enumerate(assets):
        axis = figure.add_subplot(grid[index], sharex=axes[0] if axes else None)
        axes.append(axis)
        for label, frame, color in (
            ("Production", production, "#1368ce"),
            ("Attila", attila, "#f28e2b"),
        ):
            events = frame[frame["asset"].eq(asset)].sort_values("timestamp")
            timestamps = [start, *events["timestamp"].tolist(), end]
            values = [0.0, *events["position"].astype(float).tolist()]
            values.append(values[-1])
            axis.step(timestamps, values, where="post", linewidth=2.3, label=label, color=color)
            final_values.append(f"{asset} {label}: {values[-1]:+,.0f}")
        for auction_time in auction_times:
            axis.axvline(auction_time, color="#7c8798", linestyle="--", linewidth=1.2, alpha=0.8)
        axis.axhline(0, color="#4e5968", linewidth=0.8)
        axis.set_facecolor("white")
        axis.grid(axis="y", color="#dfe3e8", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(colors="#4e5968")
        axis.set_ylabel(f"{asset}\ncontracts", color="#4e5968")
        if index == 0:
            axis.legend(loc="upper left", frameon=False, ncol=2)
        if index < len(assets) - 1:
            axis.tick_params(labelbottom=False)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=UTC))
    axes[-1].set_xlabel("Time (UTC)", color="#4e5968")

    figure.text(0.08, 0.945, title, fontsize=22, fontweight="bold", color="#18212f")
    figure.text(
        0.08,
        0.902,
        "Positions are reconstructed directly from signed fills; " + production_scope,
        fontsize=10,
        color="#687386",
    )
    _draw_status_banner(figure, alerts, x=0.08)
    figure.text(0.08, 0.04, "   |   ".join(final_values), fontsize=10, color="#4e5968")
    figure.savefig(output, dpi=120, facecolor=figure.get_facecolor())


def _write_chart(comparison: pd.DataFrame, title: str, output: Path) -> None:
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.08,
        subplot_titles=("Net PnL (USD)", "Production minus Attila (USD)"),
    )
    figure.add_trace(
        go.Scatter(
            x=comparison["timestamp"], y=comparison["production_net_usd"], name="Production"
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=comparison["timestamp"], y=comparison["attila_net_usd"], name="Attila"),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=comparison["timestamp"], y=comparison["net_difference_usd"], name="Difference"
        ),
        row=2,
        col=1,
    )
    figure.update_layout(title=title, template="plotly_white", hovermode="x unified", height=750)
    figure.write_html(output, include_plotlyjs=True)


def _money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def _write_slack_chart(
    comparison: pd.DataFrame,
    *,
    title: str,
    output: Path,
    production_fill_count: int,
    attila_fill_count: int,
    production_contract_count: float,
    attila_contract_count: float,
    auction_times: list[pd.Timestamp],
    subtitle: str = "Production uses LTP-waterfall marks; Attila uses its engine midpoint marks",
    alerts: list[str] | None = None,
) -> None:
    """Render a self-contained 16:9 PNG designed for an inline Slack preview."""
    final = comparison.iloc[-1]
    figure = Figure(figsize=(16, 9), facecolor="#f7f8fa")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(
        2, 1, height_ratios=[2.4, 1], left=0.07, right=0.97, top=0.69, bottom=0.10, hspace=0.12
    )
    equity = figure.add_subplot(grid[0])
    difference = figure.add_subplot(grid[1], sharex=equity)

    timestamps = pd.to_datetime(comparison["timestamp"], utc=True)
    production = comparison["production_net_usd"].to_numpy(dtype=float)
    attila = comparison["attila_net_usd"].to_numpy(dtype=float)
    delta = comparison["net_difference_usd"].to_numpy(dtype=float)
    equity.plot(timestamps, production, color="#1368ce", linewidth=2.4, label="Production")
    equity.plot(timestamps, attila, color="#f28e2b", linewidth=2.4, label="Attila")
    difference.plot(timestamps, delta, color="#4e5968", linewidth=1.8)
    difference.fill_between(timestamps, delta, 0, where=delta >= 0, color="#2ca02c", alpha=0.22)
    difference.fill_between(timestamps, delta, 0, where=delta < 0, color="#d62728", alpha=0.22)

    for auction_time in auction_times:
        for axis in (equity, difference):
            axis.axvline(auction_time, color="#7c8798", linestyle="--", linewidth=1.2, alpha=0.8)

    formatter = FuncFormatter(lambda value, _position: _money(value))
    for axis in (equity, difference):
        axis.set_facecolor("white")
        axis.yaxis.set_major_formatter(formatter)
        axis.grid(axis="y", color="#dfe3e8", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(colors="#4e5968")
    equity.set_ylabel("Cumulative net PnL", color="#4e5968")
    equity.legend(loc="upper left", frameon=False, ncol=2)
    difference.axhline(0, color="#4e5968", linewidth=0.8)
    difference.set_ylabel("Production − Attila", color="#4e5968")
    difference.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=UTC))
    difference.set_xlabel("Time (UTC)", color="#4e5968")
    equity.tick_params(labelbottom=False)

    figure.text(0.07, 0.945, title, fontsize=22, fontweight="bold", color="#18212f")
    figure.text(
        0.07,
        0.905,
        subtitle,
        fontsize=10,
        color="#687386",
    )
    _draw_status_banner(figure, alerts, x=0.07, y=0.74)
    cards = (
        ("PRODUCTION NET", _money(float(final["production_net_usd"]))),
        ("ATTILA NET", _money(float(final["attila_net_usd"]))),
        ("FINAL DIFFERENCE", _money(float(final["net_difference_usd"]))),
        (
            "FILLS / CONTRACTS",
            (
                f"{production_fill_count}/{attila_fill_count}  ·  "
                f"{production_contract_count:,.0f}/{attila_contract_count:,.0f}"
            ),
        ),
    )
    for x, (label, value) in zip((0.07, 0.30, 0.53, 0.76), cards, strict=True):
        figure.text(
            x,
            0.82,
            f"{label}\n{value}",
            fontsize=13,
            linespacing=1.5,
            color="#18212f",
            bbox={"boxstyle": "round,pad=0.65", "facecolor": "white", "edgecolor": "#dfe3e8"},
        )
    figure.text(
        0.97,
        0.03,
        "Fill values show Production / Attila",
        ha="right",
        fontsize=9,
        color="#687386",
    )
    figure.savefig(output, dpi=120, facecolor=figure.get_facecolor())


def _daily_comparison(comparisons: list[pd.DataFrame]) -> pd.DataFrame:
    """Sum template curves onto one union clock, carrying completed events forward."""
    joined: list[pd.DataFrame] = []
    for index, comparison in enumerate(comparisons):
        selected = comparison.set_index("timestamp")[["production_net_usd", "attila_net_usd"]]
        joined.append(selected.add_suffix(f"_{index}"))
    aligned = pd.concat(joined, axis=1).sort_index().ffill().fillna(0.0)
    production_columns = [column for column in aligned if column.startswith("production_net_usd_")]
    attila_columns = [column for column in aligned if column.startswith("attila_net_usd_")]
    daily = pd.DataFrame(
        {
            "timestamp": aligned.index,
            "production_net_usd": aligned[production_columns].sum(axis=1),
            "attila_net_usd": aligned[attila_columns].sum(axis=1),
        }
    )
    daily["net_difference_usd"] = daily["production_net_usd"] - daily["attila_net_usd"]
    return daily.reset_index(drop=True)


def compare_bass_day(
    *,
    trade_date: date,
    runs: list[AttilaRun],
    source: PostgresSource,
    tick_root: str | Path,
    output_root: str | Path,
    alerts: list[str] | None = None,
    alerts_by_uuid: dict[str, list[str]] | None = None,
) -> dict[str, object]:
    """Build one independent production-vs-Attila report per scheduled template."""
    all_fills = source.bass_fills(trade_date)
    scheduled_names = {name for run in runs for name in run.template.production_names}
    unexpected = (
        set(all_fills.get("template_name", pd.Series(dtype=str)).dropna()) - scheduled_names
    )
    if unexpected:
        raise ValueError(f"Production templates absent from this Attila job: {sorted(unexpected)}")
    unclassified = all_fills[~all_fills["template_name"].isin(scheduled_names)].copy()
    alerts_by_uuid = alerts_by_uuid or {}
    account_alerts = list(alerts or [])
    for run_alerts in alerts_by_uuid.values():
        account_alerts.extend(run_alerts)
    if not unclassified.empty:
        account_alerts.append(
            f"{len(unclassified)} production fills have no scheduled template assignment"
        )

    currencies = set(all_fills.get("instrument_currency", pd.Series(dtype=str)).dropna())
    fx_rates = source.fx_rates(trade_date, currencies)
    output_root = Path(output_root) / trade_date.isoformat()
    output_root.mkdir(parents=True, exist_ok=True)
    day_summary: dict[str, object] = {
        "trade_date": trade_date.isoformat(),
        "fx_assumption": "public.fx_rate is USD per native currency",
        "templates": {},
    }
    daily_comparisons: list[pd.DataFrame] = []
    daily_auction_times: list[pd.Timestamp] = []
    daily_attila_fills: list[pd.DataFrame] = []

    for run in runs:
        spec = run.template
        template_dir = output_root / _safe_name(spec.name)
        template_dir.mkdir(parents=True, exist_ok=True)
        fills = all_fills[all_fills["template_name"].isin(spec.production_names)].copy()
        validate_template_fills(fills, spec)
        production_names = sorted(fills["template_name"].dropna().unique())
        template_alerts = list(alerts or []) + list(alerts_by_uuid.get(run.uuid, []))
        for name in production_names:
            if name != spec.name:
                mapping_alert = f"Production template {name} compared with Attila {spec.name}"
                template_alerts.append(mapping_alert)
                if mapping_alert not in account_alerts:
                    account_alerts.append(mapping_alert)
        if not unclassified.empty:
            template_alerts.append(
                f"{len(unclassified)} production fills have no scheduled template assignment"
            )
        if fills.empty:
            template_alerts.append(f"no production fills for {spec.name}")
        fills.to_parquet(template_dir / "production_fills.parquet", index=False)
        attila_fills = load_attila_fills(run, trade_date)
        daily_attila_fills.append(attila_fills)
        attila_fills.to_parquet(template_dir / "attila_fills.parquet", index=False)
        build_fill_comparison(fills, attila_fills).to_parquet(
            template_dir / "fill_comparison.parquet", index=False
        )
        attila_legs = load_attila_trace(run)
        start = attila_legs["timestamp"].min()
        end = attila_legs["timestamp"].max()
        strategy_params = run.config.get("strategy_params", {})
        auction_time = pd.to_datetime(
            f"{trade_date.isoformat()}T{str(strategy_params.get('auction_time')).replace('+UTC', 'Z')}",
            utc=True,
        )
        # Write the fill-derived position audit before PnL validation so a stopped
        # or non-flat run still leaves a useful diagnostic for the operator.
        _write_position_slack_chart(
            fills,
            attila_fills,
            title=f"{spec.name}  |  POSITION COMPARISON  |  {trade_date.isoformat()}",
            output=template_dir / "position_comparison_slack.png",
            start=start,
            end=end,
            auction_times=[auction_time],
            production_scope="production includes labelled template fills only",
            alerts=template_alerts,
        )
        specs = source.instrument_specs(set(attila_fills["asset"].astype(str)))
        attila_legs, attila_fx_audit = _revalue_closed_attila_trace(
            attila_legs, attila_fills, specs, fx_rates
        )
        attila = combined_trace(attila_legs)

        production_legs: list[pd.DataFrame] = []
        for _symbol, instrument_fills in fills.groupby("instrument_symbol", sort=True):
            first = instrument_fills.iloc[0]
            currency = str(first["instrument_currency"])
            production_legs.append(
                _production_leg_trace(
                    instrument_fills,
                    tick_root=Path(tick_root),
                    trade_date=trade_date,
                    start=start,
                    end=end,
                    fx_rate=float(fx_rates[currency]["rate"]),
                )
            )
        if production_legs:
            production_leg_frame = pd.concat(production_legs, ignore_index=True)
            production = _combine_production(production_leg_frame)
            production_leg_frame.to_parquet(template_dir / "production_legs.parquet", index=False)
            status = "compared"
        else:
            production = _zero_production_trace(attila)
            status = "no_production_fills"

        comparison = _comparison_table(production, attila)
        production.to_parquet(template_dir / "production_trace.parquet", index=False)
        attila_legs.to_parquet(template_dir / "attila_legs.parquet", index=False)
        attila.to_parquet(template_dir / "attila_trace.parquet", index=False)
        comparison.to_parquet(template_dir / "comparison.parquet", index=False)
        _write_chart(comparison, f"{spec.name} — {trade_date}", template_dir / "comparison.html")

        final = comparison.iloc[-1]
        summary = {
            "status": status,
            "template_group_name": spec.group,
            "template_name": spec.name,
            "production_template_names": production_names,
            "attila_uuid": run.uuid,
            "production_fill_count": len(fills),
            "production_contract_count": float(fills["quantity"].sum()) if not fills.empty else 0.0,
            "attila_fill_count": len(attila_fills),
            "attila_contract_count": float(attila_fills["qty"].sum()),
            "production_gross_usd": float(final["production_gross_usd"]),
            "production_fees_usd": float(final["production_fees_usd"]),
            "production_net_usd": float(final["production_net_usd"]),
            "attila_gross_usd": float(final["attila_gross_usd"]),
            "attila_fees_usd": float(final["attila_fees_usd"]),
            "attila_net_usd": float(final["attila_net_usd"]),
            "net_difference_usd": float(final["net_difference_usd"]),
            "fx": {
                currency: {"rate": values["rate"], "date": str(values["date"])}
                for currency, values in fx_rates.items()
                if currency in set(fills.get("instrument_currency", pd.Series(dtype=str)))
            },
            "attila_fx_revaluation": attila_fx_audit,
            "alerts": template_alerts,
        }
        (template_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        _write_slack_chart(
            comparison,
            title=f"{spec.name}  |  {trade_date.isoformat()}",
            output=template_dir / "comparison_slack.png",
            production_fill_count=summary["production_fill_count"],
            attila_fill_count=summary["attila_fill_count"],
            production_contract_count=summary["production_contract_count"],
            attila_contract_count=summary["attila_contract_count"],
            auction_times=[auction_time],
            alerts=template_alerts,
        )
        daily_comparisons.append(comparison)
        daily_auction_times.append(auction_time)
        day_summary["templates"][spec.name] = summary

    # Template labels are absent after manual intervention, so the daily account
    # comparison must be reconstructed from every BASS fill rather than by summing
    # only the labelled template curves.
    all_fills.to_parquet(output_root / "production_fills.parquet", index=False)
    unclassified.to_parquet(output_root / "unclassified_fills.parquet", index=False)
    all_attila_fills = pd.concat(daily_attila_fills, ignore_index=True)
    all_attila_fills.to_parquet(output_root / "attila_fills.parquet", index=False)
    build_fill_comparison(all_fills, all_attila_fills).to_parquet(
        output_root / "fill_comparison.parquet", index=False
    )

    labelled_daily = _daily_comparison(daily_comparisons)
    start = labelled_daily["timestamp"].min()
    end = labelled_daily["timestamp"].max()
    account_legs = []
    for _symbol, instrument_fills in all_fills.groupby("instrument_symbol", sort=True):
        currency = str(instrument_fills.iloc[0]["instrument_currency"])
        account_legs.append(
            _production_leg_trace(
                instrument_fills,
                tick_root=Path(tick_root),
                trade_date=trade_date,
                start=start,
                end=end,
                fx_rate=float(fx_rates[currency]["rate"]),
            )
        )
    account_leg_frame = pd.concat(account_legs, ignore_index=True)
    account_production = _combine_production(account_leg_frame)
    account_leg_frame.to_parquet(output_root / "production_legs.parquet", index=False)
    account_production.to_parquet(output_root / "production_trace.parquet", index=False)
    _write_position_slack_chart(
        all_fills,
        all_attila_fills,
        title=f"BASS ACCOUNT  |  POSITION COMPARISON  |  {trade_date.isoformat()}",
        output=output_root / "daily_position_comparison.png",
        start=start,
        end=end,
        auction_times=daily_auction_times,
        production_scope="production includes every BASS account fill, including null templates",
        alerts=account_alerts,
    )
    daily = pd.merge(
        account_production[["timestamp", "net_pnl_usd"]].rename(
            columns={"net_pnl_usd": "production_net_usd"}
        ),
        labelled_daily[["timestamp", "attila_net_usd"]],
        on="timestamp",
        how="outer",
    ).sort_values("timestamp")
    daily[["production_net_usd", "attila_net_usd"]] = (
        daily[["production_net_usd", "attila_net_usd"]].ffill().fillna(0.0)
    )
    daily["net_difference_usd"] = daily["production_net_usd"] - daily["attila_net_usd"]
    daily = daily.reset_index(drop=True)
    daily.to_parquet(output_root / "daily_comparison.parquet", index=False)
    template_summaries = list(day_summary["templates"].values())
    final = daily.iloc[-1]
    day_summary.update(
        production_account_fill_count=len(all_fills),
        production_account_contract_count=float(all_fills["quantity"].sum()),
        unclassified_fill_count=len(unclassified),
        unclassified_contract_count=float(unclassified["quantity"].sum()),
        production_account_net_usd=float(final["production_net_usd"]),
        attila_daily_net_usd=float(final["attila_net_usd"]),
        net_difference_usd=float(final["net_difference_usd"]),
        alerts=account_alerts,
    )
    _write_slack_chart(
        daily,
        title=f"BASS daily comparison  |  {trade_date.isoformat()}",
        output=output_root / "daily_comparison.png",
        production_fill_count=len(all_fills),
        attila_fill_count=len(all_attila_fills),
        production_contract_count=float(all_fills["quantity"].sum()),
        attila_contract_count=sum(item["attila_contract_count"] for item in template_summaries),
        auction_times=daily_auction_times,
        subtitle=("Production includes all BASS account fills; Attila uses engine midpoint marks"),
        alerts=account_alerts,
    )

    (output_root / "summary.json").write_text(
        json.dumps(day_summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return day_summary


def compare_exdiv_day(
    *,
    trade_date: date,
    run: ExdivRun,
    source: PostgresSource,
    tick_root: str | Path,
    output_root: str | Path,
    alerts: list[str] | None = None,
) -> dict[str, object]:
    """Build one account-level production-versus-Attila report for EXDIV."""
    fills = source.exdiv_fills(trade_date)
    if fills.empty:
        raise ValueError(f"No EXDIV production fills for {trade_date}")
    validate_exdiv_fills(fills)
    chart_alerts = list(alerts or [])
    null_templates = int(fills["template_name"].isna().sum())
    if null_templates:
        chart_alerts.append(f"{null_templates} production fills have null template_name")

    output_dir = Path(output_root) / trade_date.isoformat()
    output_dir.mkdir(parents=True, exist_ok=True)

    fills.to_parquet(output_dir / "production_fills.parquet", index=False)
    attila_fills = load_attila_fills(run, trade_date)
    specs = source.instrument_specs(set(attila_fills["asset"].astype(str)))
    currencies = set(fills["instrument_currency"].dropna().astype(str)).union(
        specs["instrument_currency"].dropna().astype(str)
    )
    fx_rates = source.fx_rates(trade_date, currencies)
    attila_fills.to_parquet(output_dir / "attila_fills.parquet", index=False)
    build_fill_comparison(fills, attila_fills).to_parquet(
        output_dir / "fill_comparison.parquet", index=False
    )

    attila_legs = load_attila_trace(run)
    attila_legs, attila_fx_audit = _revalue_closed_attila_trace(
        attila_legs, attila_fills, specs, fx_rates
    )
    attila = combined_trace(attila_legs)
    start = attila["timestamp"].min()
    end = attila["timestamp"].max()
    production_legs = []
    for _symbol, instrument_fills in fills.groupby("instrument_symbol", sort=True):
        currency = str(instrument_fills.iloc[0]["instrument_currency"])
        production_legs.append(
            _production_leg_trace(
                instrument_fills,
                tick_root=Path(tick_root),
                trade_date=trade_date,
                start=start,
                end=end,
                fx_rate=float(fx_rates[currency]["rate"]),
            )
        )
    production_leg_frame = pd.concat(production_legs, ignore_index=True)
    production = _combine_production(production_leg_frame)
    comparison = _comparison_table(production, attila)

    production_leg_frame.to_parquet(output_dir / "production_legs.parquet", index=False)
    production.to_parquet(output_dir / "production_trace.parquet", index=False)
    attila_legs.to_parquet(output_dir / "attila_legs.parquet", index=False)
    attila.to_parquet(output_dir / "attila_trace.parquet", index=False)
    comparison.to_parquet(output_dir / "comparison.parquet", index=False)
    _write_chart(comparison, f"EXDIV — {trade_date}", output_dir / "comparison.html")

    final = comparison.iloc[-1]
    params = run.config.get("strategy_params", {})
    marker_times = []
    for key in ("start_time", "end_time"):
        value = params.get(key)
        if value:
            marker_times.append(_clock_timestamp(trade_date, value))
    summary = {
        "status": "compared",
        "trade_date": trade_date.isoformat(),
        "account_name": "EXDIV",
        "template_names": sorted(fills["template_name"].dropna().astype(str).unique()),
        "attila_uuid": run.uuid,
        "production_fill_count": len(fills),
        "production_contract_count": float(fills["quantity"].sum()),
        "attila_fill_count": len(attila_fills),
        "attila_contract_count": float(attila_fills["qty"].sum()),
        "production_gross_usd": float(final["production_gross_usd"]),
        "production_fees_usd": float(final["production_fees_usd"]),
        "production_net_usd": float(final["production_net_usd"]),
        "attila_gross_usd": float(final["attila_gross_usd"]),
        "attila_fees_usd": float(final["attila_fees_usd"]),
        "attila_net_usd": float(final["attila_net_usd"]),
        "net_difference_usd": float(final["net_difference_usd"]),
        "fx_assumption": "public.fx_rate is USD per native currency",
        "attila_fx_revaluation": attila_fx_audit,
        "alerts": chart_alerts,
        "fx": {
            currency: {"rate": values["rate"], "date": str(values["date"])}
            for currency, values in fx_rates.items()
            if currency in currencies
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_slack_chart(
        comparison,
        title=f"EXDIV comparison  |  {trade_date.isoformat()}",
        output=output_dir / "comparison_slack.png",
        production_fill_count=summary["production_fill_count"],
        attila_fill_count=summary["attila_fill_count"],
        production_contract_count=summary["production_contract_count"],
        attila_contract_count=summary["attila_contract_count"],
        auction_times=marker_times,
        subtitle=(
            "Production uses LTP-waterfall marks; Attila midpoint marks are revalued "
            "with event-date FX"
        ),
        alerts=chart_alerts,
    )
    _write_position_slack_chart(
        fills,
        attila_fills,
        title=f"EXDIV  |  POSITION COMPARISON  |  {trade_date.isoformat()}",
        output=output_dir / "position_comparison_slack.png",
        start=start,
        end=end,
        auction_times=marker_times,
        production_scope="production includes every EXDIV account fill",
        alerts=chart_alerts,
    )
    return summary
