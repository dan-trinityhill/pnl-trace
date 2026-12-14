"""Command-line interface for PnL Trace."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

import pandas as pd

from pnl_trace.attila_adapter import (
    discover_exdiv_run,
    discover_runs,
    resolve_exdiv_job_dir,
    resolve_job_dir,
)
from pnl_trace.comparison import compare_bass_day, compare_exdiv_day
from pnl_trace.daily import previous_weekday, publish_daily_charts, run_daily
from pnl_trace.database import DatabaseConfig, PostgresSource
from pnl_trace.fills import read_fills, select_fill_stream
from pnl_trace.live_parameters import condense_joined_udv_csv
from pnl_trace.market_data import (
    build_second_grid,
    quote_summary,
    read_quotes,
    read_trades,
    trade_summary,
)
from pnl_trace.replay import replay_one_second
from pnl_trace.slack import SlackClient, SlackDeliveryError
from pnl_trace.validation import validate_flat_finish, validation_summary


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        frame.to_parquet(path, index=False)
    elif path.suffix.lower() == ".csv":
        frame.to_csv(path, index=False)
    else:
        raise ValueError("Output must end in .parquet or .csv")


def _validate_quotes(args: argparse.Namespace) -> int:
    print(json.dumps(quote_summary(args.quotes), indent=2))
    return 0


def _validate_trades(args: argparse.Namespace) -> int:
    print(json.dumps(trade_summary(args.trades), indent=2))
    return 0


def _replay(args: argparse.Namespace) -> int:
    fills = select_fill_stream(
        read_fills(args.fills),
        account_id=args.account_id,
        instrument_id=args.instrument_id,
    )
    start = (
        pd.to_datetime(args.start, utc=True) if args.start else fills["timestamp"].min().floor("D")
    )
    end = (
        pd.to_datetime(args.end, utc=True)
        if args.end
        else fills["timestamp"].max().floor("D") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    )
    if args.mark == "ltp-waterfall" and not args.trades:
        raise ValueError("--trades is required when --mark ltp-waterfall")

    # Load from the beginning of each daily file so the first requested second
    # can inherit a legitimately older quote/trade without a look-ahead.
    quotes = read_quotes(args.quotes, end=end)
    trades = read_trades(args.trades, end=end) if args.trades else None
    marks = build_second_grid(quotes, start=start, end=end, trades=trades)
    replay = replay_one_second(
        fills,
        marks,
        point_value=args.point_value,
        mark_method=args.mark,
        maximum_quote_age_seconds=args.maximum_quote_age_seconds,
        maximum_trade_age_seconds=args.maximum_trade_age_seconds,
    )
    validate_flat_finish(replay)
    replay.insert(1, "account_id", str(args.account_id))
    replay.insert(2, "instrument_id", str(args.instrument_id))
    output = Path(args.output)
    _write_table(replay, output)
    print(json.dumps(validation_summary(replay), indent=2))
    print(f"Wrote {output.resolve()}")
    return 0


def _compare_bass(args: argparse.Namespace) -> int:
    trade_date = date.fromisoformat(args.date)
    config = DatabaseConfig.from_environment(args.env_file)
    tick_root = args.tick_data_dir or os.getenv("WINDOWS_TICK_DATA_DIR")
    attila_root = args.attila_output_dir or os.getenv("WINDOWS_OUTPUT_DIR")
    if not tick_root:
        raise ValueError("Provide --tick-data-dir or WINDOWS_TICK_DATA_DIR")
    if not attila_root:
        raise ValueError("Provide --attila-output-dir or WINDOWS_OUTPUT_DIR")
    job_dir = resolve_job_dir(attila_root, args.attila_job)
    runs = discover_runs(job_dir, trade_date)
    summary = compare_bass_day(
        trade_date=trade_date,
        runs=runs,
        source=PostgresSource(config.engine()),
        tick_root=tick_root,
        output_root=args.output_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote comparison to {(Path(args.output_dir) / args.date).resolve()}")
    return 0


def _compare_exdiv(args: argparse.Namespace) -> int:
    trade_date = date.fromisoformat(args.date)
    config = DatabaseConfig.from_environment(args.env_file)
    tick_root = args.tick_data_dir or os.getenv("WINDOWS_TICK_DATA_DIR")
    attila_root = args.attila_output_dir or os.getenv("WINDOWS_OUTPUT_DIR")
    if not tick_root:
        raise ValueError("Provide --tick-data-dir or WINDOWS_TICK_DATA_DIR")
    if not attila_root:
        raise ValueError("Provide --attila-output-dir or WINDOWS_OUTPUT_DIR")
    job_dir = resolve_exdiv_job_dir(attila_root, args.attila_job)
    run = discover_exdiv_run(job_dir, trade_date)
    summary = compare_exdiv_day(
        trade_date=trade_date,
        run=run,
        source=PostgresSource(config.engine()),
        tick_root=tick_root,
        output_root=args.output_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote comparison to {(Path(args.output_dir) / args.date).resolve()}")
    return 0


def _daily(args: argparse.Namespace) -> int:
    trade_date = date.fromisoformat(args.date) if args.date else previous_weekday(date.today())
    config = DatabaseConfig.from_environment(args.env_file)
    tick_value = args.tick_data_dir or os.getenv("WINDOWS_TICK_DATA_DIR")
    if not tick_value:
        raise ValueError("Provide --tick-data-dir or WINDOWS_TICK_DATA_DIR")
    tick_root = Path(tick_value)
    summary = run_daily(
        trade_date=trade_date,
        source=PostgresSource(config.engine()),
        attila_repo=Path(args.attila_repo),
        tick_root=tick_root,
        output_root=Path(args.output_dir),
        wait_for_ticks=args.wait_for_ticks,
        require_marker=args.require_complete_marker,
        poll_seconds=args.poll_seconds,
        timeout_minutes=args.timeout_minutes,
        force=args.force,
        observed_only=args.observed_only,
    )
    exit_code = 0 if summary["status"] == "complete" else 3
    if args.send_slack and exit_code == 0:
        try:
            client = SlackClient.from_env_file(Path(args.slack_env_file))
        except (SlackDeliveryError, OSError) as exc:
            summary = {**summary, "slack_error": str(exc)}
            exit_code = 1
        else:
            deliveries = publish_daily_charts(
                summary, output_root=Path(args.output_dir), client=client
            )
            summary = {**summary, "slack_deliveries": deliveries}
            if any(delivery["status"] == "failed" for delivery in deliveries.values()):
                exit_code = 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return exit_code


def _condense_udvs(args: argparse.Namespace) -> int:
    result = condense_joined_udv_csv(args.input, source_timezone=args.timezone)
    paths = result.write(args.output_dir)
    print(json.dumps(result.manifest, indent=2, sort_keys=True))
    print(f"Wrote condensed UDV data to {Path(args.output_dir).resolve()}")
    for name, path in paths.items():
        print(f"  {name}: {path.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pnl-trace")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-quotes", help="Inspect one quote Parquet")
    validate.add_argument("quotes")
    validate.set_defaults(func=_validate_quotes)

    validate_trades = subparsers.add_parser(
        "validate-trades", help="Inspect one market-trade Parquet"
    )
    validate_trades.add_argument("trades")
    validate_trades.set_defaults(func=_validate_trades)

    replay = subparsers.add_parser("replay", help="Replay one account/instrument")
    replay.add_argument("--fills", required=True)
    replay.add_argument("--quotes", required=True)
    replay.add_argument("--trades", help="Market-trade Parquet; required for LTP Waterfall")
    replay.add_argument("--account-id", required=True)
    replay.add_argument("--instrument-id", required=True)
    replay.add_argument("--point-value", required=True, type=float)
    replay.add_argument(
        "--mark",
        choices=["midpoint", "liquidation", "ltp-waterfall"],
        default="midpoint",
    )
    replay.add_argument(
        "--maximum-quote-age-seconds",
        "--maximum-mark-age-seconds",
        dest="maximum_quote_age_seconds",
        type=float,
        help="Reject an open-position mark when its quote is older than this threshold",
    )
    replay.add_argument(
        "--maximum-trade-age-seconds",
        type=float,
        help="Reject a Last mark when its market trade is older than this threshold",
    )
    replay.add_argument("--start", help="Optional UTC ISO timestamp")
    replay.add_argument("--end", help="Optional UTC ISO timestamp")
    replay.add_argument("--output", required=True)
    replay.set_defaults(func=_replay)

    compare = subparsers.add_parser(
        "compare-bass", help="Compare independent production PnL with a BASS Attila job"
    )
    compare.add_argument("--date", required=True, help="Trading date in YYYY-MM-DD form")
    compare.add_argument(
        "--attila-job",
        help="Job directory/name; if omitted, use the newest local BASS v1 job",
    )
    compare.add_argument(
        "--env-file", help="Optional .env containing read-only POSTGRES_* and data paths"
    )
    compare.add_argument("--tick-data-dir", help="Tick root containing 100_ms and trades")
    compare.add_argument("--attila-output-dir", help="Attila output root")
    compare.add_argument("--output-dir", default="outputs", help="Comparison output root")
    compare.set_defaults(func=_compare_bass)

    compare_exdiv = subparsers.add_parser(
        "compare-exdiv", help="Compare independent production PnL with an EXDIV Attila job"
    )
    compare_exdiv.add_argument("--date", required=True, help="Trading date in YYYY-MM-DD form")
    compare_exdiv.add_argument(
        "--attila-job",
        help="Job directory/name; if omitted, use the newest local EXDIV v1 job",
    )
    compare_exdiv.add_argument(
        "--env-file", help="Optional .env containing read-only POSTGRES_* and data paths"
    )
    compare_exdiv.add_argument("--tick-data-dir", help="Tick root containing 100_ms and trades")
    compare_exdiv.add_argument("--attila-output-dir", help="Attila output root")
    compare_exdiv.add_argument(
        "--output-dir", default="outputs/exdiv", help="Comparison output root"
    )
    compare_exdiv.set_defaults(func=_compare_exdiv)

    daily = subparsers.add_parser(
        "daily",
        help="Discover expected/observed strategies, wait for complete ticks, run Attila and compare",
    )
    daily.add_argument("--date", help="Trading date; defaults to the previous weekday")
    daily.add_argument(
        "--env-file", default=r"C:\repo\attila\.env", help="Database and data-path environment"
    )
    daily.add_argument("--attila-repo", default=r"C:\repo\attila")
    daily.add_argument("--tick-data-dir", help="Override WINDOWS_TICK_DATA_DIR")
    daily.add_argument("--output-dir", default="outputs/daily")
    daily.add_argument("--wait-for-ticks", action="store_true")
    daily.add_argument("--require-complete-marker", action="store_true")
    daily.add_argument("--poll-seconds", type=int, default=60)
    daily.add_argument("--timeout-minutes", type=int, default=180)
    daily.add_argument("--force", action="store_true", help="Ignore an existing completed manifest")
    daily.add_argument(
        "--observed-only",
        action="store_true",
        help="Run BASS/EXDIV only when production fills exist for the trading date",
    )
    daily.add_argument(
        "--send-slack", action="store_true", help="Send both charts for each completed strategy"
    )
    daily.add_argument(
        "--slack-env-file", default=".env", help="File containing SLACK_BOT_TOKEN and SLACK_CHANNEL_ID"
    )
    daily.set_defaults(func=_daily)

    condense = subparsers.add_parser(
        "condense-udvs",
        help="Condense a Grafana joined-series UDV CSV into initial values and changes",
    )
    condense.add_argument("--input", required=True, help="Grafana series-joined-by-time CSV")
    condense.add_argument("--output-dir", required=True)
    condense.add_argument(
        "--timezone",
        default="UTC",
        help="Timezone of naive CSV timestamps; outputs are always UTC",
    )
    condense.set_defaults(func=_condense_udvs)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(args.func(args))
