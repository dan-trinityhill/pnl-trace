"""Read-only PostgreSQL source for production fills and reference data."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import URL, create_engine, text
from sqlalchemy.engine import Engine

from pnl_trace.fills import normalize_fills


@dataclass(frozen=True)
class DatabaseConfig:
    host: str
    port: int
    database: str
    user: str
    password: str

    @classmethod
    def from_environment(cls, env_file: str | Path | None = None) -> DatabaseConfig:
        if env_file:
            load_dotenv(env_file, override=False)
        required = ("POSTGRES_HOST", "POSTGRES_READ_USER", "POSTGRES_READ_PASSWORD")
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            raise ValueError(f"Missing database environment variables: {missing}")
        return cls(
            host=os.environ["POSTGRES_HOST"],
            port=int(os.getenv("POSTGRES_PORT", "5432")),
            database=os.getenv("POSTGRES_DB", "postgres"),
            user=os.environ["POSTGRES_READ_USER"],
            password=os.environ["POSTGRES_READ_PASSWORD"],
        )

    def engine(self) -> Engine:
        # URL.create keeps special characters in credentials properly escaped and
        # avoids ever assembling or displaying a plaintext connection string.
        url = URL.create(
            "postgresql+psycopg2",
            username=self.user,
            password=self.password,
            host=self.host,
            port=self.port,
            database=self.database,
        )
        return create_engine(url, pool_pre_ping=True)


class PostgresSource:
    def __init__(self, engine: Engine):
        self.engine = engine

    def strategy_fills(self, trade_date: date, account_name: str) -> pd.DataFrame:
        """Load one production account with exactly one instrument and fee row per fill."""
        query = text(
            """
            SELECT
                f.trade_date, f.source, f.source_key, f.account_name,
                f.instrument_symbol, f.currency AS fill_currency,
                f.transaction_time, f.side, f.quantity, f.price,
                f.template_name, f.template_group_name,
                i.base, i.currency AS instrument_currency,
                i.point_value, i.tick_size,
                fee.all_in_fee
            FROM prod.fill AS f
            JOIN public.instrument AS i ON i.symbol = f.instrument_symbol
            LEFT JOIN public.fee AS fee ON fee.base = i.base
            WHERE f.trade_date = :trade_date AND f.account_name = :account_name
            ORDER BY f.transaction_time, f.source_key
            """
        )
        raw = pd.read_sql_query(
            query,
            self.engine,
            params={"trade_date": trade_date, "account_name": account_name},
        )
        if raw.empty:
            return raw
        if raw.duplicated(["source", "source_key"], keep=False).any():
            raise ValueError("Instrument or fee join produced duplicate production fills")
        if raw[["base", "point_value", "instrument_currency", "all_in_fee"]].isna().any().any():
            raise ValueError("A production fill is missing instrument or fee reference data")
        currency_mismatch = raw["fill_currency"] != raw["instrument_currency"]
        if currency_mismatch.any():
            bad = raw.loc[currency_mismatch, "instrument_symbol"].unique().tolist()
            raise ValueError(f"Fill/reference currency mismatch for {bad}")

        canonical = raw.assign(
            timestamp=raw["transaction_time"],
            account_id=raw["account_name"],
            instrument_id=raw["instrument_symbol"],
            unique_exec_id=raw["source"].astype(str) + ":" + raw["source_key"].astype(str),
        )
        return normalize_fills(canonical)

    def bass_fills(self, trade_date: date) -> pd.DataFrame:
        """Load the complete BASS production account."""
        return self.strategy_fills(trade_date, "BASS")

    def exdiv_fills(self, trade_date: date) -> pd.DataFrame:
        """Load the complete EXDIV production account, irrespective of template labels."""
        return self.strategy_fills(trade_date, "EXDIV")

    def strategy_activity(self, trade_date: date) -> pd.DataFrame:
        """Summarise production activity used to discover supported daily strategies."""
        query = text(
            """
            SELECT
                f.account_name,
                i.base,
                COUNT(*)::bigint AS fill_count,
                COALESCE(SUM(f.quantity), 0)::numeric AS contract_count,
                COUNT(*) FILTER (WHERE f.template_name IS NULL)::bigint
                    AS null_template_fill_count
            FROM prod.fill AS f
            JOIN public.instrument AS i ON i.symbol = f.instrument_symbol
            WHERE f.trade_date = :trade_date
            GROUP BY f.account_name, i.base
            ORDER BY f.account_name, i.base
            """
        )
        return pd.read_sql_query(query, self.engine, params={"trade_date": trade_date})

    def instrument_specs(self, bases: set[str]) -> pd.DataFrame:
        """Return one internally consistent instrument/fee definition per requested base."""
        requested = sorted(bases)
        if not requested:
            return pd.DataFrame(
                columns=["base", "instrument_currency", "point_value", "all_in_fee"]
            )
        query = text(
            """
            SELECT
                i.base, i.currency AS instrument_currency,
                i.point_value, fee.all_in_fee
            FROM public.instrument AS i
            LEFT JOIN public.fee AS fee ON fee.base = i.base
            WHERE i.base = ANY(:bases)
            """
        )
        raw = pd.read_sql_query(query, self.engine, params={"bases": requested})
        # Tick size can legitimately vary between dated instrument rows and is not
        # part of closed-fill cash-flow or FX reconstruction.
        required = {"instrument_currency", "point_value", "all_in_fee"}
        if raw.empty or raw[list(required)].isna().any().any():
            raise ValueError(f"Missing instrument or fee reference data for {requested}")
        rows = []
        for base, group in raw.groupby("base", sort=True):
            values = {}
            for column in sorted(required):
                observed = group[column].drop_duplicates().tolist()
                if len(observed) != 1:
                    raise ValueError(f"Inconsistent {column} values for {base}: {observed}")
                values[column] = observed[0]
            rows.append({"base": base, **values})
        result = pd.DataFrame(rows)
        missing = set(requested) - set(result["base"])
        if missing:
            raise ValueError(f"Missing instrument definitions for {sorted(missing)}")
        return result

    def fx_rates(self, trade_date: date, currencies: set[str]) -> dict[str, dict[str, object]]:
        """Return latest available USD conversion for each native currency."""
        result: dict[str, dict[str, object]] = {"USD": {"rate": 1.0, "date": trade_date}}
        requested = sorted(set(currencies) - {"USD"})
        if not requested:
            return result
        query = text(
            """
            SELECT DISTINCT ON (symbol) symbol, trade_date, rate
            FROM public.fx_rate
            WHERE trade_date <= :trade_date AND symbol = ANY(:symbols)
            ORDER BY symbol, trade_date DESC
            """
        )
        rows = pd.read_sql_query(
            query, self.engine, params={"trade_date": trade_date, "symbols": requested}
        )
        missing = set(requested) - set(rows["symbol"])
        if missing:
            raise ValueError(f"Missing FX rates on or before {trade_date}: {sorted(missing)}")
        if (rows["rate"] <= 0).any():
            raise ValueError("FX rates must be positive")
        for row in rows.itertuples(index=False):
            result[str(row.symbol)] = {
                "rate": float(row.rate),
                "date": pd.Timestamp(row.trade_date).date(),
            }
        return result
