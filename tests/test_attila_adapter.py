import json
from datetime import date

import pandas as pd

from pnl_trace.attila_adapter import (
    combined_trace,
    discover_exdiv_run,
    discover_runs,
    load_attila_fills,
    load_attila_trace,
)


def test_discovers_and_loads_attilla_result(tmp_path) -> None:
    uuid = "test-uuid"
    (tmp_path / "params").mkdir()
    result_dir = tmp_path / "results" / uuid
    result_dir.mkdir(parents=True)
    config = {
        "strategy": "bass/v1",
        "strategy_params": {"underlying_asset": "FBTP", "hedge_asset": "R"},
    }
    (tmp_path / "params" / f"{uuid}.json").write_text(json.dumps(config))
    rows = []
    for asset in ("FBTP", "R"):
        for metric, value in (("pnl", 10.0), ("fees", 1.0), ("position", 0.0)):
            rows.append(
                {"ts": "2026-11-27T10:00:00", "asset": asset, "metric": metric, "value": value}
            )
    pd.DataFrame(rows).to_parquet(result_dir / "20261127.parquet", index=False)
    fill_dir = tmp_path / "fills" / uuid
    fill_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "ts": ["2026-11-27T09:30:00"],
            "asset": ["FBTP"],
            "order_id": ["1"],
            "side": ["SELL"],
            "price": [113.31],
            "qty": [2],
            "uuid": [uuid],
        }
    ).to_parquet(fill_dir / "20261127.parquet", index=False)

    runs = discover_runs(tmp_path, date(2026, 11, 27))
    trace = load_attila_trace(runs[0])
    fills = load_attila_fills(runs[0], date(2026, 11, 27))
    combined = combined_trace(trace)
    assert runs[0].template.name == "BASS_GATED FBTP/R"
    assert combined.loc[0, "gross_pnl_usd"] == 20
    assert combined.loc[0, "cumulative_fees_usd"] == 2
    assert combined.loc[0, "net_pnl_usd"] == 18
    assert fills.loc[0, "timestamp"] == pd.Timestamp("2026-11-27T09:30:00Z")
    assert fills.loc[0, "price"] == 113.31


def test_discovers_single_exdiv_result(tmp_path) -> None:
    uuid = "exdiv-uuid"
    (tmp_path / "params").mkdir()
    result_dir = tmp_path / "results" / uuid
    result_dir.mkdir(parents=True)
    config = {"strategy": "exdiv/v1", "strategy_params": {"assets": ["FT", "DAX"]}}
    (tmp_path / "params" / f"{uuid}.json").write_text(json.dumps(config))
    pd.DataFrame(
        [{"ts": "2026-12-03T08:00:00", "asset": "FT", "metric": "pnl", "value": 0.0}]
    ).to_parquet(result_dir / "20261203.parquet", index=False)

    run = discover_exdiv_run(tmp_path, date(2026, 12, 3))
    assert run.uuid == uuid
    assert run.config["strategy"] == "exdiv/v1"
