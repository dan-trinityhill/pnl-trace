# PnL Trace

PnL Trace reconstructs deterministic historical intraday PnL from production fills, historical
bid/ask Parquets, and historical market-trade Parquets. It can replay one instrument directly or
build the complete daily BASS comparison: production PnL by leg and template, the matching Attila
trace, and the combined difference.

## Calculation rules

The production calculation starts flat and uses deterministic average-open accounting. Quotes and
trades are matched backward, so a second can only use market information observed at or before that
second. The observable LTP waterfall uses Last when it is inside the current bid/ask spread and
otherwise uses midpoint. One-sided states use the best observable Last/Bid/Ask fallback. Indicative,
settlement and closing prices are not present in the local data, so those later fallbacks cannot be
reproduced.

The canonical fill columns are:

| Column | Meaning |
|---|---|
| `timestamp` | UTC execution timestamp |
| `account_id` | Account name |
| `instrument_id` | Exact instrument symbol |
| `side` | `BUY`/`SELL`, `B`/`S`, or `1`/`2` |
| `quantity` | Positive incremental fill quantity |
| `price` | Execution price |
| `unique_exec_id` | Stable source and source-key identifier |

## Setup and tests

```powershell
cd C:\repo\pnl-trace
uv sync --extra dev
uv run pytest
```

The lower-level validation and replay commands remain available:

```powershell
pnl-trace validate-quotes D:\tick_data\100_ms\ES\20261110\FUT_ESZ26.parquet
pnl-trace validate-trades D:\tick_data\trades\ES\20261110\FUT_ESZ26.parquet

pnl-trace replay `
  --fills data\normalized\fills_20261110.parquet `
  --quotes D:\tick_data\100_ms\ES\20261110\FUT_ESZ26.parquet `
  --trades D:\tick_data\trades\ES\20261110\FUT_ESZ26.parquet `
  --account-id ACCOUNT `
  --instrument-id FUT_ESZ26 `
  --point-value 50 `
  --mark ltp-waterfall `
  --output outputs\2026-11-10\ESZ26.parquet
```

## BASS production-versus-Attila comparison

The comparison keeps the two constructions independent:

1. Production fills come from `prod.fill`, restricted to `account_name = 'BASS'`.
2. `public.instrument` supplies base, point value, tick size and currency.
3. `public.fee.all_in_fee` supplies the USD fee per executed contract.
4. `public.fx_rate` converts native price PnL to USD. The current assumption is that `rate` is USD
   per unit of native currency; confirm this with the data owner before production scheduling.
5. Raw quote and trade Parquets drive the production LTP-waterfall mark. No Attila PnL or pricing
   code is used in this calculation.
6. The selected Attila job is loaded only for the final one-second comparison.

The BASS hierarchy is account → template group → template. The six known production templates are
versioned in `pnl_trace.bass`; for example, `BASS` → `BASS ITALY` → `BASS_GATED FBTP/R`.

Run a comparison against a completed Attila job:

```powershell
cd C:\repo\pnl-trace
uv run pnl-trace compare-bass `
  --date 2026-11-27 `
  --attila-job v1_2026-11-30_151835 `
  --env-file C:\repo\attila\.env `
  --output-dir outputs
```

Omit `--attila-job` to use the newest local BASS v1 job. The environment file supplies the
read-only `POSTGRES_*` settings, `WINDOWS_TICK_DATA_DIR`, and `WINDOWS_OUTPUT_DIR`. Credentials are
never written to output.

Each scheduled template gets a directory containing:

```text
production_fills.parquet   exact production execution events and reference data
production_legs.parquet    per-instrument reconstruction, when fills exist
production_trace.parquet   combined production curve
attila_fills.parquet       exact simulated Attila fill events
fill_comparison.parquet    one-second asset/side fill counts, quantities and VWAPs
attila_legs.parquet        per-asset Attila curve
attila_trace.parquet       combined Attila curve
comparison.parquet         aligned curves and difference
comparison.html            interactive report
comparison_slack.png       per-template static chart for Slack
summary.json               totals, status and audit metadata
```

The date directory also contains `daily_comparison.png`, which sums every scheduled template into
one Slack-ready 16:9 image. Both PNGs show final net PnL, the difference, fill/contract controls and
auction markers. The subtitle states the current marking difference: production uses the LTP
waterfall, while the Attila engine trace uses midpoint marks.

If an Attila event is scheduled but has no matching production fills, the report still runs and is
marked `no_production_fills`; the Attila trace is retained.

## EXDIV production-versus-Attila comparison

EXDIV is compared at account level because the production template name contains date-specific text.
Every `prod.fill` row with `account_name = 'EXDIV'` is included, then validated against the supported
FT, DAX, FDXM and FDXS legs. Production uses the independent LTP-waterfall reconstruction and dated
database FX; Attila remains the engine trace used for the final one-second comparison.

Run the completed EXDIV Attila job with:

```powershell
cd C:\repo\pnl-trace
uv run pnl-trace compare-exdiv `
  --date 2026-12-03 `
  --attila-job v1_YYYY-MM-DD_HHMMSS `
  --env-file C:\repo\attila\.env
```

The default output is `outputs\exdiv\YYYY-MM-DD` and contains the production and Attila fills,
per-leg traces, aligned comparison Parquet, interactive HTML, Slack-ready PNG and summary JSON.

## Next automation stage

The deterministic daily command discovers supported accounts from both maintained event sources and
`prod.fill`, waits for complete quote/trade data, runs a fresh Attila job, requires a flat finish and then
runs the matching comparison:

```powershell
cd C:\repo\pnl-trace
uv run pnl-trace daily `
  --date 2026-12-08 `
  --env-file C:\repo\attila\.env `
  --wait-for-ticks `
  --require-complete-marker
```

For a production-activity-only schedule, add `--observed-only`. In that mode BASS and EXDIV run
only when `prod.fill` contains activity for the account on the target date. A date with no supported
production activity is recorded as a completed no-op manifest, so the scheduled task exits cleanly.

The tick loader should write `D:\tick_data\complete\YYYYMMDD.done` only after every daily Parquet has
closed successfully. The marker is not trusted by itself: `daily` also requires readable files beneath both
`100_ms\{base}\YYYYMMDD` and `trades\{base}\YYYYMMDD`, with timestamps extending through the latest
strategy stop. Without `--require-complete-marker`, those file checks provide the fallback watcher.

Supported strategy routing is currently `BASS` → `bass/v1` → `compare-bass` and `EXDIV` → `exdiv/v1` →
`compare-exdiv`. Expected strategies are unioned with observed production accounts, so a scheduled strategy
with no fills still runs Attila and is flagged. Completed runs are recorded under
`outputs/daily/manifests/YYYY-MM-DD.json`; reruns are idempotent unless `--force` is supplied.

Both Slack PNGs carry the same validation banner. Recovered overshoots and null-template fills are warnings;
non-flat Attila results fail before a comparison can be presented as valid.

### Slack delivery

Daily runs save charts locally by default. When you want to share them, add `--send-slack` to the
`daily` command. From `C:\repo\pnl-trace`, the default Slack settings file is `.env`. Use
`--slack-env-file` to give its path explicitly. The file needs `SLACK_BOT_TOKEN` and `SLACK_CHANNEL_ID`.
The bot needs the `files:write` scope and must be a member of the destination channel.

Each completed strategy shares its account-level PnL chart and position chart together in that same
channel. When a completed manifest already exists, the command can send its saved charts without
rerunning Attila. Delivery receipts under the output root's `slack/` directory prevent repeated
posts for the same strategy, date and channel. If a receipt is pending after an interrupted upload,
check the channel before clearing it and retrying.

Keep PostgreSQL, Slack, and broker credentials out of version control.

## Live UDV export condensation

Until live parameters have a database feed, PnL Trace can validate and condense a Grafana Prometheus
**Series joined by time** CSV. The raw CSV remains the audit source. Condensation keeps the first observed
value of every `(algo, udv metric)` and only later non-null values that differ from the preceding observed
value. It also records algo first/last-seen times, the inferred scrape cadence and missing-observation gaps.

```powershell
cd C:\repo\pnl-trace
uv run pnl-trace condense-udvs `
  --input "C:\Users\user\Downloads\Explore-data-as-joinbyfield.csv" `
  --output-dir outputs\udv\2026-12-11 `
  --timezone UTC
```

The output is an immutable `raw_udv_export.csv` copy plus `algo_sessions.parquet`, `initial_parameters.parquet`,
`parameter_changes.parquet`, `observation_gaps.parquet` and `parameter_import.json`. Duplicate Prometheus
series that differ only in infrastructure labels are collapsed only when every observation agrees; conflicting
duplicates fail rather than silently selecting one. Feed downtime does not fail the import. Each detected gap is
recorded under the manifest's structured `warnings` list with ready-to-use `slack_text`, while noting that a
parameter change occurring entirely inside the gap cannot be observed. This command is a diagnostic entry point. The daily runner
will call the same parser directly once each strategy's reviewed TT-to-Attila parameter mapping is available.
