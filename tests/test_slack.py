import json
from types import SimpleNamespace
from urllib.parse import parse_qs

import pytest

from pnl_trace import cli, slack
from pnl_trace.daily import STRATEGIES, publish_daily_charts
from pnl_trace.slack import SlackClient, SlackDeliveryError


@pytest.fixture
def completed_report(tmp_path):
    strategies = {}
    trade_date = "2026-12-08"
    for account, spec in STRATEGIES.items():
        directory = tmp_path / spec.comparison_folder / trade_date
        directory.mkdir(parents=True)
        for filename in spec.slack_charts:
            (directory / filename).write_bytes(b"\x89PNG\r\n\x1a\n" + filename.encode())
        strategies[account] = {"summary": {}, "comparison_dir": str(directory)}
    return {"status": "complete", "trade_date": trade_date, "strategies": strategies}


def test_daily_posts_each_chart_pair_to_the_same_channel_once(
    tmp_path, monkeypatch, completed_report
):
    uploads = []
    messages = []

    def fake_post(url, body, headers, operation):
        if operation == "files.getUploadURLExternal":
            assert headers["Authorization"] == "Bearer xoxb-test"
            filename = parse_qs(body.decode())["filename"][0]
            return json.dumps(
                {
                    "ok": True,
                    "upload_url": f"https://files.slack.com/upload/{filename}",
                    "file_id": filename,
                }
            ).encode()
        if operation == "chart upload":
            assert "Authorization" not in headers
            assert body[8:].decode() == url.rsplit("/", 1)[-1]
            uploads.append(url)
            return b"OK"
        assert operation == "files.completeUploadExternal"
        messages.append(json.loads(body))
        return b'{"ok":true}'

    monkeypatch.setattr(slack, "_post", fake_post)
    client = SlackClient("xoxb-test", "C123")
    first = publish_daily_charts(completed_report, output_root=tmp_path, client=client)
    second = publish_daily_charts(completed_report, output_root=tmp_path, client=client)

    assert first == {account: {"status": "posted"} for account in STRATEGIES}
    assert second == {account: {"status": "already_posted"} for account in STRATEGIES}
    assert len(uploads) == 4
    assert [message["channel_id"] for message in messages] == ["C123", "C123"]
    assert [[item["id"] for item in message["files"]] for message in messages] == [
        list(spec.slack_charts) for spec in STRATEGIES.values()
    ]


def test_uncertain_slack_completion_blocks_repost(tmp_path, monkeypatch, completed_report):
    def fake_api(self, method, fields, *, as_json=False):
        if method == "files.completeUploadExternal":
            raise SlackDeliveryError("connection interrupted")
        return {"upload_url": "https://files.slack.com/upload/chart", "file_id": "F123"}

    monkeypatch.setattr(SlackClient, "_api", fake_api)
    monkeypatch.setattr(slack, "_post", lambda *args: b"OK")
    completed_report["strategies"]["EXDIV"]["summary"]["status"] = "attila_only"
    client = SlackClient("xoxb-test", "C123")

    first = publish_daily_charts(completed_report, output_root=tmp_path, client=client)
    second = publish_daily_charts(completed_report, output_root=tmp_path, client=client)

    assert first["EXDIV"] == {"status": "skipped_no_comparison"}
    assert first["BASS"]["status"] == "failed"
    assert "outcome is uncertain" in second["BASS"]["error"]


@pytest.mark.parametrize(
    "status,flag,exit_code", [("complete", [], 0), ("waiting", ["--send-slack"], 3)]
)
def test_daily_cli_only_contacts_slack_on_opted_in_completion(monkeypatch, status, flag, exit_code):
    def unexpected_slack(*args):
        pytest.fail("Slack settings must not be loaded")

    monkeypatch.setattr(SlackClient, "from_env_file", unexpected_slack)
    monkeypatch.setattr(
        cli.DatabaseConfig, "from_environment", lambda _: SimpleNamespace(engine=lambda: None)
    )
    monkeypatch.setattr(cli, "run_daily", lambda **kwargs: {"status": status})
    args = cli.build_parser().parse_args(["daily", "--tick-data-dir", "dummy", *flag])

    assert args.func(args) == exit_code
