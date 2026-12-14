"""Publish a finished PnL and position chart pair in one Slack message."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dotenv import dotenv_values


class SlackDeliveryError(RuntimeError):
    """A delivery failure safe to print in the daily report."""


class _SlackRejected(SlackDeliveryError):
    def __init__(self, method: str, code: str):
        self.code = code
        super().__init__(f"Slack {method} rejected the request ({code})")


class _NoRedirects(HTTPRedirectHandler):
    # A redirect must not forward either the bot token or chart data to another host.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _post(url: str, body: bytes, headers: dict[str, str], operation: str) -> bytes:
    request = Request(url, data=body, headers=headers, method="POST")
    try:
        with build_opener(_NoRedirects()).open(request, timeout=30) as response:
            return response.read()
    except HTTPError as exc:
        raise SlackDeliveryError(f"Slack {operation} failed (HTTP {exc.code})") from None
    except (URLError, OSError):
        raise SlackDeliveryError(f"Slack {operation} failed (connection error)") from None


@dataclass(frozen=True)
class SlackClient:
    bot_token: str = field(repr=False)
    channel_id: str

    @classmethod
    def from_env_file(cls, env_file: Path) -> SlackClient:
        config = dotenv_values(env_file)
        token = (config.get("SLACK_BOT_TOKEN") or "").strip()
        channel = (config.get("SLACK_CHANNEL_ID") or "").strip()
        valid_token = re.fullmatch(r"xoxb-[A-Za-z0-9-]+", token)
        valid_channel = re.fullmatch(r"[CG][A-Z0-9]+", channel)
        if not valid_token or not valid_channel:
            raise SlackDeliveryError(
                f"Set SLACK_BOT_TOKEN and SLACK_CHANNEL_ID in {env_file} to a bot token and channel ID"
            )
        return cls(token, channel)

    def _api(self, method: str, fields: dict, *, as_json: bool = False) -> dict:
        content_type = "application/json" if as_json else "application/x-www-form-urlencoded"
        body = (json.dumps(fields) if as_json else urlencode(fields)).encode()
        raw = _post(
            f"https://slack.com/api/{method}",
            body,
            {"Authorization": f"Bearer {self.bot_token}", "Content-Type": content_type},
            method,
        )
        try:
            response = json.loads(raw)
        except ValueError:
            raise SlackDeliveryError(f"Slack {method} returned invalid JSON") from None
        if not isinstance(response, dict) or not isinstance(response.get("ok"), bool):
            raise SlackDeliveryError(f"Slack {method} returned an unexpected response")
        if not response["ok"]:
            code = response.get("error")
            if not isinstance(code, str) or not re.fullmatch(r"[a-z_]{1,60}", code):
                code = "unknown_error"
            raise _SlackRejected(method, code)
        return response

    def _stage_chart(self, path: Path, data: bytes, title: str) -> dict[str, str]:
        ticket = self._api(
            "files.getUploadURLExternal", {"filename": path.name, "length": len(data)}
        )
        url = ticket.get("upload_url")
        file_id = ticket.get("file_id")
        if not isinstance(url, str) or not isinstance(file_id, str):
            raise SlackDeliveryError("Slack returned an incomplete upload ticket")
        try:
            upload = urlsplit(url)
        except ValueError:
            raise SlackDeliveryError("Slack returned an invalid upload URL") from None
        if upload.scheme != "https" or upload.netloc != "files.slack.com":
            raise SlackDeliveryError("Slack returned an invalid upload URL")
        # The ticket authorizes the binary upload. The bot token stays on slack.com/api.
        _post(url, data, {"Content-Type": "application/octet-stream"}, "chart upload")
        return {"id": file_id, "title": title}

    def post_chart_pair(
        self,
        *,
        label: str,
        charts: tuple[Path, Path],
        receipt: Path,
    ) -> str:
        """Share both files at once and remember the result across daily retries."""
        receipt.parent.mkdir(parents=True, exist_ok=True)
        try:
            with receipt.open("x", encoding="utf-8") as handle:
                json.dump({"status": "pending"}, handle)
        except FileExistsError:
            try:
                status = json.loads(receipt.read_text(encoding="utf-8")).get("status")
            except (ValueError, AttributeError):
                status = None
            if status == "posted":
                return "already_posted"
            raise SlackDeliveryError(
                f"An upload is in progress or its outcome is uncertain. Check Slack before "
                f"retrying ({receipt.name})."
            ) from None

        try:
            payloads = [path.read_bytes() for path in charts]
            if not all(data.startswith(b"\x89PNG\r\n\x1a\n") for data in payloads):
                raise SlackDeliveryError("Both chart files must be PNGs")
            files = [
                self._stage_chart(path, data, f"{label} · {chart_type}")
                for path, data, chart_type in zip(
                    charts, payloads, ("PnL", "Positions"), strict=True
                )
            ]
        except (SlackDeliveryError, OSError):
            # Until completion, Slack keeps the uploads unshared. A retry can start over.
            receipt.unlink()
            raise

        try:
            self._api(
                "files.completeUploadExternal",
                {"files": files, "channel_id": self.channel_id, "initial_comment": label},
                as_json=True,
            )
        except _SlackRejected as exc:
            if exc.code in {
                "channel_not_found",
                "invalid_auth",
                "missing_scope",
                "not_in_channel",
                "no_permission",
                "posting_to_channel_denied",
                "ratelimited",
            }:
                receipt.unlink()
            raise
        # If the connection drops during completion, keep the pending receipt. Slack may
        # already have shared the message, so an automatic retry could duplicate it.
        completed = receipt.with_suffix(".posted.tmp")
        completed.write_text(json.dumps({"status": "posted", "files": files}), encoding="utf-8")
        completed.replace(receipt)
        return "posted"
