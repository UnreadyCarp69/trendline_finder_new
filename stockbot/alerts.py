"""Phone alerts: Telegram bot messages and Discord webhooks. Silent no-ops when not configured."""
from __future__ import annotations

import logging

import requests

from .config import Credentials

log = logging.getLogger("stockbot.alerts")


class Notifier:
    def __init__(self, telegram_token: str | None = None, telegram_chat_id: str | None = None,
                 discord_webhook_url: str | None = None, session: requests.Session | None = None, timeout: float = 10.0):
        self.telegram_token = telegram_token
        self.telegram_chat_id = telegram_chat_id
        self.discord_webhook_url = discord_webhook_url
        self.session = session or requests.Session()
        self.timeout = timeout
        self.sent: list[str] = []

    @classmethod
    def from_credentials(cls, creds: Credentials) -> "Notifier":
        return cls(creds.telegram_token, creds.telegram_chat_id, creds.discord_webhook_url)

    @property
    def enabled(self) -> bool:
        return bool((self.telegram_token and self.telegram_chat_id) or self.discord_webhook_url)

    def send(self, text: str) -> dict:
        """Send to every configured channel; never raises (alerts must not break trading)."""
        self.sent.append(text)
        log.info("ALERT | %s", text.replace("\n", " | "))
        results = {}
        if self.telegram_token and self.telegram_chat_id:
            results["telegram"] = self._post(
                f"https://api.telegram.org/bot{self.telegram_token}/sendMessage",
                {"chat_id": self.telegram_chat_id, "text": text[:4000], "disable_web_page_preview": True})
        if self.discord_webhook_url:
            results["discord"] = self._post(self.discord_webhook_url, {"content": text[:1900]})
        return results

    def _post(self, url: str, payload: dict) -> bool:
        try:
            resp = self.session.post(url, json=payload, timeout=self.timeout)
            if resp.status_code >= 400:
                log.warning("alert delivery failed (%s): %s", resp.status_code, resp.text[:200])
                return False
            return True
        except requests.RequestException as exc:
            log.warning("alert delivery error: %s", exc)
            return False


def trade_alert(kind: str, symbol: str, side: str, qty: float, price: float, stop: float | None = None,
                target: float | None = None, strategy: str = "", note: str = "", paper: bool = True) -> str:
    tag = "PAPER" if paper else "LIVE"
    head = {"entry": "ENTRY", "exit": "EXIT", "breakeven": "BREAKEVEN", "trail": "TRAIL", "skip": "SKIPPED",
            "error": "ERROR"}.get(kind, kind.upper())
    lines = [f"[{tag}] {head} {symbol} {side.upper()} x{qty:g} @ {price:.2f}"]
    if stop is not None:
        risk = abs(price - stop) * qty
        lines.append(f"stop {stop:.2f} (risk ${risk:,.0f})")
    if target is not None:
        lines.append(f"target {target:.2f}")
    if strategy:
        lines.append(f"strategy {strategy}")
    if note:
        lines.append(note)
    return "\n".join(lines)
