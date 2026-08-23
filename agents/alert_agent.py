"""Rule evaluation and pluggable notification channels."""

import json
import logging
import smtplib
from email.message import EmailMessage
from typing import Dict, Iterable, List, Optional
from urllib.request import Request, urlopen

from tools.market_stream import MarketDataStreamer

logger = logging.getLogger(__name__)


class ConsoleNotifier:
    def send(self, alert: Dict) -> None:
        print(f"[{alert['timestamp']}] {alert['message']}")


class WebhookNotifier:
    def __init__(self, url: str, timeout: float = 10.0):
        self.url = url
        self.timeout = timeout

    def send(self, alert: Dict) -> None:
        payload = json.dumps(alert, default=str).encode("utf-8")
        request = Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            if response.status >= 400:
                raise RuntimeError(f"Webhook returned HTTP {response.status}")


class EmailNotifier:
    def __init__(
        self,
        host: str,
        port: int,
        username: str,
        password: str,
        sender: str,
        recipients: List[str],
        use_ssl: bool = False,
    ):
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.sender = sender
        self.recipients = recipients
        self.use_ssl = use_ssl

    def send(self, alert: Dict) -> None:
        message = EmailMessage()
        message["Subject"] = f"Market alert: {alert['ticker']}"
        message["From"] = self.sender
        message["To"] = ", ".join(self.recipients)
        message.set_content(alert["message"])
        smtp_class = smtplib.SMTP_SSL if self.use_ssl else smtplib.SMTP
        with smtp_class(self.host, self.port, timeout=15) as smtp:
            if not self.use_ssl:
                smtp.starttls()
            if self.username:
                smtp.login(self.username, self.password)
            smtp.send_message(message)


class AlertAgent:
    """Evaluate price/change rules and route triggered alerts."""

    OPERATORS = {
        "price_above": lambda values, threshold: values["price"] > threshold,
        "price_below": lambda values, threshold: values["price"] < threshold,
        "change_above": lambda values, threshold: values["change_pct"] > threshold,
        "change_below": lambda values, threshold: values["change_pct"] < threshold,
    }

    def __init__(self):
        self.name = "Alert Notification Agent"
        self._triggered = set()

    def evaluate(self, snapshot: Dict, rules: List[Dict], repeat: bool = False) -> List[Dict]:
        alerts = []
        for position, rule in enumerate(rules):
            ticker = rule.get("ticker")
            operator = rule.get("operator")
            threshold = float(rule.get("threshold"))
            if ticker not in snapshot["tickers"]:
                continue
            if operator not in self.OPERATORS:
                raise ValueError(f"Unknown alert operator: {operator}")
            rule_id = rule.get("id", f"{position}:{ticker}:{operator}:{threshold}")
            values = snapshot["tickers"][ticker]
            triggered = self.OPERATORS[operator](values, threshold)
            if not triggered:
                self._triggered.discard(rule_id)
                continue
            if not repeat and rule_id in self._triggered:
                continue
            self._triggered.add(rule_id)
            observed = values["price"] if operator.startswith("price") else values["change_pct"]
            unit = "" if operator.startswith("price") else "%"
            display_value = observed if not unit else observed * 100
            alerts.append({
                "id": rule_id,
                "ticker": ticker,
                "operator": operator,
                "threshold": threshold,
                "observed": observed,
                "timestamp": snapshot["timestamp"],
                "message": rule.get(
                    "message",
                    f"{ticker} triggered {operator}: {display_value:.2f}{unit}",
                ),
            })
        return alerts

    @staticmethod
    def notify(alerts: List[Dict], notifiers: Iterable) -> List[Dict]:
        deliveries = []
        for alert in alerts:
            for notifier in notifiers:
                try:
                    notifier.send(alert)
                    deliveries.append({"alert_id": alert["id"], "status": "sent", "channel": type(notifier).__name__})
                except Exception as error:
                    logger.error("Notification failed: %s", error)
                    deliveries.append({"alert_id": alert["id"], "status": "error", "channel": type(notifier).__name__, "message": str(error)})
        return deliveries

    def monitor(
        self,
        streamer: MarketDataStreamer,
        rules: List[Dict],
        notifiers: Optional[Iterable] = None,
        poll_seconds: float = 60.0,
        max_updates: Optional[int] = None,
    ) -> List[Dict]:
        history = []
        channels = list(notifiers or [ConsoleNotifier()])
        for snapshot in streamer.stream(poll_seconds=poll_seconds, max_updates=max_updates):
            alerts = self.evaluate(snapshot, rules)
            history.extend(alerts)
            self.notify(alerts, channels)
        return history
