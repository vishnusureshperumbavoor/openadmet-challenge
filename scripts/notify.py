#!/usr/bin/env python
"""Send a reminder over Telegram (and optionally email if SMTP is configured).

Secrets are read at runtime from .env files; nothing is hard-coded. Telegram
uses TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID. Email is enabled only when
SMTP_HOST, SMTP_USER and SMTP_PASS are present.
"""

from __future__ import annotations

import argparse
import os
import smtplib
import sys
from email.message import EmailMessage
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

TEST_ROOT = Path("/home/vishnusureshperumbavoor/Desktop/test")
ENV_CANDIDATES = [
    Path(os.getenv("NOTIFY_ENV_FILE", "")),
    TEST_ROOT / "vibe-video-studio" / ".env",
    TEST_ROOT / "vsp-med-agent" / ".env",
    Path(__file__).resolve().parent.parent / ".env",
]
DEFAULT_TO = "vishnusureshperumbavoor@gmail.com"


def load_env() -> None:
    for path in ENV_CANDIDATES:
        if not path or not path.is_file():
            continue
        for raw in path.read_text(errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def send_telegram(message: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip() or os.getenv("TELEGRAM_OWNER_ID", "").strip()
    if not token or not chat_id:
        print("[telegram] not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urlencode({"chat_id": chat_id, "text": message, "disable_web_page_preview": "true"}).encode()
    try:
        with urlopen(Request(url, data=data), timeout=15) as resp:
            ok = resp.status == 200
        print(f"[telegram] {'sent' if ok else 'failed'}")
        return ok
    except Exception as exc:  # noqa: BLE001
        print(f"[telegram] error: {exc}")
        return False


def send_email(subject: str, message: str) -> bool:
    host = os.getenv("SMTP_HOST", "").strip()
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASS", "").strip() or os.getenv("SMTP_PASSWORD", "").strip()
    if not (host and user and password):
        print("[email] not configured (SMTP_HOST / SMTP_USER / SMTP_PASS)")
        return False

    port = int(os.getenv("SMTP_PORT", "587"))
    to_addr = os.getenv("EMAIL_TO", "").strip() or os.getenv("MAIL_TO", "").strip() or DEFAULT_TO
    msg = EmailMessage()
    msg["From"] = user
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.set_content(message)
    try:
        with smtplib.SMTP(host, port, timeout=20) as smtp:
            smtp.starttls()
            smtp.login(user, password)
            smtp.send_message(msg)
        print(f"[email] sent to {to_addr}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[email] error: {exc}")
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", required=True)
    ap.add_argument("--subject", default="OpenADMET x Phare Bio challenge reminder")
    ap.add_argument("--channel", choices=["both", "telegram", "email"], default="both")
    args = ap.parse_args()

    load_env()
    results = []
    if args.channel in ("both", "telegram"):
        results.append(send_telegram(args.message))
    if args.channel in ("both", "email"):
        results.append(send_email(args.subject, args.message))

    if not any(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
