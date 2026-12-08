"""Transactional SMTP delivery for account confirmation messages."""

from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr


class EmailDeliveryError(RuntimeError):
    """Email could not be sent with the configured SMTP provider."""


def send_confirmation_code(recipient: str, code: str):
    host = os.getenv("SMTP_HOST", "").strip()
    sender = os.getenv("SMTP_FROM_EMAIL", "").strip()
    username = os.getenv("SMTP_USERNAME", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    if not host or not sender:
        raise EmailDeliveryError(
            "Email confirmation is not configured. Set SMTP_HOST and SMTP_FROM_EMAIL, plus SMTP credentials if your provider requires them, then restart the API."
        )

    try:
        port = int(os.getenv("SMTP_PORT", "587"))
        security = os.getenv("SMTP_SECURITY", "starttls").strip().lower()
        timeout = 20
        message = EmailMessage()
        message["Subject"] = "Your FeedbackLens confirmation code"
        message["From"] = formataddr((os.getenv("SMTP_FROM_NAME", "FeedbackLens"), sender))
        message["To"] = recipient
        message.set_content(
            f"Your FeedbackLens confirmation code is {code}.\n\n"
            "Enter this code in the sign-up window to confirm your email. "
            "It expires in 10 minutes and can only be used once.\n\n"
            "If you did not request this, you can ignore this message."
        )
        message.add_alternative(
            "<div style=\"font-family:Arial,sans-serif;max-width:480px;margin:auto;color:#182033\">"
            "<h2 style=\"color:#5d59d8\">Confirm your FeedbackLens email</h2>"
            "<p>Enter this code in the sign-up window:</p>"
            f"<p style=\"font-size:30px;font-weight:bold;letter-spacing:8px\">{code}</p>"
            "<p>This code expires in 10 minutes and can only be used once.</p>"
            "<p>If you did not request this, you can ignore this message.</p></div>",
            subtype="html",
        )
        context = ssl.create_default_context()
        if security == "ssl":
            with smtplib.SMTP_SSL(host, port, timeout=timeout, context=context) as server:
                if username:
                    server.login(username, password)
                server.send_message(message)
        elif security == "starttls":
            with smtplib.SMTP(host, port, timeout=timeout) as server:
                server.ehlo()
                server.starttls(context=context)
                server.ehlo()
                if username:
                    server.login(username, password)
                server.send_message(message)
        else:
            raise EmailDeliveryError("SMTP_SECURITY must be 'starttls' or 'ssl'.")
    except EmailDeliveryError:
        raise
    except Exception as exc:
        raise EmailDeliveryError(
            "The email provider could not send the confirmation code. Check the SMTP settings and try again."
        ) from exc
