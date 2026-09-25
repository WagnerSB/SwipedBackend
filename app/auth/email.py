"""
Envio de email via SMTP usado pelo fluxo de "esqueci minha senha".
"""

import asyncio
import smtplib
from email.mime.text import MIMEText

from app.config import settings


def _send_sync(to_email: str, subject: str, body: str) -> None:
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"]    = settings.smtp_from
    msg["To"]      = to_email

    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as server:
        server.starttls()
        server.login(settings.smtp_user, settings.smtp_password)
        server.send_message(msg)


async def send_password_reset_code(to_email: str, code: str) -> None:
    subject = "Código de recuperação de senha"
    body = (
        f"Seu código de recuperação de senha é: {code}\n\n"
        f"Esse código expira em {settings.password_reset_expire_minutes} minutos.\n\n"
        "Se você não pediu essa recuperação, pode ignorar este email — "
        "sua senha continua a mesma."
    )
    await asyncio.to_thread(_send_sync, to_email, subject, body)
