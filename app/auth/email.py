"""
Envio de email via SMTP usado pelo fluxo de "esqueci minha senha".
"""

import asyncio
import logging
import smtplib
from email.mime.text import MIMEText

from app.config import settings

logger = logging.getLogger(__name__)


def _send_sync(to_email: str, subject: str, body: str) -> None:
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"]    = settings.smtp_from
    msg["To"]      = to_email

    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as server:
            server.starttls()
            server.login(settings.smtp_user, settings.smtp_password)
            server.send_message(msg)
    except Exception as e:
        # o cliente recebe só um 503 genérico (ver forgot_password). Sem esse
        # log, qualquer falha de SMTP virava "Service Unavailable" sem rastro —
        # 535 = credencial/senha de app inválida, timeout = rede/porta bloqueada.
        logger.exception(
            "Falha ao enviar email via %s:%s (%s): %s",
            settings.smtp_host,
            settings.smtp_port,
            type(e).__name__,
            e,
        )
        raise


async def send_password_reset_code(to_email: str, code: str) -> None:
    subject = "Código de recuperação de senha"
    body = (
        f"Seu código de recuperação de senha é: {code}\n\n"
        f"Esse código expira em {settings.password_reset_expire_minutes} minutos.\n\n"
        "Se você não pediu essa recuperação, pode ignorar este email — "
        "sua senha continua a mesma."
    )
    await asyncio.to_thread(_send_sync, to_email, subject, body)
